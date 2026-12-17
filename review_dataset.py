"""Local YOLO dataset reviewer. Run from garbage_project in garbage_yolo."""
import argparse
import json
import shutil
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import yaml

NAMES = {0: 'Paper', 1: 'Plastic', 2: 'metal'}
COLORS = {0: '#40e56b', 1: '#00c9ff', 2: '#ffae42'}
EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}

def atomic_text(path, text):
    tmp = path.with_name(path.name + '.review_tmp')
    tmp.write_text(text, encoding='utf-8')
    tmp.replace(path)


def prepare(root):
    source, dest = root / 'dataset_v3_clean', root / 'dataset_v4'
    marker = dest / '.review_initialized'
    if dest.exists():
        if not marker.is_file():
            raise RuntimeError(f'{dest} already exists but was not initialized by this tool. Move it aside or choose another project directory.')
        return dest
    if not (source / 'data.yaml').is_file():
        raise FileNotFoundError(source / 'data.yaml')
    cfg = yaml.safe_load((source / 'data.yaml').read_text(encoding='utf-8-sig'))
    names = cfg['names']
    names = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
    if {k: str(v).lower() for k, v in names.items()} != {0:'paper',1:'plastic',2:'metal'}:
        raise ValueError(f'Unexpected class IDs: {names}')
    for split in ('train','valid','test'):
        for sub in ('images','labels'):
            if not (source / split / sub).is_dir():
                raise FileNotFoundError(source / split / sub)
    shutil.copytree(source, dest, ignore=shutil.ignore_patterns('*.cache','*.cache.npy'))
    cfg.update(path=dest.as_posix(), train='train/images', val='valid/images', test='test/images', nc=3, names=NAMES)
    atomic_text(dest / 'data.yaml', yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    marker.write_text('review_dataset.py\n', encoding='utf-8')
    return dest


def read_boxes(label):
    result = []
    for line in label.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        cid, x, y, w, h = line.split()
        cid = int(cid)
        if cid not in NAMES:
            raise ValueError(f'Unexpected class ID in {label}')
        x,y,w,h = map(float,(x,y,w,h))
        result.append((cid, x-w/2,y-h/2,x+w/2,y+h/2))
    return result


class Reviewer:
    def __init__(self, window, dest, split, all_images, revisit):
        self.window, self.dest, self.split = window, dest, split
        self.logpath = dest / f'review_{split}.json'
        self.log = json.loads(self.logpath.read_text(encoding='utf-8')) if self.logpath.exists() else {}
        idir, ldir = dest / split / 'images', dest / split / 'labels'
        self.items = []
        for im in sorted(idir.rglob('*')):
            if not im.is_file() or im.suffix.lower() not in EXTS:
                continue
            rel = im.relative_to(idir)
            label = (ldir / rel).with_suffix('.txt')
            if not label.is_file():
                raise FileNotFoundError(label)
            if not revisit and rel.as_posix() in self.log:
                continue
            if not all_images and label.read_text(encoding='utf-8-sig').strip():
                continue
            self.items.append((im,label,rel.as_posix()))
        self.i = 0
        self.cls = 0
        self.boxes = []
        self.original = []
        self.start = None
        self.photo = None
        self.offset = (0,0)
        self.display_size = (1,1)
        self.window.title(f'YOLO review - {split}')
        self.window.geometry('1060x790')
        self.status = tk.StringVar()
        self.detail = tk.StringVar()
        ttk.Label(window, textvariable=self.status, wraplength=1000).pack(pady=5)
        ttk.Label(window, textvariable=self.detail).pack(pady=3)
        self.canvas = tk.Canvas(window, background='#202020', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True, padx=8, pady=4)
        bar = ttk.Frame(window)
        bar.pack(pady=4)
        for cid, name in NAMES.items():
            ttk.Button(bar, text=f'{cid}: {name}', command=lambda c=cid: self.select(c)).pack(side='left', padx=3)
        for title, cmd in [('Undo (U)', self.undo), ('Clear (C)', self.clear), ('Reset (R)', self.reset)]:
            ttk.Button(bar, text=title, command=cmd).pack(side='left', padx=3)
        bar2 = ttk.Frame(window)
        bar2.pack(pady=5)
        for title,cmd in [('Save boxes (S)',self.save),('Confirm background (N)',self.negative),('Skip (K)',self.skip),('Quit (Q)',self.quit)]:
            ttk.Button(bar2,text=title,command=cmd).pack(side='left', padx=5)
        ttk.Label(window, text='Drag to draw a box. Save only after all target objects are labeled. Skip if unsure.').pack(pady=4)
        self.canvas.bind('<Configure>', self.resize)
        self.canvas.bind('<ButtonPress-1>',self.press)
        self.canvas.bind('<B1-Motion>',self.drag)
        self.canvas.bind('<ButtonRelease-1>',self.release)
        for key, cmd in [('0',lambda:self.select(0)),('1',lambda:self.select(1)),('2',lambda:self.select(2)),('u',self.undo),('c',self.clear),('r',self.reset),('s',self.save),('n',self.negative),('k',self.skip),('q',self.quit)]:
            window.bind(f'<KeyPress-{key}>',lambda event, f=cmd:f())
        window.protocol('WM_DELETE_WINDOW',self.quit)
        self.image = None
        self.load()

    def load(self):
        self.start = None
        if self.i >= len(self.items):
            self.image = None
            self.boxes = []
            self.original = []
            self.canvas.delete('all')
            self.status.set(f'End of queue. Reviewed total: {len(self.log)}. Skipped images remain pending.')
            self.detail.set('Close and rerun to review skipped images.')
            return
        im,label,rel = self.items[self.i]
        with Image.open(im) as image:
            self.image = image.convert('RGB')
        self.original = read_boxes(label)
        self.boxes = list(self.original)
        self.status.set(f'{self.split} | {self.i+1}/{len(self.items)} | {rel}')
        self.render()

    def resize(self, event):
        if self.image is not None:
            self.render()

    def render(self):
        if self.image is None:
            return
        cw,ch = max(1,self.canvas.winfo_width()),max(1,self.canvas.winfo_height())
        img = self.image.copy()
        img.thumbnail((cw,ch),Image.Resampling.LANCZOS)
        w,h = img.size
        ox,oy = (cw-w)//2,(ch-h)//2
        self.display_size,self.offset = (w,h),(ox,oy)
        self.photo = ImageTk.PhotoImage(img)
        self.canvas.delete('all')
        self.canvas.create_image(ox,oy,image=self.photo,anchor='nw')
        for cid,x1,y1,x2,y2 in self.boxes:
            a,b,c,d = ox+x1*w,oy+y1*h,ox+x2*w,oy+y2*h
            self.canvas.create_rectangle(a,b,c,d,outline=COLORS[cid],width=2)
            self.canvas.create_text(a+2,b+2,text=NAMES[cid],fill=COLORS[cid],anchor='nw',font=('TkDefaultFont',10,'bold'))
        self.detail.set(f'Selected: {NAMES[self.cls]} | Boxes: {len(self.boxes)} | Saved reviews: {len(self.log)}')

    def select(self,cid):
        self.cls = cid
        self.render()

    def coord(self,event):
        ox,oy=self.offset
        w,h=self.display_size
        return (max(0,min(1,(event.x-ox)/w)),max(0,min(1,(event.y-oy)/h)))

    def press(self,event):
        if self.image is None:
            return
        ox,oy=self.offset
        w,h=self.display_size
        if ox <= event.x <= ox+w and oy <= event.y <= oy+h:
            self.start = self.coord(event)

    def drag(self,event):
        if self.start is None:
            return
        x,y=self.coord(event)
        ox,oy=self.offset
        w,h=self.display_size
        self.canvas.delete('draft')
        self.canvas.create_rectangle(ox+self.start[0]*w,oy+self.start[1]*h,ox+x*w,oy+y*h,outline=COLORS[self.cls],width=2,tags='draft')

    def release(self,event):
        if self.start is None:
            return
        x,y=self.coord(event)
        x1,x2=sorted((x,self.start[0])); y1,y2=sorted((y,self.start[1]))
        self.start=None
        w,h=self.display_size
        if (x2-x1)*w >= 3 and (y2-y1)*h >= 3:
            self.boxes.append((self.cls,x1,y1,x2,y2))
        self.render()

    def undo(self):
        if self.boxes:
            self.boxes.pop()
            self.render()

    def clear(self):
        self.boxes=[]
        self.render()

    def reset(self):
        self.boxes=list(self.original)
        self.render()

    def commit(self,negative=False):
        if self.image is None:
            return
        _,label,key=self.items[self.i]
        if negative:
            text=''
        else:
            text=''.join(f'{cid} {(x1+x2)/2:.8f} {(y1+y2)/2:.8f} {x2-x1:.8f} {y2-y1:.8f}\n' for cid,x1,y1,x2,y2 in self.boxes)
        atomic_text(label,text)
        self.log[key]={'status':'background' if negative else 'positive','boxes':0 if negative else len(self.boxes)}
        atomic_text(self.logpath,json.dumps(self.log,ensure_ascii=False,indent=2))
        for cache in (self.dest/self.split).glob('*.cache'):
            cache.unlink()
        self.i+=1
        self.load()

    def save(self):
        if self.image is None:
            return
        if not self.boxes:
            messagebox.showinfo('No boxes','Use Confirm background if there are no target objects, or Skip if unsure.')
            return
        self.commit()

    def negative(self):
        if self.image is None:
            return
        if self.boxes and not messagebox.askyesno('Remove boxes?','This will remove all boxes from this copy of the image. Continue?'):
            return
        self.commit(negative=True)

    def skip(self):
        if self.image is None:
            return
        if self.boxes!=self.original and not messagebox.askyesno('Skip?','Discard unsaved edits for this image?'):
            return
        self.i+=1
        self.load()

    def quit(self):
        if self.image is not None and self.boxes!=self.original and not messagebox.askyesno('Quit?','Discard unsaved edits for this image?'):
            return
        self.window.destroy()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',choices=['train','valid','test'],default='valid')
    p.add_argument('--all',action='store_true',help='Review non-empty labels too')
    p.add_argument('--revisit',action='store_true',help='Include previously reviewed images')
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    args=p.parse_args()
    dest=prepare(args.root.resolve())
    print('Editing only:',dest)
    window=tk.Tk()
    Reviewer(window,dest,args.split,args.all,args.revisit)
    window.mainloop()

if __name__=='__main__':
    main()
