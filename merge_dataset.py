"""Merge a Roboflow YOLO detection dataset into a three-class dataset.
Run from garbage_project. Requires PyYAML (pip install pyyaml).
"""
import argparse
import hashlib
import random
import shutil
from collections import Counter
from pathlib import Path
import math
import yaml

EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}
TARGETS = {'paper', 'plastic', 'metal'}

def read_yaml(root):
    with (root / 'data.yaml').open(encoding='utf-8-sig') as f:
        data = yaml.safe_load(f)
    names = data['names']
    names = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
    if sorted(names) != list(range(len(names))):
        raise ValueError(f'Non-contiguous class IDs: {root}')
    return data, names

def norm(s):
    return str(s).strip().lower()

def split_dirs(root, split, required=True):
    aliases = ('valid', 'val', 'validation') if split == 'val' else (split,)
    options = [(root / s / 'images', root / s / 'labels') for s in aliases]
    options += [(root / 'images' / s, root / 'labels' / s) for s in aliases]
    found = [(i, l) for i, l in options if i.is_dir()]
    if len(found) > 1:
        raise ValueError(f'Ambiguous {split} layout in {root}')
    if not found:
        if required:
            raise FileNotFoundError(f'Cannot find {split} images in {root}')
        return None
    if not found[0][1].is_dir():
        raise FileNotFoundError(found[0][1])
    return found[0]

def images(folder):
    return sorted(p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in EXTS)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original', default='dataset')
    p.add_argument('--source', default='garbage_classification_3')
    p.add_argument('--output', default='dataset_v2')
    p.add_argument('--plastic', type=int, default=600)
    p.add_argument('--paper', type=int, default=200)
    p.add_argument('--metal', type=int, default=200)
    p.add_argument('--include-cardboard', action='store_true')
    args = p.parse_args()
    old, src, out = (Path(x).resolve() for x in (args.original, args.source, args.output))
    if out.exists():
        raise FileExistsError(f'{out} already exists. Choose a new --output.')
    if old == src or old in src.parents or src in old.parents or any(r in out.parents or out in r.parents for r in (old, src)):
        raise ValueError('Use separate, non-nested dataset folders.')
    quotas = {k: getattr(args, k) for k in ('plastic', 'paper', 'metal')}
    if min(quotas.values()) < 0:
        raise ValueError('Quotas must be non-negative.')
    old_cfg, old_names = read_yaml(old)
    _, new_names = read_yaml(src)
    target_ids = {norm(v): k for k, v in old_names.items()}
    if set(target_ids) != TARGETS or len(old_names) != 3:
        raise ValueError(f'Expected original paper, metal, plastic classes, found {old_names}. Adjust mapping after checking data.yaml.')
    mapped = {k: norm(v) for k, v in new_names.items()}
    if args.include_cardboard:
        mapped = {k: 'paper' if v == 'cardboard' else v for k, v in mapped.items()}
    if not TARGETS.issubset(mapped.values()):
        raise ValueError(f'Expected source paper, metal, plastic classes, found {new_names}')
    print('Original names:', old_names)
    print('Source names:', new_names)
    print('ID mapping:', {k: target_ids[v] for k, v in mapped.items() if v in target_ids})
    splits = {s: split_dirs(old, s, s != 'test' or bool(old_cfg.get('test'))) for s in ('train', 'val', 'test')}
    seen = {digest(im) for pair in splits.values() if pair for im in images(pair[0])}
    si, sl = split_dirs(src, 'train')
    candidates = images(si)
    random.Random(42).shuffle(candidates)
    counts, objects, skipped = Counter(), Counter(), Counter()
    selected = []
    for im in candidates:
        if all(counts[k] >= quotas[k] for k in quotas):
            break
        label = sl / im.relative_to(si).with_suffix('.txt')
        if not label.is_file():
            skipped['missing_label'] += 1
            continue
        rows, classes = [], []
        try:
            for line in label.read_text(encoding='utf-8-sig').splitlines():
                if not line.strip():
                    continue
                parts = line.split()
                if len(parts) != 5:
                    raise ValueError('Not YOLO detection')
                cid = int(parts[0])
                coords = [float(x) for x in parts[1:]]
                if cid not in mapped or not all(math.isfinite(x) and 0 <= x <= 1 for x in coords) or min(coords[2:]) <= 0:
                    raise ValueError('Invalid annotation')
                name = mapped[cid]
                if name in target_ids:
                    rows.append(' '.join([str(target_ids[name]), *parts[1:]]))
                    classes.append(name)
        except (ValueError, UnicodeError):
            skipped['invalid_label'] += 1
            continue
        if not rows:
            skipped['no_target'] += 1
            continue
        # Mixed-class image is assigned to one sampling quota only;
        # all target bounding boxes are preserved.
        group = next((k for k in quotas if k in classes and counts[k] < quotas[k]), None)
        if group is None:
            skipped['quota_full'] += 1
            continue
        h = digest(im)
        if h in seen:
            skipped['exact_duplicate'] += 1
            continue
        seen.add(h)
        selected.append((im, h, rows))
        counts[group] += 1
        objects.update(classes)
    if not selected:
        raise RuntimeError('No new eligible images selected. No output created.')
    shutil.copytree(old, out, ignore=shutil.ignore_patterns('*.cache', '*.cache.npy'))
    oi, ol = (out / d.relative_to(old) for d in splits['train'])
    for im, h, rows in selected:
        stem = 'gc3_' + h
        dest = oi / (stem + im.suffix.lower())
        lab = ol / (stem + '.txt')
        if dest.exists() or lab.exists():
            raise FileExistsError(f'Unexpected collision: {stem}')
        shutil.copy2(im, dest)
        lab.write_text('\n'.join(rows) + '\n', encoding='utf-8')
    cfg = {'path': out.as_posix(), 'names': old_names, 'nc': len(old_names)}
    for s, pair in splits.items():
        if pair:
            cfg[s] = pair[0].relative_to(old).as_posix()
    (out / 'data.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding='utf-8')
    print('Added images:', len(selected))
    print('Sampling groups:', dict(counts))
    print('Added bounding boxes by class:', dict(objects))
    print('Skipped:', dict(skipped))
    print('Original split image counts:', {s: len(images(pair[0])) for s, pair in splits.items() if pair})
    print('Output:', out / 'data.yaml')
    print('Review labels and near-duplicates before training. Exact hashes cannot detect resized/augmented duplicates.')

if __name__ == '__main__':
    main()
