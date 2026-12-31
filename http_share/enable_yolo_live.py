#!/usr/bin/env python3
"""Create a new YOLO program with local-network live preview, preserving the source.

Usage: python3 enable_yolo_live.py /root/yolo/yolo_arm_continuous.py
The original file is never overwritten.
"""
import argparse
import ast
from pathlib import Path
import sys

WEB_CODE = r'''
# --- Live preview: standard-library HTTP server and one camera capture thread ---
import atexit
import itertools
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

_WEB_HTML = """<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>垃圾分類機械臂｜即時辨識</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#111820;color:#e8eff4;font:16px system-ui,sans-serif}
main{max-width:1600px;margin:auto;padding:24px}
h1{font-size:26px;margin:0 0 8px}.note{color:#aebdca;margin:0 0 20px;line-height:1.6}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
.panel{border:1px solid #344453;border-radius:12px;overflow:hidden;background:#1d2832}
.panel h2{font-size:17px;margin:0;padding:14px}
.panel img{width:100%;aspect-ratio:16/9;object-fit:contain;background:#080e14;display:block}
.info{padding:12px 14px;color:#adbfcc;font-size:14px;min-height:48px}
#status{margin:16px 0;padding:12px;border:1px solid #344453;border-radius:8px;white-space:pre-wrap}
@media(max-width:750px){main{padding:12px}.grid{grid-template-columns:1fr}}
</style>
</head>
<body><main>
<h1>垃圾分類機械臂｜即時辨識</h1>
<p class="note">左側為即時攝影機，右側為最近一次 YOLO 推論的原始影格與偵測框。右側只會在推論完成時更新，不會把舊的框套用到新的畫面上。</p>
<div class="grid">
<section class="panel"><h2>即時攝影機</h2><img id="raw" alt="等待攝影機影像"><div class="info" id="rawInfo">等待影像</div></section>
<section class="panel"><h2>YOLO 偵測結果</h2><img id="det" alt="等待 YOLO 推論"><div class="info" id="detInfo">等待推論</div></section>
</div>
<div id="status" role="status">正在連線…</div>
</main>
<script>
function pollImage(id,path,delay){
  const image=document.getElementById(id);
  function update(){image.src=path+'?t='+Date.now()}
  image.onload=()=>setTimeout(update,delay);
  image.onerror=()=>setTimeout(update,800);
  update();
}
pollImage('raw','/raw.jpg',200);
pollImage('det','/detected.jpg',900);
async function updateStatus(){
  try {
    const r=await fetch('/status.json',{cache:'no-store'});
    if(!r.ok) throw new Error('HTTP '+r.status);
    const s=await r.json();
    document.getElementById('rawInfo').textContent=s.raw_age_s===null?'等待攝影機':'最近影像：'+s.raw_age_s.toFixed(1)+' 秒前';
    document.getElementById('detInfo').textContent=s.frame===null?'等待 YOLO 推論':'第 '+s.frame+' 張 | 推論與解析 '+s.inference_ms.toFixed(0)+' ms | 結果更新於 '+s.result_age_s.toFixed(1)+' 秒前';
    document.getElementById('status').textContent=s.status+(s.camera_error?' | CAMERA ERROR: '+s.camera_error:'');
  } catch(e) {document.getElementById('status').textContent='HiFive 連線中斷或尚未啟動';}
  setTimeout(updateStatus,1000);
}
updateStatus();
</script>
</body></html>"""

class _PreviewCamera:
    """Capture continuously; each inference requests a newly acquired frame."""
    def __init__(self, cv2, source, owner):
        self.cv2 = cv2
        self.owner = owner
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            self.cap.release()
            raise OSError(f"Cannot open camera {source}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.condition = threading.Condition()
        self.stop = threading.Event()
        self.seq = 0
        self.frame = None
        self.error = None
        self.worker = threading.Thread(target=self._capture, name="webcam-capture", daemon=True)
        self.worker.start()

    def _capture(self):
        next_jpeg = 0.0
        try:
            while not self.stop.is_set():
                ok, frame = self.cap.read()
                if not ok or frame is None:
                    raise OSError("Camera frame read failed")
                with self.condition:
                    self.frame = frame
                    self.seq += 1
                    self.condition.notify_all()
                now = time.monotonic()
                # Drain camera continuously, but limit HTTP JPEG work to ~5 FPS.
                if now >= next_jpeg:
                    self.owner.publish_raw(frame)
                    next_jpeg = now + 0.2
        except Exception as e:
            with self.condition:
                self.error = str(e)
                self.condition.notify_all()
            self.owner.camera_failed(str(e))
        finally:
            self.cap.release()

    def isOpened(self):
        return self.error is None and not self.stop.is_set()

    def read(self):
        with self.condition:
            initial = self.seq
            ready = self.condition.wait_for(
                lambda: self.seq > initial or self.error is not None or self.stop.is_set(),
                timeout=5.0)
            if not ready or self.error is not None or self.stop.is_set():
                return False, None
            return True, self.frame.copy()

    def release(self):
        # Existing sorting code releases the camera between cycles.
        # Live preview must keep draining it while the arm is moving.
        pass

    def close(self):
        self.stop.set()
        with self.condition:
            self.condition.notify_all()
        self.worker.join(timeout=2.0)


class _LiveWebPreview:
    def __init__(self, cv2, bind, port):
        self.cv2 = cv2
        self.lock = threading.Lock()
        self.camera = None
        self.raw = self.result = None
        self.raw_time = self.result_time = None
        self.frame = self.inference_ms = None
        self.status = "Waiting for camera / YOLO"
        self.camera_error = None
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                route = urlsplit(self.path).path
                if route == "/":
                    data, mime = _WEB_HTML.encode("utf-8"), "text/html; charset=utf-8"
                elif route in ("/raw.jpg", "/detected.jpg"):
                    with outer.lock:
                        data = outer.raw if route == "/raw.jpg" else outer.result
                    if data is None:
                        self.send_error(503, "Waiting for image")
                        return
                    mime = "image/jpeg"
                elif route == "/status.json":
                    data, mime = json.dumps(outer.snapshot()).encode("utf-8"), "application/json"
                else:
                    self.send_error(404)
                    return
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", mime)
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError, TimeoutError):
                    pass

        self.server = ThreadingHTTPServer((bind, port), Handler)
        self.server.daemon_threads = True
        self.server_worker = threading.Thread(target=self.server.serve_forever,
                                              name="web-preview", daemon=True)
        self.server_worker.start()
        print(f"WEB PREVIEW: http://{bind}:{port}/", flush=True)

    def _jpeg(self, frame):
        h, w = frame.shape[:2]
        if w > 960:
            frame = self.cv2.resize(frame, (960, max(1, round(h * 960 / w))))
        ok, jpg = self.cv2.imencode(".jpg", frame, [int(self.cv2.IMWRITE_JPEG_QUALITY), 75])
        if not ok:
            raise OSError("JPEG encoding failed")
        return jpg.tobytes()

    def open_camera(self, source):
        if self.camera is None:
            self.camera = _PreviewCamera(self.cv2, source, self)
        return self.camera

    def publish_raw(self, frame):
        data = self._jpeg(frame)
        with self.lock:
            self.raw = data
            self.raw_time = time.monotonic()

    def publish_detection(self, frame, number, elapsed, status):
        data = self._jpeg(frame)
        with self.lock:
            self.result = data
            self.result_time = time.monotonic()
            self.frame = number
            self.inference_ms = elapsed
            self.status = status

    def camera_failed(self, message):
        with self.lock:
            self.camera_error = message

    def set_status(self, message):
        with self.lock:
            self.status = message

    def snapshot(self):
        with self.lock:
            now = time.monotonic()
            return {
                "raw_age_s": None if self.raw_time is None else now - self.raw_time,
                "result_age_s": None if self.result_time is None else now - self.result_time,
                "frame": self.frame, "inference_ms": self.inference_ms,
                "status": self.status, "camera_error": self.camera_error
            }

    def close(self):
        if self.camera is not None:
            self.camera.close()
        self.server.shutdown()
        self.server.server_close()

# --- End live preview ---
'''

def replace_once(src, old, new, label):
    if src.count(old) != 1:
        raise ValueError(f"Cannot safely locate {label} (found {src.count(old)}). "
                         "Your local program differs from the supported version; "
                         "no output written. Please share the current .py file.")
    return src.replace(old, new, 1)


def patch(src):
    if "_LiveWebPreview" in src:
        raise ValueError("Live preview already exists in source")
    # Validate current code before modifying.
    ast.parse(src)
    r = lambda src, old, new, label: replace_once(src, old, new, label)
    src = r(src, "\ndef main():", "\n" + WEB_CODE + "\ndef main():", "main function")
    src = r(src, "    a = p.parse_args()",
            '    p.add_argument("--web-port", type=int, default=0, help="Read-only HTTP preview (0=off)")\n'
            '    p.add_argument("--web-bind", default="127.0.0.1", help="HiFive LAN IP for browser preview")\n'
            '    a = p.parse_args()\n'
            '    if not 0 <= a.web_port <= 65535:\n'
            '        p.error("invalid web port")\n'
            '    if a.web_port and a.camera is None:\n'
            '        p.error("--web-port requires --camera")', "argument parsing")
    src = r(src, '    print("Inference backend:", a.backend, flush=True)',
            '    print("Inference backend:", a.backend, flush=True)\n'
            '    web = _LiveWebPreview(cv2, a.web_bind, a.web_port) if a.web_port else None\n'
            '    if web is not None:\n'
            '        atexit.register(web.close)\n'
            '    web_only = web is not None and not decision_mode', "inference setup")
    src = r(src, "                cap = cv2.VideoCapture(source)",
            "                cap = web.open_camera(source) if web is not None else cv2.VideoCapture(source)",
            "camera open")
    src = r(src,
            "                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)\n"
            "                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)",
            "                if web is None:\n"
            "                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)\n"
            "                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)", "camera settings")
    src = r(src, "            for _ in range(frames):",
            "            for _ in (itertools.count() if web_only else range(frames)):", "frame loop")
    src = r(src, "                if time.monotonic() - start > a.max_seconds:",
            "                if not web_only and time.monotonic() - start > a.max_seconds:",
            "phase time limit")
    src = r(src, "                print(status, flush=True)",
            "                print(status, flush=True)\n"
            "                if web is not None:\n"
            "                    web.publish_detection(draw(cv2, frame, ds, a.roi, status),\n"
            "                                          frame_number, elapsed, status)", "annotation publish")
    src = r(src, "            run_arm(a, decision)",
            '            if web is not None:\n'
            '                web.set_status(f"Controller running: {decision.label} (latest detection is frozen)")\n'
            '            run_arm(a, decision)\n'
            '            if web is not None:\n'
            '                web.set_status("Controller returned; physical result not verified")', "controller invocation")
    ast.parse(src)
    return src


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, help="New output file, default yolo_arm_live.py beside source")
    args = parser.parse_args()
    output = args.output or args.source.with_name("yolo_arm_live.py")
    if args.source.resolve() == output.resolve():
        parser.error("Refusing to overwrite original source")
    try:
        result = patch(args.source.read_text(encoding="utf-8"))
        with output.open("x", encoding="utf-8", newline="\n") as f:
            f.write(result)
    except (OSError, ValueError, SyntaxError) as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        return 1
    print(f"Created {output}. Original source unchanged.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
