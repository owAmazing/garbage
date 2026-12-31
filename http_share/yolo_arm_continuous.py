#!/usr/bin/env python3
"""YOLO11 fixed-position sorting: one cycle or supervised continuous operation."""
import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box: tuple  # x1,y1,x2,y2 in original image pixels


def iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = w * h
    union = ((a[2] - a[0]) * (a[3] - a[1])
             + (b[2] - b[0]) * (b[3] - b[1]) - intersection)
    return intersection / union if union > 0 else 0.0


def class_nms(detections, threshold=0.45):
    ordered = sorted(detections, key=lambda d: -d.confidence)
    kept = []
    for d in ordered:
        if not any(d.label == old.label and iou(d.box, old.box) > threshold
                   for old in kept):
            kept.append(d)
    return kept


def decode(raw, names, geometry, frame_shape, threshold=0.25):
    """Decode raw (1, 4+nc, N) or (1,N,4+nc) YOLO detection output."""
    arr = np.asarray(raw)
    nf = 4 + len(names)
    if arr.ndim != 3 or arr.shape[0] != 1:
        raise ValueError(f"Expected batch-1 raw detection output, got {arr.shape}")
    if arr.shape[1] == nf and arr.shape[2] != nf:
        rows = arr[0].T
    elif arr.shape[2] == nf and arr.shape[1] != nf:
        rows = arr[0]
    else:
        raise ValueError(f"Unexpected/ambiguous output shape {arr.shape}")
    if not np.isfinite(rows).all():
        raise ValueError("Non-finite model output")
    if np.any(rows[:, 4:] < -1e-6) or np.any(rows[:, 4:] > 1 + 1e-6):
        raise ValueError("Expected class probabilities in [0,1]; check export")
    indices = np.argmax(rows[:, 4:], axis=1)
    scores = rows[np.arange(len(rows)), 4 + indices]
    selected = np.where(scores >= threshold)[0]
    # Too many candidates may indicate incorrect model/preprocessing; never move.
    if len(selected) > 300:
        raise ValueError("Excessive detection candidates; verify model output")
    sx, sy, pad_x, pad_y = geometry
    height, width = frame_shape[:2]
    detections = []
    for i in selected:
        cx, cy, bw, bh = map(float, rows[i, :4])
        if bw <= 0 or bh <= 0:
            continue
        x1 = max(0., (cx - bw / 2 - pad_x) / sx)
        y1 = max(0., (cy - bh / 2 - pad_y) / sy)
        x2 = min(float(width), (cx + bw / 2 - pad_x) / sx)
        y2 = min(float(height), (cy + bh / 2 - pad_y) / sy)
        if x2 <= x1 or y2 <= y1:
            continue
        detections.append(Detection(names[int(indices[i])], float(scores[i]),
                                    (x1, y1, x2, y2)))
    return class_nms(detections)


def preprocess(cv2, frame, size):
    h, w = frame.shape[:2]
    ratio = min(size / w, size / h)
    nw, nh = max(1, round(w * ratio)), max(1, round(h * ratio))
    resized = cv2.resize(frame, (nw, nh))
    left, top = (size - nw) // 2, (size - nh) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[top:top+nh, left:left+nw] = resized
    # Explicit RGB BCHW preprocessing; also works if cv2 was built without DNN.
    blob = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None],
                                dtype=np.float32) / np.float32(255)
    return blob, (nw / w, nh / h, left, top)


def inside(box, roi):
    return (roi[0] <= box[0] < box[2] <= roi[2]
            and roi[1] <= box[1] < box[3] <= roi[3])


def candidate(detections, roi, min_conf):
    # First prototype: only one object in the camera image.
    if len(detections) != 1:
        return None, f"Require exactly one detection; observed {len(detections)}"
    d = detections[0]
    if roi is not None and not inside(d.box, roi):
        return None, "Detection is not fully inside the calibrated pick ROI"
    if d.confidence < min_conf:
        return None, f"Confidence {d.confidence:.3f} below {min_conf:.3f}"
    return d, "candidate"


class Stability:
    def __init__(self, minimum, min_iou=0.5):
        self.minimum = minimum
        self.min_iou = min_iou
        self.first = self.previous = None
        self.count = 0

    def update(self, d):
        if d is None:
            self.first = self.previous = None
            self.count = 0
        elif (self.first is None or d.label != self.first.label
              or iou(d.box, self.first.box) < self.min_iou
              or iou(d.box, self.previous.box) < self.min_iou):
            self.first = self.previous = d
            self.count = 1
        else:
            self.previous = d
            self.count += 1
        return self.count >= self.minimum


def read_manifest(model_path, manifest_path):
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if data.get("format") != "raw_yolo_detect_4plus_nc":
        raise ValueError("Invalid export format manifest")
    names, size = data.get("names"), data.get("input_size")
    if (not isinstance(names, list) or len(names) != 3
            or set(names) != {"paper", "plastic", "metal"}):
        raise ValueError(f"Invalid class mapping: {names!r}")
    if type(size) is not int or size < 32 or size % 32:
        raise ValueError("Invalid input size")
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != data.get("sha256"):
        raise ValueError("ONNX/manifest hash mismatch; do not use an unrelated mapping")
    return names, size


def draw(cv2, frame, detections, roi, status):
    frame = frame.copy()
    if roi:
        cv2.rectangle(frame, tuple(roi[:2]), tuple(roi[2:]), (255, 190, 0), 2)
    for d in detections:
        x1, y1, x2, y2 = map(round, d.box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(frame, f"{d.label} {d.confidence:.2f}", (x1, max(15, y1-6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 2)
    cv2.putText(frame, status[:100], (5, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (255, 255, 255), 1)
    return frame


def arm_command(arm, config, label, execute=False):
    if label not in ("paper", "plastic", "metal"):
        raise ValueError("Unknown arm category")
    cmd = [sys.executable, str(arm.resolve()), "--config",
           str(config.resolve()), "sort", label]
    if execute:
        cmd.append("--execute")
    return cmd


def run_arm(a, d):
    if not a.arm.is_file() or not a.config.is_file():
        raise FileNotFoundError("Specify verified --arm and --config paths")
    print("Checking existing controller in dry-run mode:", flush=True)
    subprocess.run(arm_command(a.arm, a.config, d.label), check=True)
    if not a.execute:
        print("DRY RUN complete; physical motion not verified.")
        return
    if not sys.stdin.isatty():
        raise ValueError("Physical test requires an interactive terminal")
    print("Verify the arm starts at its calibrated home pose, the object is "
          "still at the fixed pick point, the work area is clear, and the "
          "motor power cutoff is accessible. Do not reach into the work area.")
    if getattr(a, "auto_execute", False):
        print(f"AUTO EXECUTE: {d.label}, running exactly one physical cycle.", flush=True)
    else:
        expected = f"SORT {d.label.upper()}"
        if input(f"Type '{expected}' to run exactly one physical cycle: ").strip() != expected:
            print("Cancelled. No motion command sent.")
            return
    subprocess.run(arm_command(a.arm, a.config, d.label, execute=True), check=True)
    print("Controller completed. Verify actual grasp and deposit manually.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--backend", choices=("opencv", "onnxruntime"), default="opencv",
                   help="CPU inference backend; ORT requires installed onnxruntime")
    p.add_argument("--manifest", type=Path)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--camera", default=None, help="Camera index or /dev/video0")
    p.add_argument("--roi", type=int, nargs=4, metavar=("X1", "Y1", "X2", "Y2"),
                   help="Optional calibrated pick rectangle; omit for whole-frame fixed-position sorting")
    p.add_argument("--detect-conf", type=float, default=0.25)
    p.add_argument("--sort-conf", type=float, default=0.65)
    p.add_argument("--stable", type=int, default=3)
    p.add_argument("--max-frames", type=int, default=30, help="Max frames per detection or rearming phase")
    p.add_argument("--max-seconds", type=float, default=120, help="Max seconds per detection or rearming phase")
    p.add_argument("--continuous", action="store_true", help="Wait for a clear scene after each successful controller cycle; then recognize again")
    p.add_argument("--clear-frames", type=int, default=3, help="Consecutive frames with no detections required before rearming")
    p.add_argument("--arm", type=Path, default=Path("robot_arm.py"))
    p.add_argument("--config", type=Path, default=Path("arm_sort_draft.json"))
    p.add_argument("--preview", type=Path, help="Save annotated frame as image")
    action = p.add_mutually_exclusive_group()
    action.add_argument("--arm-dry-run", action="store_true")
    action.add_argument("--execute", action="store_true",
                        help="One physically confirmed cycle; otherwise no motion")
    action.add_argument("--auto-execute", action="store_true",
                        help="Automatically execute after stable detection; without --continuous, run one cycle only")
    a = p.parse_args()
    a.execute = a.execute or a.auto_execute
    if not (0.01 <= a.detect_conf <= a.sort_conf <= 1):
        p.error("require 0.01 <= detect-conf <= sort-conf <= 1")
    if a.stable < 1 or a.max_frames < a.stable or not math.isfinite(a.max_seconds) or a.max_seconds <= 0:
        p.error("require at least 1 stable frame and valid frame/time limits")
    if a.continuous:
        if not (a.auto_execute or a.arm_dry_run):
            p.error("--continuous requires --auto-execute or --arm-dry-run")
        if a.clear_frames < 2 or a.max_frames < a.clear_frames:
            p.error("continuous operation requires at least 2 clear frames and sufficient max-frames")
    if (a.execute or a.arm_dry_run) and a.camera is None:
        p.error("controller invocation requires a live camera")
    decision_mode = a.camera is not None and (a.roi is not None or a.arm_dry_run or a.execute)
    if a.execute and not sys.stdin.isatty():
        p.error("--execute requires interactive terminal")
    if a.auto_execute:
        if a.continuous:
            print("WARNING: CONTINUOUS AUTO EXECUTE ENABLED. Motion can begin automatically whenever armed. Supervise operation, keep people outside the workspace, feed objects without reaching into the workspace, and keep motor power cutoff accessible.", flush=True)
        else:
            print("WARNING: AUTO EXECUTE ENABLED. Exactly one physical cycle may begin automatically after stable detection.", flush=True)
        print("Verify calibrated home pose and place exactly one object at the fixed pick point before sorting.", flush=True)
    import cv2
    names, size = read_manifest(a.model, a.manifest or a.model.with_suffix(".json"))
    print(f"Classes: {dict(enumerate(names))}, input: {size}x{size}")
    if a.backend == "opencv":
        net = cv2.dnn.readNetFromONNX(str(a.model))
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

        def forward(blob):
            net.setInput(blob)
            return net.forward()
    else:
        import onnxruntime as ort
        session = ort.InferenceSession(str(a.model), providers=["CPUExecutionProvider"])
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("Expected one model input and one raw detection output")

        def forward(blob):
            return session.run([outputs[0].name], {inputs[0].name: blob})[0]
    print("Inference backend:", a.backend, flush=True)
    # Keep the loaded model across cycles. Reopen the camera after each arm
    # operation, so old buffered frames from motion are not reused.
    waiting_clear = False
    frame_shape = None
    frame_number = 0
    cycles = 0
    if decision_mode and a.roi is None:
        print("Whole-frame sorting: ROI disabled. Place one object at the calibrated physical pick point.", flush=True)
    while True:
        stability = Stability(a.stable, min_iou=0.0 if a.roi is None else 0.5)
        cap = None
        decision = None
        clear_count = 0
        clear_confirmed = False
        start = time.monotonic()
        try:
            if a.camera is not None:
                source = int(a.camera) if a.camera.isdigit() else a.camera
                cap = cv2.VideoCapture(source)
                if not cap.isOpened():
                    raise OSError(f"Cannot open camera {a.camera}")
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            frames = a.max_frames if decision_mode else 1
            for _ in range(frames):
                if time.monotonic() - start > a.max_seconds:
                    break
                if cap is not None:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        raise OSError("Camera frame read failed")
                else:
                    frame = cv2.imread(str(a.image))
                    if frame is None:
                        raise OSError(f"Cannot read {a.image}")
                h, w = frame.shape[:2]
                if frame_shape is not None and frame_shape != (h, w):
                    raise ValueError("Camera dimensions changed; restart the test")
                frame_shape = h, w
                if a.roi and not (0 < a.roi[0] < a.roi[2] < w and
                                  0 < a.roi[1] < a.roi[3] < h):
                    raise ValueError(f"ROI must lie strictly inside {w}x{h} frame")
                t = time.monotonic()
                blob, geometry = preprocess(cv2, frame, size)
                raw = forward(blob)
                ds = decode(raw, names, geometry, frame.shape, a.detect_conf)
                elapsed = (time.monotonic() - t) * 1000
                frame_number += 1
                print(f"Frame {frame_number}: {w}x{h}, inference+decode {elapsed:.1f} ms", flush=True)
                for d in ds:
                    print(f"  {d.label} conf={d.confidence:.3f} box={tuple(map(round,d.box))}")
                status = "Preview only"
                if waiting_clear:
                    # Any detection at detect-conf blocks rearming, even if it
                    # does not meet sort-conf. A clear frame is NOT proof of
                    # physical absence; supervision remains necessary.
                    clear_count = clear_count + 1 if not ds else 0
                    status = f"Waiting for clear scene: {clear_count}/{a.clear_frames}"
                    clear_confirmed = clear_count >= a.clear_frames
                elif decision_mode or a.roi is not None:
                    d, status = candidate(ds, a.roi, a.sort_conf)
                    stable = stability.update(d)
                    if d is not None:
                        status = f"{d.label}: stable {stability.count}/{a.stable}"
                    if stable and a.camera is not None:
                        decision = d
                print(status, flush=True)
                if a.preview:
                    if not cv2.imwrite(str(a.preview), draw(cv2, frame, ds, a.roi, status)):
                        raise OSError(f"Cannot save preview {a.preview}")
                if decision is not None or clear_confirmed:
                    break
        finally:
            if cap is not None:
                cap.release()
        expired = time.monotonic() - start > a.max_seconds
        if waiting_clear:
            if expired or not clear_confirmed:
                print("STOP: clear scene not confirmed within phase limit. No further arm commands sent.", flush=True)
                return 1
            waiting_clear = False
            print("READY: clear scene confirmed by vision. Waiting for next object.", flush=True)
            continue
        if decision is None or expired:
            if a.continuous:
                print("STOP: no stable sorting decision within phase limit. No further arm commands sent.", flush=True)
            else:
                print("No stable sorting decision. No arm command sent.", flush=True)
            return 0
        print(f"DECISION: {decision.label} conf={decision.confidence:.3f}", flush=True)
        if a.execute or a.arm_dry_run:
            # check=True in run_arm; any controller error stops the whole
            # program, and no retry or subsequent cycle is attempted.
            run_arm(a, decision)
        else:
            print("Predict only; no arm command sent.")
        if not a.continuous:
            return 0
        cycles += 1
        print(f"Cycle {cycles}: controller returned successfully. Waiting for clear scene before next object.", flush=True)
        waiting_clear = True


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("STOP: interrupted. If motion started, existing PWM may remain active.",
              file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"STOP: {exc}. No automatic retry; if motion started, existing PWM "
              "may remain active.", file=sys.stderr)
        raise SystemExit(1)
