#!/usr/bin/env python3
"""Run in the Windows YOLO training environment, not on the arm."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--imgsz", type=int, default=512)
    p.add_argument("--opset", type=int, default=12)
    a = p.parse_args()
    if a.imgsz < 32 or a.imgsz % 32:
        p.error("--imgsz must be a positive multiple of 32")
    if not a.weights.is_file():
        p.error("weights file not found")
    from ultralytics import YOLO

    model = YOLO(str(a.weights))
    if model.task != "detect":
        raise ValueError(f"Expected detect model, got {model.task!r}")
    names = model.names
    ids = {int(k): str(v).strip().lower() for k, v in names.items()}
    if set(ids) != {0, 1, 2} or set(ids.values()) != {"paper", "plastic", "metal"}:
        raise ValueError(f"Unexpected class mapping: {ids!r}; verify data.yaml first")
    output = Path(model.export(format="onnx", imgsz=a.imgsz,
                               opset=a.opset, dynamic=False, simplify=True,
                               nms=False, batch=1, device="cpu"))
    if not output.is_file():
        raise FileNotFoundError(output)
    manifest = {"format": "raw_yolo_detect_4plus_nc", "input_size": a.imgsz,
                "names": [ids[i] for i in range(3)],
                "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}
    path = output.with_suffix(".json")
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"ONNX: {output.resolve()}\nManifest: {path.resolve()}")
    print("Class IDs:", ids)


if __name__ == "__main__":
    main()
