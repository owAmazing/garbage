
import torch
from ultralytics import YOLO

def main():
    # 檢查 GPU
    if not torch.cuda.is_available():
        raise RuntimeError(
            "無法使用 CUDA，請檢查 PyTorch 安裝"
        )

    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA:", torch.version.cuda)

    # 載入 YOLO11 Nano
    model = YOLO("yolo11n.pt")

    # 使用 RTX 4060 訓練
    model.train(
        data="dataset/data.yaml",
        epochs=100,
        imgsz=512,
        batch=8,
        device=0,       # RTX 4060
        amp=True,       # 自動混合精度訓練
        workers=2,
        plots=True,
        project="runs/detect",
        name="garbage_gpu"
    )

if __name__ == "__main__":
    main()
