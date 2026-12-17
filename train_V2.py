
from ultralytics import YOLO
from pathlib import Path


def main():

    root = Path(__file__).resolve().parent

    # 原本訓練完成的模型
    model_path = (
        root / "runs/detect/runs/detect/"
        "garbage_gpu/weights/best.pt"
    )

    # 合併後的新資料集
    data_path = root / "dataset_v2/data.yaml"

    # 檢查檔案是否存在
    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    if not data_path.is_file():
        raise FileNotFoundError(data_path)

    # 載入原本的模型權重
    model = YOLO(str(model_path))

    # 使用新版資料集進行 Fine-tuning
    model.train(
        data=str(data_path),
        epochs=50,
        imgsz=512,
        batch=16,
        device=0,

        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,

        patience=20,
        workers=4,
        amp=True,

        seed=42,
        deterministic=True,

        plots=True,
        save=True,
        save_period=10,

        project=str(root / "runs/detect"),
        name="garbage_v2",
        exist_ok=False,

        resume=False
    )


if __name__ == "__main__":
    main()
