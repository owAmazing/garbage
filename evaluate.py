
from pathlib import Path
from ultralytics import YOLO

def main():
    # 專題資料夾位置
    ROOT = Path(__file__).resolve().parent

    # 訓練完成的模型
    model_path = (
        ROOT / "runs" / "detect" / "runs"
        / "detect" / "garbage_gpu"
        / "weights" / "best.pt"
    )

    # 資料集設定
    data_path = ROOT / "dataset" / "data.yaml"

    # 確認檔案存在
    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    if not data_path.is_file():
        raise FileNotFoundError(data_path)

    print("使用模型:", model_path)
    print("資料集:", data_path)

    model = YOLO(str(model_path))

    # 執行驗證
    metrics = model.val(
        data=str(data_path),
        split="val",
        imgsz=512,
        batch=8,
        device=0,
        workers=0,
        plots=True,
        project=str(ROOT / "runs" / "evaluate"),
        name="validation",
        exist_ok=True
    )

    # 輸出評估指標
    print("\n========== Evaluation ==========")
    print(f"Precision : {metrics.box.mp:.4f}")
    print(f"Recall    : {metrics.box.mr:.4f}")
    print(f"mAP50     : {metrics.box.map50:.4f}")
    print(f"mAP50-95  : {metrics.box.map:.4f}")
    print("================================")


if __name__ == "__main__":
    main()
