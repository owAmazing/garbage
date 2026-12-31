
from pathlib import Path
import shutil
import yaml

SOURCE = Path(__file__).resolve().parent
DEST = SOURCE.parent / "dataset_v3_clean"

EXTS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".webp"
}

# 避免覆蓋已存在的資料集
if DEST.exists():
    raise FileExistsError(
        f"Destination already exists: {DEST}"
    )

for split in ["train", "valid", "test"]:

    src_images = SOURCE / split / "images"
    src_labels = SOURCE / split / "labels"

    dst_images = DEST / split / "images"
    dst_labels = DEST / split / "labels"

    dst_images.mkdir(parents=True, exist_ok=True)
    dst_labels.mkdir(parents=True, exist_ok=True)

    copied = 0
    excluded = 0

    for image in sorted(src_images.rglob("*")):

        if not image.is_file():
            continue

        if image.suffix.lower() not in EXTS:
            continue

        # 暫時排除所有 GC3 圖片
        if image.name.startswith("gc3_"):
            excluded += 1
            continue

        relative = image.relative_to(src_images)

        label = (
            src_labels / relative
        ).with_suffix(".txt")

        target_image = dst_images / relative

        target_label = (
            dst_labels / relative
        ).with_suffix(".txt")

        if not label.exists():
            raise FileNotFoundError(
                f"Missing label: {label}"
            )

        target_image.parent.mkdir(
            parents=True, exist_ok=True
        )

        target_label.parent.mkdir(
            parents=True, exist_ok=True
        )

        shutil.copy2(image, target_image)
        shutil.copy2(label, target_label)

        copied += 1

    print("=" * 50)
    print(f"Split: {split}")
    print(f"Copied: {copied}")
    print(f"Excluded GC3: {excluded}")

# 建立新的 data.yaml
config = {
    "path": DEST.as_posix(),
    "train": "train/images",
    "val": "valid/images",
    "test": "test/images",
    "nc": 3,
    "names": {
        0: "Paper",
        1: "Plastic",
        2: "metal"
    }
}

with open(
    DEST / "data.yaml",
    "w",
    encoding="utf-8"
) as f:
    yaml.safe_dump(
        config,
        f,
        sort_keys=False,
        allow_unicode=True
    )

print("=" * 50)
print("Dataset created successfully.")
print(f"Output: {DEST}")
