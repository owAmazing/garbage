
from pathlib import Path
from collections import Counter
import math
import yaml

ROOT = Path(__file__).resolve().parent
YAML_PATH = ROOT / "data.yaml"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ==========================================
# 1. 讀取 data.yaml
# ==========================================

with open(YAML_PATH, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

names = config["names"]

if isinstance(names, list):
    names = dict(enumerate(names))
else:
    names = {int(k): v for k, v in names.items()}

nc = len(names)

print("=" * 60)
print("Class ID mapping")
print("=" * 60)

for class_id, name in sorted(names.items()):
    print(f"Class ID {class_id}: {name}")

expected = {"paper", "plastic", "metal"}

if {str(n).lower() for n in names.values()} != expected:
    print("[WARNING] 類別名稱與預期不符")

if set(names) != set(range(nc)):
    print("[WARNING] Class ID 必須從 0 連續編號")

if config.get("nc", nc) != nc:
    print("[WARNING] nc 與 names 數量不一致")

for key in ("path", "train", "val", "test"):
    print(f"{key}: {config.get(key)}")


# ==========================================
# 2. 尋找資料夾
# ==========================================

def find_split(split):
    aliases = ["valid", "val"] if split == "valid" else [split]

    for name in aliases:
        candidates = [
            (ROOT / name / "images",
             ROOT / name / "labels"),

            (ROOT / "images" / name,
             ROOT / "labels" / name)
        ]

        for image_dir, label_dir in candidates:
            if image_dir.is_dir():
                return image_dir, label_dir

    return None, None


# ==========================================
# 3. 檢查各資料集
# ==========================================

issues = []


def check_split(split):

    image_dir, label_dir = find_split(split)

    if image_dir is None:
        print(f"\n[SKIP] 找不到 {split} 資料夾")
        return

    images = sorted(
        p for p in image_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )

    class_instances = Counter()
    class_images = Counter()

    missing = 0
    empty = 0
    invalid_id = 0
    invalid_bbox = 0
    invalid_format = 0
    no_valid_objects = 0
    orphan = 0

    expected_labels = set()

    print("\n" + "=" * 60)
    print(f"Checking: {split.upper()}")
    print("=" * 60)

    print(f"Images: {image_dir}")
    print(f"Labels: {label_dir}")

    for image in images:

        relative = image.relative_to(image_dir)
        label = (label_dir / relative).with_suffix(".txt")

        expected_labels.add(label)

        # 沒有對應的標註檔案
        if not label.exists():
            missing += 1
            no_valid_objects += 1
            issues.append(f"[MISSING] {image}")
            continue

        content = label.read_text(
            encoding="utf-8-sig"
        ).strip()

        # 標註檔案存在，但是沒有內容
        if not content:
            empty += 1
            no_valid_objects += 1
            issues.append(f"[EMPTY] {label}")
            continue

        found_classes = set()

        for line_number, line in enumerate(
            content.splitlines(), start=1
        ):
            parts = line.split()

            if not parts:
                continue

            # YOLO Detection 格式必須有 5 個欄位
            if len(parts) != 5:
                invalid_format += 1
                issues.append(
                    f"[FORMAT] {label}:{line_number} {line}"
                )
                continue

            try:
                class_id = int(parts[0])
                x, y, w, h = map(float, parts[1:])
            except ValueError:
                invalid_format += 1
                issues.append(
                    f"[FORMAT] {label}:{line_number} {line}"
                )
                continue

            # 檢查 Class ID
            if class_id not in names:
                invalid_id += 1
                issues.append(
                    f"[CLASS ID] {label}:{line_number} {line}"
                )
                continue

            # 檢查 Bounding Box
            coords = [x, y, w, h]

            valid_bbox = (
                all(math.isfinite(v) for v in coords)
                and all(0 <= v <= 1 for v in coords)
                and w > 0
                and h > 0
            )

            if not valid_bbox:
                invalid_bbox += 1
                issues.append(
                    f"[BBOX] {label}:{line_number} {line}"
                )
                continue

            # 檢查 Bounding Box 是否超出圖片邊界
            eps = 1e-6

            if (
                x - w / 2 < -eps
                or y - h / 2 < -eps
                or x + w / 2 > 1 + eps
                or y + h / 2 > 1 + eps
            ):
                issues.append(
                    f"[BBOX EDGE] {label}:{line_number} {line}"
                )

            class_instances[class_id] += 1
            found_classes.add(class_id)

        if not found_classes:
            no_valid_objects += 1

        for class_id in found_classes:
            class_images[class_id] += 1

    # 檢查沒有對應圖片的標註
    if label_dir.is_dir():
        for label in label_dir.rglob("*.txt"):
            if label not in expected_labels:
                orphan += 1
                issues.append(f"[ORPHAN] {label}")

    # ======================================
    # 輸出檢查結果
    # ======================================

    print(f"Total images        : {len(images)}")
    print(f"Total instances     : {sum(class_instances.values())}")
    print(f"Missing labels      : {missing}")
    print(f"Empty labels        : {empty}")
    print(f"Invalid class IDs   : {invalid_id}")
    print(f"Invalid bbox        : {invalid_bbox}")
    print(f"Invalid format      : {invalid_format}")
    print(f"Orphan labels       : {orphan}")
    print(f"No valid objects    : {no_valid_objects}")

    if images:
        ratio = no_valid_objects / len(images) * 100
        print(f"No object ratio     : {ratio:.2f}%")

    print("\nClass distribution:")
    print(f"{'Class':<15}{'Images':>10}{'Instances':>12}")

    for class_id, name in sorted(names.items()):
        print(
            f"{name:<15}"
            f"{class_images[class_id]:>10}"
            f"{class_instances[class_id]:>12}"
        )


# ==========================================
# 4. 執行檢查
# ==========================================

for split in ["train", "valid", "test"]:
    check_split(split)


# ==========================================
# 5. 儲存問題清單
# ==========================================

report = ROOT.parent / "dataset_check_report.txt"

report.write_text(
    "\n".join(issues) if issues else "No issues found.",
    encoding="utf-8"
)

print("\n" + "=" * 60)
print(f"Total issue records: {len(issues)}")
print(f"Report saved to: {report}")
print("=" * 60)
