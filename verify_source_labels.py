
from pathlib import Path
from collections import Counter
import hashlib

ROOT = Path(__file__).resolve().parent

ORIGINAL = ROOT / "dataset"
GC3 = ROOT / "garbage_classification_3"
MERGED = ROOT / "dataset_v2"

EXTS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".webp", ".tif", ".tiff"
}


def get_images(folder):
    return sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTS
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_labels(path):
    return Counter(
        tuple(line.split())
        for line in path.read_text(
            encoding="utf-8-sig"
        ).splitlines()
        if line.strip()
    )


# ==========================================
# 1. 比對 Original 資料集
# ==========================================

print("=" * 60)
print("Checking ORIGINAL dataset")
print("=" * 60)

for split in ["train", "valid", "test"]:

    original_labels = ORIGINAL / split / "labels"
    merged_labels = MERGED / split / "labels"

    same = 0
    changed = 0
    missing = 0
    empty = 0

    for label in original_labels.rglob("*.txt"):

        relative = label.relative_to(original_labels)
        target = merged_labels / relative

        rows = read_labels(label)

        if not rows:
            empty += 1

        if not target.exists():
            missing += 1
            continue

        if rows == read_labels(target):
            same += 1
        else:
            changed += 1

    print(f"\nSplit: {split}")
    print(f"Identical labels: {same}")
    print(f"Changed labels: {changed}")
    print(f"Missing labels: {missing}")
    print(f"Original empty labels: {empty}")


# ==========================================
# 2. 建立 GC3 原始圖片索引
# ==========================================

print("\n" + "=" * 60)
print("Indexing GC3 source images")
print("=" * 60)

src_images = GC3 / "train" / "images"
src_labels = GC3 / "train" / "labels"

index = {}

for image in get_images(src_images):

    h = digest(image)

    label = (
        src_labels / image.relative_to(src_images)
    ).with_suffix(".txt")

    if label.exists():
        index.setdefault(h, []).append((image, label))

print(f"Unique source image hashes: {len(index)}")


# ==========================================
# 3. 比對合併後 GC3 標註
# ==========================================

print("\n" + "=" * 60)
print("Checking merged GC3 annotations")
print("=" * 60)

same = 0
changed = 0
not_found = 0

high_paper = []

merged_labels = MERGED / "train" / "labels"

for label in merged_labels.rglob("gc3_*.txt"):

    h = label.stem.removeprefix("gc3_")

    if h not in index:
        not_found += 1
        continue

    candidates = index[h]
    merged_rows = read_labels(label)

    matches = [
        (image, original_label)
        for image, original_label in candidates
        if read_labels(original_label) == merged_rows
    ]

    if matches:
        same += 1
        image, original_label = matches[0]
    else:
        changed += 1
        image, original_label = candidates[0]

    paper_count = sum(
        count
        for row, count in merged_rows.items()
        if row[0] == "0"
    )

    high_paper.append(
        (paper_count, image, original_label)
    )

print(f"Identical labels: {same}")
print(f"Changed labels: {changed}")
print(f"Source not found: {not_found}")


# ==========================================
# 4. 找出原始 Paper 異常標註
# ==========================================

high_paper.sort(
    key=lambda item: item[0],
    reverse=True
)

print("\nTop 10 GC3 Paper annotations:")

for count, image, label in high_paper[:10]:

    print("-" * 60)
    print(f"Paper boxes: {count}")
    print(f"Source image: {image}")
    print(f"Source label: {label}")

print("\nVerification completed.")
