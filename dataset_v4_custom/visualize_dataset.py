
from pathlib import Path
from PIL import Image, ImageDraw
from collections import Counter
import random

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "visualization"
OUTPUT.mkdir(exist_ok=True)

NAMES = {
    0: "Paper",
    1: "Plastic",
    2: "metal"
}

COLORS = {
    0: "#00FF00",
    1: "#00BFFF",
    2: "#FF9900"
}

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

random.seed(42)


# 讀取圖片與標註
def load_split(split):
    image_dir = ROOT / split / "images"
    label_dir = ROOT / split / "labels"

    records = []
    duplicates = 0

    for img in sorted(image_dir.rglob("*")):
        if img.suffix.lower() not in EXTS:
            continue

        label = (
            label_dir / img.relative_to(image_dir)
        ).with_suffix(".txt")

        boxes = []

        if label.exists():
            for line in label.read_text(
                encoding="utf-8-sig"
            ).splitlines():

                if not line.strip():
                    continue

                parts = line.split()

                cls = int(parts[0])
                x, y, w, h = map(float, parts[1:])

                boxes.append((cls, x, y, w, h))

        # 檢查完全相同的 Bounding Box
        duplicates += len(boxes) - len(set(boxes))

        records.append((img, boxes))

    print(f"\n{split.upper()}")
    print(f"Images: {len(records)}")
    print(f"Duplicate boxes: {duplicates}")

    return records


# 在原圖上繪製 Bounding Box
def draw_boxes(record):
    path, boxes = record

    img = Image.open(path).convert("RGB")
    W, H = img.size

    draw = ImageDraw.Draw(img)

    for cls, x, y, w, h in boxes:

        x1 = int((x - w / 2) * W)
        y1 = int((y - h / 2) * H)

        x2 = int((x + w / 2) * W)
        y2 = int((y + h / 2) * H)

        color = COLORS.get(cls, "red")

        draw.rectangle(
            (x1, y1, x2, y2),
            outline=color,
            width=max(2, W // 250)
        )

        draw.text(
            (x1, max(0, y1 - 15)),
            NAMES.get(cls, str(cls)),
            fill=color
        )

    return img


# 將多張圖片製作成拼圖
def make_grid(records, filename, limit=24,
              random_sample=True):

    if not records:
        return

    count = min(limit, len(records))

    if random_sample:
        selected = random.sample(records, count)
    else:
        selected = records[:count]

    cols = 4
    rows = (count + cols - 1) // cols

    cell_w = 320
    cell_h = 280

    canvas = Image.new(
        "RGB",
        (cols * cell_w, rows * cell_h),
        "#222222"
    )

    draw = ImageDraw.Draw(canvas)

    for i, record in enumerate(selected):

        path, boxes = record

        img = draw_boxes(record)
        img.thumbnail((310, 240))

        left = (i % cols) * cell_w
        top = (i // cols) * cell_h

        px = left + (cell_w - img.width) // 2
        py = top + (240 - img.height) // 2

        canvas.paste(img, (px, py))

        counts = Counter(b[0] for b in boxes)

        summary = " ".join(
            f"{NAMES[k]}:{v}"
            for k, v in sorted(counts.items())
        )

        if not summary:
            summary = "EMPTY LABEL"

        draw.text(
            (left + 5, top + 242),
            summary,
            fill="white"
        )

        draw.text(
            (left + 5, top + 257),
            path.stem[:40],
            fill="#bbbbbb"
        )

    output_path = OUTPUT / filename
    canvas.save(output_path)

    print(f"Saved: {output_path.name}")


# ==========================================
# 開始檢查
# ==========================================

for split in ["train", "valid", "test"]:

    records = load_split(split)

    # 1. 檢查空白標註
    empty_records = [
        r for r in records
        if not r[1]
    ]

    make_grid(
        empty_records,
        f"{split}_empty.jpg"
    )

    # 2. 各類別隨機抽樣
    for cls, name in NAMES.items():

        class_records = [
            r for r in records
            if any(b[0] == cls for b in r[1])
        ]

        make_grid(
            class_records,
            f"{split}_{name}.jpg"
        )

    # 3. 特別檢查紙類標註數量
    if split == "train":

        paper_records = [
            r for r in records
            if any(b[0] == 0 for b in r[1])
        ]

        paper_records.sort(
            key=lambda r: sum(
                b[0] == 0 for b in r[1]
            ),
            reverse=True
        )

        make_grid(
            paper_records,
            "train_paper_high_count.jpg",
            random_sample=False
        )

        print("\nTop 10 Paper images:")

        for path, boxes in paper_records[:10]:

            count = sum(b[0] == 0 for b in boxes)

            print(f"{path.name}: {count} boxes")


print("\nVisualization completed.")
print(f"Output: {OUTPUT}")
