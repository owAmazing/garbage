from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent

NAMES = {
    0: "Paper",
    1: "Plastic",
    2: "metal"
}

for split in ["train", "valid", "test"]:

    label_dir = ROOT / split / "labels"

    for group in ["original", "gc3"]:

        counts = Counter()
        image_counts = Counter()
        total = 0
        empty = 0

        for label in label_dir.rglob("*.txt"):

            is_gc3 = label.name.startswith("gc3_")

            if group == "gc3" and not is_gc3:
                continue

            if group == "original" and is_gc3:
                continue

            total += 1

            lines = label.read_text(
                encoding="utf-8-sig"
            ).splitlines()

            classes = set()

            for line in lines:

                if not line.strip():
                    continue

                cls = int(line.split()[0])

                counts[cls] += 1
                classes.add(cls)

            if not classes:
                empty += 1

            for cls in classes:
                image_counts[cls] += 1

        print("=" * 50)
        print(f"Split: {split}")
        print(f"Group: {group}")
        print(f"Total images: {total}")
        print(f"Empty labels: {empty}")
        print(f"Total instances: {sum(counts.values())}")

        for cls, name in NAMES.items():
            print(
                f"{name:10} "
                f"Images: {image_counts[cls]:5} "
                f"Instances: {counts[cls]:5}"
            )