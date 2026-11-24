"""Audit the care-label symbol detection dataset (YOLO format, Roboflow export).

Answers one question: is this dataset good enough to train a symbol detector, and if not,
what is missing? It reports split sizes, annotation formats, class balance per split,
box geometry, duplicates and train/valid/test leakage (same source photo in several splits),
and how the dataset classes cover the project's `care_symbols.json` codes.

Usage:
    python eval/audit_label_dataset.py --data ressources --out eval/results/label_dataset
"""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any

from PIL import Image

SPLITS = ("train", "valid", "test")
# Roboflow names exported files "<source>_<ext>.rf.<hash>.<ext>": the prefix is the source photo.
_RF_RE = re.compile(r"^(?P<source>.+?)_(?:jpe?g|png|webp|bmp)\.rf\.[0-9a-f]+$", re.IGNORECASE)
# Thresholds used for the verdict (documented in the report).
MIN_TRAIN_INSTANCES = 100
MIN_EVAL_INSTANCES = 20
NEAR_DUP_HAMMING = 4


@dataclass
class Box:
    cls: int
    cx: float
    cy: float
    w: float
    h: float
    polygon: bool


@dataclass
class Sample:
    split: str
    image: Path
    source: str
    width: int
    height: int
    boxes: list[Box] = field(default_factory=list)
    md5: str = ""
    dhash: int = 0
    bad_lines: int = 0


def source_id(stem: str) -> str:
    match = _RF_RE.match(stem)
    return match.group("source") if match else stem


def parse_line(tokens: list[str]) -> Box | None:
    """A YOLO line: `cls cx cy w h` (box) or `cls x1 y1 x2 y2 ...` (polygon -> its bbox)."""
    if len(tokens) < 5:
        return None
    try:
        cls = int(tokens[0])
        values = [float(t) for t in tokens[1:]]
    except ValueError:
        return None
    if len(values) == 4:
        cx, cy, w, h = values
        return Box(cls, cx, cy, w, h, polygon=False)
    if len(values) % 2:
        return None
    xs, ys = values[0::2], values[1::2]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    return Box(cls, (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, polygon=True)


def dhash(image: Image.Image, size: int = 8) -> int:
    """Difference hash: robust to resizing and recompression, used for near-duplicates."""
    small = image.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    pixels = list(small.tobytes())
    bits = 0
    for row in range(size):
        for col in range(size):
            left = pixels[row * (size + 1) + col]
            right = pixels[row * (size + 1) + col + 1]
            bits = (bits << 1) | (left > right)
    return bits


def load_split(root: Path, split: str) -> list[Sample]:
    samples: list[Sample] = []
    image_dir = root / split / "images"
    if not image_dir.is_dir():
        return samples
    for image_path in sorted(image_dir.iterdir()):
        raw = image_path.read_bytes()
        with Image.open(image_path) as img:
            width, height = img.size
            hashed = dhash(img)
        sample = Sample(
            split=split,
            image=image_path,
            source=source_id(image_path.stem),
            width=width,
            height=height,
            md5=hashlib.md5(raw).hexdigest(),
            dhash=hashed,
        )
        label_path = root / split / "labels" / f"{image_path.stem}.txt"
        if label_path.exists():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                box = parse_line(line.split())
                if box is None:
                    sample.bad_lines += 1
                else:
                    sample.boxes.append(box)
        samples.append(sample)
    return samples


def near_duplicate_groups(samples: list[Sample]) -> list[list[Sample]]:
    """Union-find over samples whose dHash differ by at most NEAR_DUP_HAMMING bits."""
    parent = list(range(len(samples)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(samples)):
        for j in range(i + 1, len(samples)):
            if (samples[i].dhash ^ samples[j].dhash).bit_count() <= NEAR_DUP_HAMMING:
                parent[find(i)] = find(j)
    groups: dict[int, list[Sample]] = defaultdict(list)
    for i, sample in enumerate(samples):
        groups[find(i)].append(sample)
    return [g for g in groups.values() if len(g) > 1]


def load_dataset(root: Path) -> list[Sample]:
    return [s for split in SPLITS for s in load_split(root, split)]


def cross_dataset_overlap(a: list[Sample], b: list[Sample]) -> dict[str, int]:
    """Photos present in both datasets (same file, same source name, or near-duplicate)."""
    md5_a = {s.md5 for s in a}
    src_a = {s.source.lower() for s in a}
    near_b = {
        s.source for s in b if any((s.dhash ^ t.dhash).bit_count() <= NEAR_DUP_HAMMING for t in a)
    }
    return {
        "exact_files_shared": sum(1 for s in b if s.md5 in md5_a),
        "source_names_shared": len({s.source.lower() for s in b} & src_a),
        "near_duplicate_sources_of_b_in_a": len(near_b),
        "sources_in_b": len({s.source for s in b}),
    }


def audit(root: Path, samples: list[Sample]) -> dict[str, Any]:
    names: list[str] = _read_names(root / "data.yaml")
    by_split = {split: [s for s in samples if s.split == split] for split in SPLITS}

    report: dict[str, Any] = {"classes": names, "splits": {}}
    for split, items in by_split.items():
        boxes = [b for s in items for b in s.boxes]
        report["splits"][split] = {
            "images": len(items),
            "source_photos": len({s.source for s in items}),
            "empty_images": sum(1 for s in items if not s.boxes),
            "boxes": len(boxes),
            "polygon_boxes": sum(1 for b in boxes if b.polygon),
            "bad_lines": sum(s.bad_lines for s in items),
            "image_sizes": dict(Counter(f"{s.width}x{s.height}" for s in items).most_common(5)),
            "boxes_per_image_median": median([len(s.boxes) for s in items]) if items else 0,
        }

    # Class balance: instances and images per class and split.
    instances = {
        split: Counter(b.cls for s in items for b in s.boxes) for split, items in by_split.items()
    }
    images_with = {
        split: Counter(c for s in items for c in {b.cls for b in s.boxes})
        for split, items in by_split.items()
    }
    sources_with: dict[int, set[str]] = defaultdict(set)
    for s in by_split["train"]:
        for b in s.boxes:
            sources_with[b.cls].add(s.source)
    report["per_class"] = [
        {
            "id": i,
            "name": name,
            **{f"{split}_instances": instances[split][i] for split in SPLITS},
            **{f"{split}_images": images_with[split][i] for split in SPLITS},
            "train_source_photos": len(sources_with[i]),
        }
        for i, name in enumerate(names)
    ]
    unknown = {c for split in SPLITS for c in instances[split] if c >= len(names)}
    report["unknown_class_ids"] = sorted(unknown)

    # Box geometry (relative to the image, all splits).
    all_boxes = [b for s in samples for b in s.boxes]
    areas = sorted(b.w * b.h for b in all_boxes)
    report["boxes"] = {
        "count": len(all_boxes),
        "area_median": areas[len(areas) // 2] if areas else 0,
        "area_p10": areas[len(areas) // 10] if areas else 0,
        "small_share_lt_1pct": sum(1 for a in areas if a < 0.01) / max(len(areas), 1),
        "tiny_share_lt_0_1pct": sum(1 for a in areas if a < 0.001) / max(len(areas), 1),
        "out_of_bounds": sum(
            1
            for b in all_boxes
            if b.cx - b.w / 2 < -0.01
            or b.cx + b.w / 2 > 1.01
            or b.cy - b.h / 2 < -0.01
            or b.cy + b.h / 2 > 1.01
        ),
    }

    # Duplicates and leakage.
    md5_groups: dict[str, list[Sample]] = defaultdict(list)
    for s in samples:
        md5_groups[s.md5].append(s)
    exact = [g for g in md5_groups.values() if len(g) > 1]
    source_splits: dict[str, set[str]] = defaultdict(set)
    for s in samples:
        source_splits[s.source].add(s.split)
    near = near_duplicate_groups(samples)
    copies = Counter(s.source for s in by_split["train"])
    report["duplicates"] = {
        "exact_duplicate_groups": len(exact),
        "exact_cross_split_groups": sum(1 for g in exact if len({s.split for s in g}) > 1),
        "sources_in_several_splits": {
            "/".join(sorted(sp)): n
            for sp, n in Counter(frozenset(v) for v in source_splits.values() if len(v) > 1).items()
        },
        "valid_images_whose_source_is_in_train": sum(
            1 for s in by_split["valid"] if "train" in source_splits[s.source]
        ),
        "test_images_whose_source_is_in_train": sum(
            1 for s in by_split["test"] if "train" in source_splits[s.source]
        ),
        "near_duplicate_groups": len(near),
        "near_duplicate_cross_split_groups": sum(1 for g in near if len({s.split for s in g}) > 1),
        "train_copies_per_source": dict(sorted(Counter(copies.values()).items())),
    }
    return report


def _read_names(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    match = re.search(r"^names:\s*\[(.*?)\]", text, re.MULTILINE | re.DOTALL)
    if not match:
        raise ValueError(f"No class names in {path}")
    return [n.strip().strip("'\"") for n in match.group(1).split(",")]


def to_markdown(report: dict[str, Any]) -> str:
    lines = ["# Care-label symbol dataset audit", ""]
    if report["unknown_class_ids"]:
        ids = report["unknown_class_ids"]
        lines += [
            f"> **{len(ids)} class ids ({ids[0]}–{ids[-1]}) are used in labels but have no name in "
            f"data.yaml** ({len(report['classes'])} names).",
            "",
        ]
    lines += [
        "## Splits",
        "",
        "| Split | Images | Source photos | Empty | Boxes | Polygons | Bad lines |",
    ]
    lines += ["|---|---|---|---|---|---|---|"]
    for split, s in report["splits"].items():
        lines.append(
            f"| {split} | {s['images']} | {s['source_photos']} | {s['empty_images']} | "
            f"{s['boxes']} | {s['polygon_boxes']} | {s['bad_lines']} |"
        )
    dup = report["duplicates"]
    lines += ["", "## Duplicates and leakage", ""]
    lines += [f"- {k.replace('_', ' ')}: {v}" for k, v in dup.items()]
    b = report["boxes"]
    lines += ["", "## Boxes", ""]
    lines += [
        f"- {k.replace('_', ' ')}: {round(v, 4) if isinstance(v, float) else v}"
        for k, v in b.items()
    ]
    lines += ["", "## Classes", ""]
    lines += ["| id | class | train inst. | train sources | valid inst. | test inst. | flag |"]
    lines += ["|---|---|---|---|---|---|---|"]
    for c in sorted(report["per_class"], key=lambda c: c["train_instances"]):
        flags = []
        if c["train_instances"] < MIN_TRAIN_INSTANCES:
            flags.append("few train")
        if c["valid_instances"] + c["test_instances"] < MIN_EVAL_INSTANCES:
            flags.append("few eval")
        lines.append(
            f"| {c['id']} | {c['name']} | {c['train_instances']} | {c['train_source_photos']} | "
            f"{c['valid_instances']} | {c['test_instances']} | {', '.join(flags)} |"
        )
    return "\n".join(lines) + "\n"


def class_galleries(root: Path, out: Path, per_class: int = 10, rows_per_sheet: int = 17) -> None:
    """Crop sheets, one row per class id, one crop per distinct source photo.

    The only way to check that a class id means one symbol: look at its crops side by side.
    """
    from PIL import ImageDraw

    crops: dict[int, dict[str, tuple[Path, Box]]] = defaultdict(dict)
    for split in SPLITS:
        for label_path in sorted((root / split / "labels").glob("*.txt")):
            images = list((root / split / "images").glob(f"{label_path.stem}.*"))
            if not images:
                continue
            for line in label_path.read_text(encoding="utf-8").splitlines():
                box = parse_line(line.split())
                if box is not None:
                    crops[box.cls].setdefault(source_id(label_path.stem), (images[0], box))
    names = _read_names(root / "data.yaml")
    ids = sorted(crops)
    cell, text_w = 72, 230
    for start in range(0, len(ids), rows_per_sheet):
        chunk = ids[start : start + rows_per_sheet]
        sheet = Image.new("RGB", (text_w + per_class * cell, len(chunk) * cell), "white")
        draw = ImageDraw.Draw(sheet)
        for row, cls in enumerate(chunk):
            name = names[cls] if cls < len(names) else "(no name in data.yaml)"
            draw.text((4, row * cell + cell // 2 - 6), f"{cls} {name}"[:36], fill="black")
            for col, (path, b) in enumerate(list(crops[cls].values())[:per_class]):
                with Image.open(path) as img:
                    w, h = img.size
                    pad_w, pad_h = b.w * 0.15, b.h * 0.15
                    region = (
                        max(0.0, (b.cx - b.w / 2 - pad_w) * w),
                        max(0.0, (b.cy - b.h / 2 - pad_h) * h),
                        min(float(w), (b.cx + b.w / 2 + pad_w) * w),
                        min(float(h), (b.cy + b.h / 2 + pad_h) * h),
                    )
                    tile = img.crop(region).convert("RGB").resize((cell - 4, cell - 4))
                sheet.paste(tile, (text_w + col * cell, row * cell + 2))
        sheet.save(out / f"classes_{chunk[0]:02d}-{chunk[-1]:02d}.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        nargs="+",
        default=[Path("ressources/dataset1"), Path("ressources/dataset2")],
        help="one or more YOLO exports (audited separately, then compared)",
    )
    parser.add_argument("--out", type=Path, default=Path("eval/results/label_dataset"))
    parser.add_argument("--galleries", action="store_true", help="also write class crop sheets")
    args = parser.parse_args()
    loaded: dict[str, list[Sample]] = {}
    for root in args.data:
        out = args.out / root.name
        out.mkdir(parents=True, exist_ok=True)
        loaded[root.name] = load_dataset(root)
        report = audit(root, loaded[root.name])
        if args.galleries:
            class_galleries(root, out)
        (out / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out / "audit.md").write_text(to_markdown(report), encoding="utf-8")
        print(f"\n===== {root}\n{to_markdown(report)}")
    names = list(loaded)
    overlaps = {
        f"{b} in {a}": cross_dataset_overlap(loaded[a], loaded[b])
        for i, a in enumerate(names)
        for b in names[i + 1 :]
    }
    if overlaps:
        (args.out / "overlap.json").write_text(json.dumps(overlaps, indent=2), encoding="utf-8")
        print(json.dumps(overlaps, indent=2))


if __name__ == "__main__":
    main()
