"""Build a clean care-symbol detection dataset from one or more Roboflow YOLO exports.

- exports listed in priority order: a photo found in several keeps the first one's labels;
- class names mapped to `care_symbols.json` codes with a JSON file
  (`{"name" or "export:name": "code" | "extra_…" | null}`, null = drop the box);
- unannotated images dropped; split by photo (no leakage), stratified on rare codes;
- one copy per photo in valid/test, at most `--train-copies` in train.

Usage:
    python eval/prepare_label_dataset.py \
        --exports ressources/dataset2 ressources/dataset1 \
        --mapping data/label_symbol_map.json --out data/label_symbols
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from caremind.vision.symbol_dataset import (
    SPLITS,
    LabeledImage,
    load_export,
    merge_duplicates,
    prepare,
    write_dataset,
)

EXTRA_PREFIX = "extra_"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exports",
        type=Path,
        nargs="+",
        default=[Path("ressources/dataset2"), Path("ressources/dataset1")],
    )
    parser.add_argument("--mapping", type=Path, default=Path("data/label_symbol_map.json"))
    parser.add_argument("--symbols", type=Path, default=Path("data/care_symbols.json"))
    parser.add_argument("--out", type=Path, default=Path("data/label_symbols"))
    parser.add_argument("--train-copies", type=int, default=3)
    args = parser.parse_args()

    mapping: dict[str, str | None] = json.loads(args.mapping.read_text(encoding="utf-8"))
    known = {s["code"] for s in json.loads(args.symbols.read_text(encoding="utf-8"))["symbols"]}
    # `extra_*`: real symbols missing from the catalogue, learnt (not background) but never
    # used in answers (the reader reports them as unknown).
    unknown = sorted(
        {c for c in mapping.values() if c is not None and c not in known}
        - {c for c in mapping.values() if c and c.startswith(EXTRA_PREFIX)}
    )
    if unknown:
        raise SystemExit(f"Mapping targets codes missing from {args.symbols}: {unknown}")

    pool: list[LabeledImage] = []
    for root in args.exports:
        images = load_export(root)
        names = images[0].names if images else ()
        unmapped = [n for n in names if n not in mapping and f"{root.name}:{n}" not in mapping]
        if unmapped:
            print(f"Warning: {root.name}: {len(unmapped)} classes not in the mapping: {unmapped}")
        pool += images
    priority = [root.name for root in args.exports]
    pool, merged = merge_duplicates(pool, priority)
    print(f"Same photo in several exports: dropped {merged} images (kept {priority[0]} first)")
    dataset = prepare(pool, mapping, max_train_copies=args.train_copies)
    data_yaml = write_dataset(dataset, args.out)

    print(f"Wrote {data_yaml} ({len(dataset.classes)} classes)")
    for split in SPLITS:
        items = dataset.files[split]
        boxes = Counter(code for _, kept in items for code, _ in kept)
        photos = len({item.source for item, _ in items})
        print(f"  {split}: {len(items)} images from {photos} photos, {sum(boxes.values())} boxes")
    print(f"  dropped images: {dict(dataset.dropped_images)}")
    print(f"  dropped boxes: {dict(dataset.dropped_boxes.most_common(10))}")
    per_class = {
        code: [sum(1 for _, kept in dataset.files[s] for c, _ in kept if c == code) for s in SPLITS]
        for code in dataset.classes
    }
    report = {
        "classes": dataset.classes,
        "boxes_per_class_train_valid_test": per_class,
        "dropped_images": dict(dataset.dropped_images),
        "dropped_boxes": dict(dataset.dropped_boxes),
    }
    (args.out / "prepare_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
