from collections import Counter
from pathlib import Path

import pytest

from caremind.vision.symbol_dataset import (
    Box,
    LabeledImage,
    group_split,
    load_export,
    merge_duplicates,
    parse_yolo_line,
    prepare,
    read_class_names,
    remap_boxes,
    source_id,
    write_dataset,
)


def test_source_id_strips_roboflow_suffix() -> None:
    assert source_id("104_jpg.rf.59ef08321f47ebd05f4ca5ad62094716") == "104"
    assert source_id("clb-1_png.rf.0a1b2c") == "clb-1"
    assert source_id("istockphoto-1-612x612_jpeg_jpg.rf.abc123") == "istockphoto-1-612x612_jpeg"
    assert source_id("my_photo") == "my_photo"


def test_parse_yolo_line_box_and_polygon() -> None:
    assert parse_yolo_line("3 0.5 0.5 0.2 0.1") == Box(3, 0.5, 0.5, 0.2, 0.1)
    poly = parse_yolo_line("1 0.1 0.2 0.3 0.2 0.3 0.6 0.1 0.6")
    assert poly is not None
    assert (poly.cls, round(poly.cx, 3), round(poly.cy, 3)) == (1, 0.2, 0.4)
    assert (round(poly.w, 3), round(poly.h, 3)) == (0.2, 0.4)
    assert parse_yolo_line("1 0.1 0.2") is None
    assert parse_yolo_line("x 0.1 0.2 0.3 0.4") is None
    assert parse_yolo_line("1 0.5 0.5 0 0.1") is None


@pytest.mark.parametrize(
    "yaml",
    [
        "nc: 2\nnames: ['a', 'b']\n",
        "nc: 2\nnames:\n  - a\n  - b\n",
        "nc: 2\nnames:\n  1: b\n  0: a\n",
    ],
)
def test_read_class_names_formats(yaml: str) -> None:
    assert read_class_names(yaml) == ["a", "b"]


def test_remap_boxes_counts_every_drop_reason() -> None:
    boxes = [Box(0, 0.5, 0.5, 0.1, 0.1), Box(1, 0.5, 0.5, 0.1, 0.1), Box(2, 0.5, 0.5, 0.1, 0.1)]
    boxes.append(Box(9, 0.5, 0.5, 0.1, 0.1))
    kept, dropped = remap_boxes(boxes, ["30C", "logo", "other"], {"30C": "wash_30", "logo": None})
    assert [code for code, _ in kept] == ["wash_30"]
    assert dropped == Counter({"unnamed id": 1, "ignored: logo": 1, "not in mapping: other": 1})


def test_group_split_spreads_rare_class_and_is_deterministic() -> None:
    groups = {f"p{i}": Counter({"common": 1}) for i in range(14)}
    groups |= {f"r{i}": Counter({"rare": 1, "common": 1}) for i in range(6)}
    first = group_split(groups)
    assert first == group_split(groups)
    rare_splits = Counter(first[f"r{i}"] for i in range(6))
    assert set(rare_splits) == {"train", "valid", "test"}
    assert Counter(first.values())["train"] >= 12


def _pool() -> list[LabeledImage]:
    pool = []
    for i in range(10):
        for copy in range(3):
            image = Path(f"p{i}_jpg.rf.{copy:032x}.jpg")
            pool.append(LabeledImage(image, f"p{i}", [Box(0, 0.5, 0.5, 0.1, 0.1)], ("30C",)))
    pool.append(LabeledImage(Path("empty_jpg.rf.0.jpg"), "empty", [], ("30C",)))
    return pool


def test_prepare_keeps_photos_in_one_split_and_one_copy_outside_train() -> None:
    dataset = prepare(_pool(), {"30C": "wash_30"}, max_train_copies=2)
    assert dataset.classes == ["wash_30"]
    assert dataset.dropped_images["no annotation"] == 1
    seen: dict[str, str] = {}
    for split, items in dataset.files.items():
        per_source = Counter(item.source for item, _ in items)
        for source, count in per_source.items():
            assert seen.setdefault(source, split) == split
            assert count == (2 if split == "train" else 1)


def test_write_and_reload_dataset(tmp_path: Path) -> None:
    src = tmp_path / "export"
    for split in ("train", "valid", "test"):
        (src / split / "images").mkdir(parents=True)
        (src / split / "labels").mkdir(parents=True)
    (src / "data.yaml").write_text("names: ['30C', 'logo']\n", encoding="utf-8")
    for i in range(6):
        stem = f"p{i}_jpg.rf.{i:032x}"
        (src / "train" / "images" / f"{stem}.jpg").write_bytes(b"\xff\xd8\xff")
        (src / "train" / "labels" / f"{stem}.txt").write_text(
            "0 0.5 0.5 0.1 0.1\n1 0.2 0.2 0.1 0.1\n", encoding="utf-8"
        )
    pool = load_export(src)
    assert {item.source for item in pool} == {f"export/p{i}" for i in range(6)}
    dataset = prepare(pool, {"30C": "wash_30", "logo": None})
    data_yaml = write_dataset(dataset, tmp_path / "out")
    assert "names: ['wash_30']" in data_yaml.read_text(encoding="utf-8")
    labels = list((tmp_path / "out").rglob("labels/*.txt"))
    assert len(labels) == 6
    assert all(p.read_text(encoding="utf-8").startswith("0 ") for p in labels)
    assert dataset.dropped_boxes["ignored: logo"] == 6


def test_remap_boxes_export_specific_key_wins() -> None:
    box = Box(0, 0.5, 0.5, 0.1, 0.1)
    mapping = {"40C": "wash_40", "d2:40C": "wash_40_gentle"}
    assert remap_boxes([box], ["40C"], mapping, "d2")[0][0][0] == "wash_40_gentle"
    assert remap_boxes([box], ["40C"], mapping, "d1")[0][0][0] == "wash_40"


def _photo(path: Path, seed: int) -> Path:
    """A random-looking grayscale photo; noise makes the near-duplicate test meaningful."""
    import random

    from PIL import Image

    rng = random.Random(seed)
    img = Image.new("L", (64, 64))
    img.putdata([rng.randrange(256) for _ in range(64 * 64)])
    img = img.resize((256, 256))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, quality=90)
    return path


def test_merge_duplicates_keeps_preferred_export_for_a_shared_photo(tmp_path: Path) -> None:
    box = [Box(0, 0.5, 0.5, 0.1, 0.1)]
    shared_d1 = _photo(tmp_path / "d1" / "a.jpg", seed=1)
    shared_d2 = _photo(tmp_path / "d2" / "b.jpg", seed=1)  # same photo, other export and name
    only_d1 = _photo(tmp_path / "d1" / "c.jpg", seed=2)
    pool = [
        LabeledImage(shared_d1, "d1/a", box, ("30C",), "d1"),
        LabeledImage(shared_d2, "d2/b", box, ("ER_2",), "d2"),
        LabeledImage(only_d1, "d1/c", box, ("30C",), "d1"),
    ]
    kept, dropped = merge_duplicates(pool, ["d2", "d1"])
    assert dropped == 1
    assert sorted((k.export, k.image.name) for k in kept) == [("d1", "c.jpg"), ("d2", "b.jpg")]
    assert next(k for k in kept if k.export == "d2").source == "d1/a"  # photo id of the group
