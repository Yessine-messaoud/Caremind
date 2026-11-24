"""Care-label symbol detection dataset: merge, remap and re-split YOLO exports.

Roboflow exports several noisy copies of each source photo and spreads them over train,
valid and test, which inflates evaluation scores; two public exports also share most of
their photos under different class lists. This module:

- reads each export with its own class names;
- groups copies of the same photo, inside an export (Roboflow file names, near-duplicate
  images) and across exports (near-duplicates), and keeps the annotations of the
  preferred export for a photo found in several;
- maps class names to `care_symbols.json` codes (`"name"` or `"export:name"` keys);
- splits by photo (stratified on rare codes), one copy per photo outside train;
- writes a clean YOLO dataset.
"""

import re
import shutil
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

SPLITS = ("train", "valid", "test")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
_RF_RE = re.compile(r"^(?P<source>.+?)_(?:jpe?g|png|webp|bmp)\.rf\.[0-9a-f]+$", re.IGNORECASE)
_NAMES_RE = re.compile(r"^names:\s*\[(.*?)\]", re.MULTILINE | re.DOTALL)
_NAMES_LIST_RE = re.compile(r"^names:\s*\n((?:\s+-\s*.+\n?)+)", re.MULTILINE)
_NAMES_DICT_RE = re.compile(r"^names:\s*\n((?:\s+\d+:\s*.+\n?)+)", re.MULTILINE)


@dataclass(frozen=True)
class Box:
    cls: int
    cx: float
    cy: float
    w: float
    h: float

    def to_line(self, cls: int) -> str:
        return f"{cls} {self.cx:.6f} {self.cy:.6f} {self.w:.6f} {self.h:.6f}"


@dataclass
class LabeledImage:
    image: Path
    source: str
    boxes: list[Box] = field(default_factory=list)
    names: Sequence[str] = ()
    export: str = ""
    dhash: int | None = None


def source_id(stem: str) -> str:
    """`104_jpg.rf.59ef…` -> `104`: all Roboflow copies of a photo share it."""
    match = _RF_RE.match(stem)
    return match.group("source") if match else stem


def parse_yolo_line(line: str) -> Box | None:
    """`cls cx cy w h` (box) or `cls x1 y1 x2 y2 …` (polygon, converted to its box)."""
    tokens = line.split()
    if len(tokens) < 5:
        return None
    try:
        cls = int(tokens[0])
        values = [float(t) for t in tokens[1:]]
    except ValueError:
        return None
    if len(values) == 4:
        cx, cy, w, h = values
    elif len(values) % 2 == 0:
        xs, ys = values[0::2], values[1::2]
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        w, h = max(xs) - min(xs), max(ys) - min(ys)
    else:
        return None
    if w <= 0 or h <= 0:
        return None
    return Box(cls, cx, cy, w, h)


def read_class_names(yaml_text: str) -> list[str]:
    """Class names of a YOLO `data.yaml` (inline list, block list or index mapping)."""
    if match := _NAMES_RE.search(yaml_text):
        return [n.strip().strip("'\"") for n in match.group(1).split(",") if n.strip()]
    if match := _NAMES_LIST_RE.search(yaml_text):
        return [
            line.strip()[1:].strip().strip("'\"")
            for line in match.group(1).splitlines()
            if line.strip()
        ]
    if match := _NAMES_DICT_RE.search(yaml_text):
        pairs = [line.strip().split(":", 1) for line in match.group(1).splitlines() if line.strip()]
        return [name.strip().strip("'\"") for _, name in sorted(pairs, key=lambda p: int(p[0]))]
    raise ValueError("No class names found in data.yaml")


def remap_boxes(
    boxes: Iterable[Box],
    names: Sequence[str],
    mapping: Mapping[str, str | None],
    export: str = "",
) -> tuple[list[tuple[str, Box]], Counter[str]]:
    """Map each box to a target code; count dropped boxes by reason (for the report).

    A key `"<export>:<name>"` overrides `"<name>"` for that export only.
    """
    kept: list[tuple[str, Box]] = []
    dropped: Counter[str] = Counter()
    for box in boxes:
        if box.cls >= len(names):
            dropped["unnamed id"] += 1
            continue
        name = names[box.cls]
        key = f"{export}:{name}" if f"{export}:{name}" in mapping else name
        if key not in mapping:
            dropped[f"not in mapping: {name}"] += 1
            continue
        code = mapping[key]
        if code is None:
            dropped[f"ignored: {name}"] += 1
            continue
        kept.append((code, box))
    return kept, dropped


def group_split(
    groups: Mapping[str, Counter[str]],
    ratios: Sequence[float] = (0.7, 0.15, 0.15),
) -> dict[str, str]:
    """Assign each source photo to a split, keeping every class spread over the splits.

    Greedy, deterministic: photos holding the rarest classes are placed first, each into the
    split that is furthest below its target share for that class (then overall).
    """
    totals: Counter[str] = Counter()
    for counts in groups.values():
        totals.update(counts)
    have: dict[str, Counter[str]] = {s: Counter() for s in SPLITS}
    size: Counter[str] = Counter()
    n = len(groups)

    def rarity(item: tuple[str, Counter[str]]) -> tuple[int, str]:
        source, counts = item
        return (min((totals[c] for c in counts), default=10**9), source)

    assignment: dict[str, str] = {}
    for source, counts in sorted(groups.items(), key=rarity):
        rarest = min(counts, key=lambda c: (totals[c], c)) if counts else None

        def deficit(split: str, ratio: float, rarest: str | None = rarest) -> tuple[float, float]:
            per_class = ratio * totals[rarest] - have[split][rarest] if rarest is not None else 0.0
            return (per_class, ratio * n - size[split])

        split = max(zip(SPLITS, ratios, strict=True), key=lambda sr: deficit(*sr))[0]
        assignment[source] = split
        have[split].update(counts)
        size[split] += 1
    return assignment


def pick_copies(
    images: Sequence[LabeledImage], split: str, max_train_copies: int
) -> list[LabeledImage]:
    """Outside train keep one copy per photo; in train keep a few noisy copies at most."""
    ordered = sorted(images, key=lambda i: i.image.name)
    return ordered[: max_train_copies if split == "train" else 1]


def load_export(root: Path, export: str | None = None) -> list[LabeledImage]:
    """Read every split of a YOLO export (images and labels) as one pool."""
    export = export or root.name
    names = tuple(read_class_names((root / "data.yaml").read_text(encoding="utf-8")))
    pool: list[LabeledImage] = []
    for split in SPLITS:
        image_dir = root / split / "images"
        if not image_dir.is_dir():
            continue
        for image in sorted(image_dir.iterdir()):
            if image.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            label = root / split / "labels" / f"{image.stem}.txt"
            text = label.read_text(encoding="utf-8") if label.exists() else ""
            boxes = [b for line in text.splitlines() if (b := parse_yolo_line(line))]
            pool.append(
                LabeledImage(
                    image=image,
                    source=f"{export}/{source_id(image.stem)}",
                    boxes=boxes,
                    names=names,
                    export=export,
                )
            )
    return pool


def dhash(path: Path, size: int = 8) -> int:
    """Difference hash: stable under resizing, recompression and light noise."""
    from PIL import Image

    with Image.open(path) as img:
        small = img.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
        pixels = small.tobytes()
    bits = 0
    for row in range(size):
        for col in range(size):
            i = row * (size + 1) + col
            bits = (bits << 1) | (pixels[i] > pixels[i + 1])
    return bits


def merge_duplicates(
    pool: Sequence[LabeledImage], priority: Sequence[str], max_hamming: int = 4
) -> tuple[list[LabeledImage], int]:
    """Group copies of the same photo and keep one export's annotations for it.

    Images of different sources whose hashes differ by at most `max_hamming` bits are the
    same photo (another Roboflow file name, or the same photo in another export). For each
    photo only the images of the highest-priority export are kept; all of them get the
    photo's id as `source`, so a photo never spans two splits. Returns (kept, dropped count).
    """
    hashes = [item.dhash if item.dhash is not None else dhash(item.image) for item in pool]
    for item, value in zip(pool, hashes, strict=True):
        item.dhash = value
    parent = {item.source: item.source for item in pool}

    def find(s: str) -> str:
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    items = list(pool)
    for i, a in enumerate(items):
        for j in range(i + 1, len(items)):
            b = items[j]
            if a.source != b.source and (hashes[i] ^ hashes[j]).bit_count() <= max_hamming:
                ra, rb = find(a.source), find(b.source)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)

    rank = {export: i for i, export in enumerate(priority)}
    by_photo: dict[str, list[LabeledImage]] = defaultdict(list)
    for item in items:
        by_photo[find(item.source)].append(item)
    kept: list[LabeledImage] = []
    for photo, members in sorted(by_photo.items()):
        best = min(rank.get(m.export, len(rank)) for m in members)
        for m in members:
            if rank.get(m.export, len(rank)) == best:
                m.source = photo
                kept.append(m)
    return kept, len(items) - len(kept)


@dataclass
class PreparedDataset:
    classes: list[str]
    files: dict[str, list[tuple[LabeledImage, list[tuple[str, Box]]]]]
    dropped_boxes: Counter[str]
    dropped_images: Counter[str]


def prepare(
    pool: Sequence[LabeledImage],
    mapping: Mapping[str, str | None],
    *,
    ratios: Sequence[float] = (0.7, 0.15, 0.15),
    max_train_copies: int = 3,
) -> PreparedDataset:
    dropped_boxes: Counter[str] = Counter()
    dropped_images: Counter[str] = Counter()
    by_source: dict[str, list[LabeledImage]] = defaultdict(list)
    remapped: dict[Path, list[tuple[str, Box]]] = {}
    for item in pool:
        if not item.boxes:
            # Unannotated, not a negative example (the audit found symbols on them).
            dropped_images["no annotation"] += 1
            continue
        kept, dropped = remap_boxes(item.boxes, item.names, mapping, item.export)
        dropped_boxes.update(dropped)
        if not kept:
            dropped_images["no mapped box"] += 1
            continue
        remapped[item.image] = kept
        by_source[item.source].append(item)

    # A photo's class profile: its first copy (copies share the same labels).
    groups = {
        source: Counter(code for code, _ in remapped[min(items, key=lambda i: i.image.name).image])
        for source, items in by_source.items()
    }
    assignment = group_split(groups, ratios)
    classes = sorted({code for kept in remapped.values() for code, _ in kept})
    files: dict[str, list[tuple[LabeledImage, list[tuple[str, Box]]]]] = {s: [] for s in SPLITS}
    for source, items in sorted(by_source.items()):
        split = assignment[source]
        chosen = pick_copies(items, split, max_train_copies)
        dropped_images["extra copy"] += len(items) - len(chosen)
        files[split] += [(item, remapped[item.image]) for item in chosen]
    return PreparedDataset(classes, files, dropped_boxes, dropped_images)


def write_dataset(dataset: PreparedDataset, out: Path) -> Path:
    """Write images (hard links when possible), labels and `data.yaml`; return its path."""
    if out.exists():
        shutil.rmtree(out)
    index = {code: i for i, code in enumerate(dataset.classes)}
    for split, items in dataset.files.items():
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        (out / split / "labels").mkdir(parents=True, exist_ok=True)
        for item, boxes in items:
            stem = f"{item.export}__{item.image.stem}" if item.export else item.image.stem
            target = out / split / "images" / f"{stem}{item.image.suffix}"
            try:
                target.hardlink_to(item.image)
            except OSError:
                shutil.copy2(item.image, target)
            lines = [box.to_line(index[code]) for code, box in boxes]
            (out / split / "labels" / f"{stem}.txt").write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )
    names = ", ".join(f"'{c}'" for c in dataset.classes)
    yaml = (
        f"path: {out.resolve().as_posix()}\n"
        "train: train/images\nval: valid/images\ntest: test/images\n\n"
        f"nc: {len(dataset.classes)}\nnames: [{names}]\n"
    )
    data_yaml = out / "data.yaml"
    data_yaml.write_text(yaml, encoding="utf-8")
    return data_yaml
