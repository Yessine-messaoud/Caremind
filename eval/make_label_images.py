"""Generate synthetic care label images with known composition and symbols.

Real label photos are the target, but a synthetic set gives an exact ground truth and a
reproducible first measure of the vision model. Symbols are drawn as simplified
ISO 3758 pictograms (tub, triangle, square, iron, circle).

    uv run python eval/make_label_images.py        # writes eval/labels/
"""

import json
import random
from collections.abc import Callable
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT_DIR = Path("eval/labels")
SIZE = 120  # symbol box, pixels
INK = (20, 20, 20)
Box = tuple[int, int]  # top-left corner of a symbol box
Draw = ImageDraw.ImageDraw

FONT_CANDIDATES = ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf")


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def cross(d: Draw, x: int, y: int) -> None:
    d.line([(x + 10, y + 10), (x + SIZE - 10, y + SIZE - 10)], fill=INK, width=6)
    d.line([(x + SIZE - 10, y + 10), (x + 10, y + SIZE - 10)], fill=INK, width=6)


def bars(d: Draw, x: int, y: int, n: int) -> None:
    for i in range(n):
        yy = y + SIZE - 12 + i * 9
        d.line([(x + 22, yy), (x + SIZE - 22, yy)], fill=INK, width=4)


def dots(d: Draw, cx: int, cy: int, n: int, r: int = 6) -> None:
    for i in range(n):
        ox = cx + (i - (n - 1) / 2) * 18
        d.ellipse([ox - r, cy - r, ox + r, cy + r], fill=INK)


def tub(d: Draw, x: int, y: int, temp: int | None, gentle: int = 0, no: bool = False) -> None:
    top, bottom = y + 30, y + 92
    d.polygon(
        [(x + 12, top), (x + SIZE - 12, top), (x + SIZE - 26, bottom), (x + 26, bottom)],
        outline=INK,
        width=5,
    )
    wave = [(x + 12 + i * 4, top - 8 + (4 if (i // 3) % 2 else 0)) for i in range(25)]
    d.line(wave, fill=INK, width=4)
    if temp is not None:
        d.text((x + SIZE / 2, y + 62), str(temp), fill=INK, font=font(30), anchor="mm")
    bars(d, x, y + 4, gentle)
    if no:
        cross(d, x, y)


def triangle(d: Draw, x: int, y: int, kind: str) -> None:
    d.polygon(
        [(x + SIZE / 2, y + 12), (x + SIZE - 10, y + SIZE - 16), (x + 10, y + SIZE - 16)],
        outline=INK,
        width=5,
    )
    if kind == "non_chlorine":
        for off in (0, 18):
            d.line([(x + 42 + off, y + 88), (x + 62 + off, y + 48)], fill=INK, width=4)
    if kind == "no":
        cross(d, x, y)


def square(d: Draw, x: int, y: int) -> None:
    d.rectangle([x + 14, y + 14, x + SIZE - 14, y + SIZE - 14], outline=INK, width=5)


def tumble(d: Draw, x: int, y: int, heat: int, no: bool = False) -> None:
    square(d, x, y)
    d.ellipse([x + 26, y + 26, x + SIZE - 26, y + SIZE - 26], outline=INK, width=5)
    dots(d, x + SIZE // 2, y + SIZE // 2, heat)
    if no:
        cross(d, x, y)


def natural(d: Draw, x: int, y: int, kind: str) -> None:
    square(d, x, y)
    if kind == "flat":
        d.line([(x + 30, y + SIZE // 2), (x + SIZE - 30, y + SIZE // 2)], fill=INK, width=5)
    elif kind == "line":
        d.arc([x + 14, y - 10, x + SIZE - 14, y + 50], start=20, end=160, fill=INK, width=5)
    elif kind == "drip":
        for ox in (40, 60, 80):
            d.line([(x + ox, y + 30), (x + ox, y + SIZE - 30)], fill=INK, width=4)


def iron(d: Draw, x: int, y: int, level: int, no: bool = False) -> None:
    d.polygon(
        [(x + 14, y + 92), (x + 106, y + 92), (x + 100, y + 52), (x + 40, y + 52)],
        outline=INK,
        width=5,
    )
    d.line(
        [(x + 46, y + 52), (x + 50, y + 34), (x + 96, y + 34), (x + 100, y + 52)], fill=INK, width=5
    )
    dots(d, x + 64, y + 74, level, r=5)
    if no:
        cross(d, x, y)


def circle(d: Draw, x: int, y: int, letter: str | None, gentle: int = 0) -> None:
    d.ellipse([x + 18, y + 12, x + SIZE - 18, y + SIZE - 24], outline=INK, width=5)
    if letter:
        d.text((x + SIZE / 2, y + 54), letter, fill=INK, font=font(40), anchor="mm")
    bars(d, x, y + 4, gentle)
    if letter is None:
        cross(d, x, y)


DRAWERS: dict[str, Callable[[Draw, int, int], None]] = {
    "wash_30": lambda d, x, y: tub(d, x, y, 30),
    "wash_30_gentle": lambda d, x, y: tub(d, x, y, 30, gentle=1),
    "wash_30_very_gentle": lambda d, x, y: tub(d, x, y, 30, gentle=2),
    "wash_40": lambda d, x, y: tub(d, x, y, 40),
    "wash_40_gentle": lambda d, x, y: tub(d, x, y, 40, gentle=1),
    "wash_60": lambda d, x, y: tub(d, x, y, 60),
    "wash_no": lambda d, x, y: tub(d, x, y, None, no=True),
    "bleach_any": lambda d, x, y: triangle(d, x, y, "any"),
    "bleach_non_chlorine": lambda d, x, y: triangle(d, x, y, "non_chlorine"),
    "bleach_no": lambda d, x, y: triangle(d, x, y, "no"),
    "tumble_dry_low": lambda d, x, y: tumble(d, x, y, 1),
    "tumble_dry_normal": lambda d, x, y: tumble(d, x, y, 2),
    "tumble_dry_no": lambda d, x, y: tumble(d, x, y, 0, no=True),
    "dry_flat": lambda d, x, y: natural(d, x, y, "flat"),
    "dry_line": lambda d, x, y: natural(d, x, y, "line"),
    "dry_drip": lambda d, x, y: natural(d, x, y, "drip"),
    "iron_low": lambda d, x, y: iron(d, x, y, 1),
    "iron_medium": lambda d, x, y: iron(d, x, y, 2),
    "iron_high": lambda d, x, y: iron(d, x, y, 3),
    "iron_no": lambda d, x, y: iron(d, x, y, 0, no=True),
    "dryclean_p": lambda d, x, y: circle(d, x, y, "P"),
    "dryclean_p_gentle": lambda d, x, y: circle(d, x, y, "P", gentle=1),
    "dryclean_f": lambda d, x, y: circle(d, x, y, "F"),
    "wetclean_w": lambda d, x, y: circle(d, x, y, "W"),
    "dryclean_no": lambda d, x, y: circle(d, x, y, None),
}

# Printed bilingual names, as on real labels.
PRINTED = {
    "wool": "LAINE / WOOL",
    "merino": "LAINE MÉRINOS / MERINO WOOL",
    "cashmere": "CACHEMIRE / CASHMERE",
    "silk": "SOIE / SILK",
    "cotton": "COTON / COTTON",
    "linen": "LIN / LINEN",
    "polyester": "POLYESTER",
    "viscose": "VISCOSE",
    "nylon": "POLYAMIDE",
    "elastane": "ÉLASTHANNE / ELASTANE",
}

CASES: list[tuple[list[tuple[str, int]], list[str]]] = [
    (
        [("wool", 80), ("nylon", 20)],
        ["wash_30_gentle", "bleach_no", "tumble_dry_no", "iron_low", "dryclean_p"],
    ),
    ([("cotton", 100)], ["wash_60", "bleach_any", "tumble_dry_normal", "iron_high"]),
    ([("cotton", 95), ("elastane", 5)], ["wash_40", "bleach_no", "tumble_dry_low", "iron_medium"]),
    (
        [("silk", 100)],
        ["wash_30_very_gentle", "bleach_no", "tumble_dry_no", "iron_low", "dryclean_p"],
    ),
    ([("polyester", 65), ("viscose", 35)], ["wash_30", "bleach_no", "tumble_dry_low", "iron_low"]),
    ([("linen", 100)], ["wash_40", "bleach_non_chlorine", "dry_line", "iron_high"]),
    (
        [("cashmere", 100)],
        ["wash_no", "bleach_no", "tumble_dry_no", "iron_low", "dryclean_p_gentle"],
    ),
    ([("merino", 100)], ["wash_30_gentle", "bleach_no", "dry_flat", "iron_low"]),
    ([("viscose", 100)], ["wash_30_gentle", "bleach_no", "dry_drip", "iron_low", "dryclean_f"]),
    ([("nylon", 82), ("elastane", 18)], ["wash_30", "bleach_no", "tumble_dry_no", "iron_no"]),
    (
        [("wool", 50), ("cashmere", 50)],
        ["wash_no", "bleach_no", "tumble_dry_no", "iron_medium", "dryclean_p", "wetclean_w"],
    ),
    (
        [("polyester", 100)],
        ["wash_40_gentle", "bleach_no", "tumble_dry_low", "iron_low", "dryclean_no"],
    ),
]


def render(
    composition: list[tuple[str, int]], symbols: list[str], rng: random.Random
) -> Image.Image:
    width = max(720, 60 + len(symbols) * (SIZE + 16))
    img = Image.new("RGB", (width, 420), (250, 248, 240))
    d = ImageDraw.Draw(img)
    d.rectangle([4, 4, width - 5, 415], outline=(180, 180, 170), width=3)
    text_font = font(34)
    for i, (material, pct) in enumerate(composition):
        d.text((40, 30 + i * 46), f"{pct}% {PRINTED[material]}", fill=INK, font=text_font)
    y = 420 - SIZE - 40
    for i, code in enumerate(symbols):
        DRAWERS[code](d, 30 + i * (SIZE + 16), y)
    # Mild photo-like perturbations: slight rotation and blur on some labels.
    angle = rng.uniform(-4, 4)
    img = img.rotate(angle, expand=True, fillcolor=(200, 200, 200))
    if rng.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(0.8))
    return img


def main() -> None:
    rng = random.Random(42)
    (OUT_DIR / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for n, (composition, symbols) in enumerate(CASES, start=1):
        case_id = f"synthetic-{n:02d}"
        path = OUT_DIR / "images" / f"{case_id}.png"
        render(composition, symbols, rng).save(path)
        rows.append(
            {
                "id": case_id,
                "image": path.relative_to(OUT_DIR).as_posix(),
                "synthetic": True,
                "composition": [{"material": m, "percent": p} for m, p in composition],
                "symbols": symbols,
            }
        )
    with (OUT_DIR / "labels.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(rows)} labels written to {OUT_DIR}")


if __name__ == "__main__":
    main()
