"""Care label readings: data models and pure post-processing of a vision model's output.

The vision model returns raw fibre names and symbol codes. This module maps them to the
project vocabulary (canonical materials, `care_symbols.json` codes), turns a reading into
retrieval filters, and into a citable source passage for the answer.
"""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, Field

from caremind.ingestion.vocabulary import MATERIALS, detect_materials
from caremind.retrieval.models import Filters, RetrievedChunk
from caremind.text import Language

LABEL_DOC_ID = "label-photo"
# Fibres below this share (e.g. 3 % elastane) do not drive the care advice.
MIN_FILTER_SHARE = 10.0
# Real labels carry one symbol per family; professional care may show two (P and W).
MAX_SYMBOLS_PER_CATEGORY: Mapping[str, int] = {"professional_care": 2}

LABEL_TITLE: dict[Language, str] = {
    "fr": "Étiquette photographiée",
    "en": "Photographed care label",
}
LABEL_SECTION: dict[Language, str] = {
    "fr": "Composition et symboles lus",
    "en": "Composition and symbols read",
}
COMPOSITION_LABEL: dict[Language, str] = {"fr": "Composition", "en": "Composition"}
# Symbols are read automatically (~80 % precision on real photos): the answer must tell the
# user to check them on the label.
SYMBOLS_LABEL: dict[Language, str] = {
    "fr": "Symboles d'entretien (détectés automatiquement, à vérifier sur l'étiquette)",
    "en": "Care symbols (detected automatically, check them on the label)",
}
# The garment's own label is more specific than the general material sheets: without this
# line the LLM mixed them (e.g. "limit bleach" from the cotton sheet on a "do not bleach" label).
LABEL_PRECEDENCE: dict[Language, str] = {
    "fr": "Ces consignes sont celles de l'étiquette du vêtement : elles priment sur les "
    "conseils généraux des fiches matières en cas de désaccord.",
    "en": "These are the garment's own label instructions: they take precedence over the "
    "general material sheets when they disagree.",
}


class CareSymbol(BaseModel):
    code: str
    category: str
    name: str
    meaning: str
    max_temp_c: int | None = None
    prohibitions: list[str] = Field(default_factory=list)


def load_care_symbols(path: Path) -> dict[str, CareSymbol]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {s["code"]: CareSymbol.model_validate(s) for s in data["symbols"]}


class RawFibre(BaseModel):
    name: str
    percent: float | None = None


SymbolShape = Literal[
    "tub", "hand_in_tub", "triangle", "square_with_circle", "square", "iron", "circle"
]
InnerLines = Literal["none", "curved_top", "vertical", "horizontal", "diagonal"]
SHAPES: tuple[str, ...] = get_args(SymbolShape)
INNER_LINES: tuple[str, ...] = get_args(InnerLines)


class RawSymbol(BaseModel):
    """A care symbol as *described* by the vision model (mapped to a code in Python)."""

    shape: SymbolShape
    crossed: bool = False
    number: int | None = None  # temperature written inside a tub
    letter: str | None = None  # letter inside a circle (P, F, W)
    dots: int = Field(default=0, ge=0, le=3)
    bars: int = Field(default=0, ge=0, le=2)  # bars under the symbol (gentle / very gentle)
    lines: InnerLines = "none"


class RawLabel(BaseModel):
    """What the vision model returns (before mapping to the project vocabulary).

    `symbols` holds catalogue codes chosen by the model (prompt v1); `symbol_details`
    holds descriptions that `symbol_code` maps to codes (prompt v2).
    """

    composition: list[RawFibre] = Field(default_factory=list)
    symbols: list[str] = Field(default_factory=list)
    symbol_details: list[RawSymbol] = Field(default_factory=list)
    text: str = ""


class FibreShare(BaseModel):
    material: str
    percent: float | None = None


class LabelReading(BaseModel):
    composition: list[FibreShare] = Field(default_factory=list)
    symbols: list[str] = Field(default_factory=list)
    unknown_materials: list[str] = Field(default_factory=list)
    unknown_symbols: list[str] = Field(default_factory=list)
    text: str = ""

    @property
    def is_empty(self) -> bool:
        return not (self.composition or self.symbols)

    @property
    def materials(self) -> list[str]:
        return [f.material for f in self.composition]


# A fibre name may match a generic and a specific material ("Laine mérinos"): keep the
# specific one.
_MORE_SPECIFIC: Mapping[str, tuple[str, ...]] = {"wool": ("merino", "cashmere")}
WASH_TEMPERATURES = (30, 40, 50, 60, 70, 95)
_BAR_SUFFIX = ("", "_gentle", "_very_gentle")
_NATURAL_DRYING: Mapping[str, str] = {
    "curved_top": "dry_line",
    "vertical": "dry_drip",
    "horizontal": "dry_flat",
    "diagonal": "dry_shade",
}
_IRON_DOTS: Mapping[int, str] = {1: "iron_low", 2: "iron_medium", 3: "iron_high"}


def canonical_material(name: str) -> str | None:
    """Map a fibre name as printed ("Laine vierge", "Polyamide", "WOOL") to a material id."""
    found = detect_materials(name)
    for generic, specifics in _MORE_SPECIFIC.items():
        if generic in found and any(s in found for s in specifics):
            found.remove(generic)
    return found[0] if found else None


def _wash_code(raw: "RawSymbol", known: Mapping[str, "CareSymbol"]) -> str | None:
    if raw.crossed:
        return "wash_no"
    if raw.shape == "hand_in_tub":
        return "wash_hand"
    if raw.number is None:
        return None
    number = raw.number
    temp = min(WASH_TEMPERATURES, key=lambda t: abs(t - number))
    # Fall back to fewer bars when the catalogue has no such variant (e.g. 95 gentle).
    for bars in range(raw.bars, -1, -1):
        code = f"wash_{temp}{_BAR_SUFFIX[bars]}"
        if code in known:
            return code
    return None


def _circle_code(raw: "RawSymbol") -> str | None:
    letter = (raw.letter or "").strip().upper()[:1]
    if raw.crossed:
        return "wetclean_no" if letter == "W" else "dryclean_no"
    if letter == "P":
        return "dryclean_p_gentle" if raw.bars else "dryclean_p"
    return {"W": "wetclean_w", "F": "dryclean_f"}.get(letter)


def symbol_code(raw: "RawSymbol", known: Mapping[str, "CareSymbol"]) -> str | None:
    """Deterministic mapping from a described pictogram to a `care_symbols.json` code."""
    code: str | None
    if raw.shape in ("tub", "hand_in_tub"):
        code = _wash_code(raw, known)
    elif raw.shape == "triangle":
        if raw.crossed:
            code = "bleach_no"
        else:
            code = "bleach_non_chlorine" if raw.lines == "diagonal" else "bleach_any"
    elif raw.shape == "square_with_circle":
        if raw.crossed:
            code = "tumble_dry_no"
        else:
            code = "tumble_dry_low" if raw.dots == 1 else "tumble_dry_normal"
    elif raw.shape == "square":
        code = _NATURAL_DRYING.get(raw.lines)
    elif raw.shape == "iron":
        code = "iron_no" if raw.crossed else _IRON_DOTS.get(raw.dots)
    else:
        code = _circle_code(raw)
    return code if code in known else None


def _clamp_percent(value: float | None) -> float | None:
    if value is None or not 0 < value <= 100:
        return None
    return round(value, 1)


def parse_label(raw: RawLabel, known_symbols: Mapping[str, CareSymbol]) -> LabelReading:
    """Map raw names/codes to the vocabulary, merge duplicates, drop impossible readings."""
    shares: dict[str, float | None] = {}
    unknown_materials: list[str] = []
    for fibre in raw.composition:
        material = canonical_material(fibre.name)
        if material is None:
            if fibre.name.strip():
                unknown_materials.append(fibre.name.strip())
            continue
        percent = _clamp_percent(fibre.percent)
        previous = shares.get(material)
        if material in shares and previous is not None and percent is not None:
            shares[material] = min(previous + percent, 100.0)
        elif previous is None:
            shares[material] = percent
    composition = [FibreShare(material=m, percent=p) for m, p in shares.items()]
    composition.sort(key=lambda f: -(f.percent or 0.0))

    symbols: list[str] = []
    unknown_symbols: list[str] = []
    per_category: dict[str, int] = {}
    candidates = [c.strip() for c in raw.symbols]
    for detail in raw.symbol_details:
        mapped = symbol_code(detail, known_symbols)
        if mapped is None:
            unknown_symbols.append(detail.model_dump_json(exclude_defaults=True))
        else:
            candidates.append(mapped)
    for code in candidates:
        symbol = known_symbols.get(code)
        if symbol is None:
            if code:
                unknown_symbols.append(code)
            continue
        limit = MAX_SYMBOLS_PER_CATEGORY.get(symbol.category, 1)
        if code in symbols or per_category.get(symbol.category, 0) >= limit:
            continue  # duplicate, or a second contradictory symbol of the same family
        symbols.append(code)
        per_category[symbol.category] = per_category.get(symbol.category, 0) + 1

    return LabelReading(
        composition=composition,
        symbols=symbols,
        unknown_materials=unknown_materials,
        unknown_symbols=unknown_symbols,
        text=raw.text.strip(),
    )


def label_filters(reading: LabelReading) -> list[str]:
    """Materials to filter retrieval on: main fibres only (unknown share counts as main)."""
    return [
        f.material
        for f in reading.composition
        if f.percent is None or f.percent >= MIN_FILTER_SHARE
    ]


def merge_filters(filters: Filters, materials: Sequence[str]) -> Filters:
    merged = list(filters.material)
    merged += [m for m in materials if m not in merged]
    return filters.model_copy(update={"material": merged})


def material_name(material: str, language: Language) -> str:
    """Display name: the French surface form for FR, the canonical id for EN."""
    return MATERIALS[material][0] if language == "fr" else material


def label_query(question: str, reading: LabelReading, language: Language) -> str:
    """Retrieval query: the question enriched with the fibres read on the label."""
    names = [material_name(m, language) for m in label_filters(reading)]
    return f"{question.strip()} ({', '.join(names)})" if names else question.strip()


def format_composition(reading: LabelReading, language: Language) -> str:
    parts = []
    for fibre in reading.composition:
        name = material_name(fibre.material, language)
        parts.append(f"{fibre.percent:g} % {name}" if fibre.percent is not None else name)
    return ", ".join(parts)


def label_chunk(
    reading: LabelReading,
    known_symbols: Mapping[str, CareSymbol],
    language: Language,
    include_symbols: bool = True,
) -> RetrievedChunk:
    """The label reading as a numbered, citable source for the answer."""
    lines = []
    if reading.composition:
        lines.append(f"{COMPOSITION_LABEL[language]} : {format_composition(reading, language)}")
    if include_symbols and reading.symbols:
        lines.append(f"{SYMBOLS_LABEL[language]} :")
        lines += [
            f"- {known_symbols[c].name} : {known_symbols[c].meaning}" for c in reading.symbols
        ]
        lines.append(LABEL_PRECEDENCE[language])
    return RetrievedChunk(
        chunk_id=f"{LABEL_DOC_ID}#1",
        doc_id=LABEL_DOC_ID,
        title=LABEL_TITLE[language],
        section=LABEL_SECTION[language],
        content="\n".join(lines),
        source="photo",
        language="fr",
        material=reading.materials,
        score=1.0,
        dense_score=1.0,
    )
