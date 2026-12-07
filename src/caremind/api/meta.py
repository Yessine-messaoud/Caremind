"""What the web UI needs to render before the first question (`GET /meta`)."""

from collections.abc import Mapping, Sequence

from pydantic import BaseModel

from caremind.config import Settings
from caremind.demo import EXAMPLES
from caremind.vision.labels import CareSymbol


class Example(BaseModel):
    question: str
    city: str | None = None


class SymbolInfo(BaseModel):
    code: str
    category: str
    name: str
    meaning: str


class Meta(BaseModel):
    vision_enabled: bool
    # Symbols read on a photo are used in the answer (otherwise only traced).
    vision_symbols_used: bool
    cities: list[str]
    examples: list[Example]
    symbols: list[SymbolInfo]


def build_meta(
    settings: Settings, cities: Sequence[str], symbols: Mapping[str, CareSymbol]
) -> Meta:
    return Meta(
        vision_enabled=settings.vision_enabled,
        vision_symbols_used=settings.vision_enabled and settings.vision_use_symbols,
        cities=list(cities),
        examples=[Example(question=q, city=c) for q, c in EXAMPLES],
        symbols=[
            SymbolInfo(code=s.code, category=s.category, name=s.name, meaning=s.meaning)
            for s in symbols.values()
        ],
    )
