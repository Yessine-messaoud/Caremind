"""Metadata filter extraction from questions and SQL rendering.

Only `material` and `brand` are applied as hard filters. Garment types are extracted
(and traced) but not filtered on: material sheets list typical garments only, so a
"wool jacket" question would wrongly exclude the wool sheet.
"""

from typing import Any

from caremind.ingestion.vocabulary import detect_garment_types, detect_materials
from caremind.retrieval.models import Filters


def extract_filters(question: str) -> Filters:
    return Filters(
        material=detect_materials(question),
        garment_type=detect_garment_types(question),
    )


def filter_sql(filters: Filters | None, alias: str = "c") -> tuple[str, dict[str, Any]]:
    """Return an `AND ...` SQL fragment and its named parameters.

    Chunks with no material tag (generic content) always pass the material filter.
    """
    if filters is None or filters.is_empty:
        return "", {}
    parts: list[str] = []
    params: dict[str, Any] = {}
    if filters.material:
        parts.append(
            f"(cardinality({alias}.material) = 0 OR {alias}.material && %(f_material)s::text[])"
        )
        params["f_material"] = filters.material
    if filters.brand:
        parts.append(f"({alias}.brand IS NULL OR lower({alias}.brand) = lower(%(f_brand)s))")
        params["f_brand"] = filters.brand
    return " AND " + " AND ".join(parts), params
