"""Canonical materials / garment types and their FR/EN surface forms.

Used to tag chunks at ingestion time and (phase 4) to extract filters from questions.
Canonical ids are English slugs; matching is accent- and case-insensitive.
"""

import re
from collections.abc import Mapping
from functools import cache

from caremind.text import normalize

MATERIALS: Mapping[str, tuple[str, ...]] = {
    "wool": ("laine", "laines", "lainage", "lainages", "wool", "woollen", "woolen"),
    "merino": ("merinos", "merino"),
    "cashmere": ("cachemire", "cashmere"),
    "silk": ("soie", "silk"),
    "cotton": ("coton", "cotton"),
    "linen": ("lin", "linen"),
    "denim": ("denim",),
    "leather": ("cuir", "leather"),
    "suede": ("daim", "suede", "cuir velours"),
    "polyester": ("polyester",),
    "viscose": ("viscose", "rayonne"),
    "nylon": ("nylon", "polyamide"),
    "elastane": ("elasthanne", "elastane", "spandex"),
}

GARMENT_TYPES: Mapping[str, tuple[str, ...]] = {
    "sweater": (
        "pull",
        "pulls",
        "pull-over",
        "chandail",
        "sweater",
        "sweaters",
        "jumper",
        "pullover",
        "sweat-shirt",
    ),
    "cardigan": ("gilet", "gilets", "cardigan", "cardigans"),
    "t-shirt": ("t-shirt", "t-shirts", "tee-shirt", "tee-shirts", "tshirt", "tee"),
    "shirt": ("chemise", "chemises", "shirt", "shirts"),
    "blouse": ("chemisier", "chemisiers", "blouse", "blouses"),
    "dress": ("robe", "robes", "dress", "dresses"),
    "skirt": ("jupe", "jupes", "skirt", "skirts"),
    "trousers": ("pantalon", "pantalons", "trousers", "pants", "chino", "chinos"),
    "jeans": ("jean", "jeans"),
    "jacket": (
        "veste",
        "vestes",
        "blouson",
        "blousons",
        "jacket",
        "jackets",
        "perfecto",
        "doudoune",
        "doudounes",
        "coupe-vent",
        "parka",
    ),
    "coat": ("manteau", "manteaux", "coat", "coats", "trench"),
    "suit": ("costume", "costumes", "tailleur", "blazer", "suit", "suits"),
    "shoes": (
        "chaussure",
        "chaussures",
        "basket",
        "baskets",
        "botte",
        "bottes",
        "bottine",
        "bottines",
        "mocassin",
        "mocassins",
        "shoe",
        "shoes",
        "boot",
        "boots",
        "sneaker",
        "sneakers",
        "semelle",
        "semelles",
    ),
    "bag": ("sac", "sacs", "bag", "bags", "handbag"),
    "scarf": ("echarpe", "echarpes", "foulard", "foulards", "scarf", "scarves"),
    "hat": ("bonnet", "bonnets", "chapeau", "chapeaux", "hat", "hats", "beanie"),
    "gloves": ("gant", "gants", "glove", "gloves"),
    "socks": ("chaussette", "chaussettes", "sock", "socks", "collant", "collants", "tights"),
    "underwear": (
        "lingerie",
        "sous-vetement",
        "sous-vetements",
        "underwear",
        "soutien-gorge",
        "bra",
        "culotte",
        "boxer",
    ),
    "swimwear": ("maillot de bain", "maillots de bain", "maillot", "swimsuit", "swimwear"),
    "activewear": (
        "vetement de sport",
        "vetements de sport",
        "legging",
        "leggings",
        "sportswear",
        "activewear",
        "sous-couche",
        "base layer",
    ),
    "tie": ("cravate", "cravates", "tie", "ties"),
}


@cache
def _pattern(terms: tuple[str, ...]) -> re.Pattern[str]:
    alternatives = sorted((re.escape(normalize(t)) for t in terms), key=len, reverse=True)
    return re.compile(r"(?<![\w-])(?:" + "|".join(alternatives) + r")(?![\w-])")


def detect_terms(text: str, vocabulary: Mapping[str, tuple[str, ...]]) -> list[str]:
    """Return canonical ids whose surface forms occur in `text`, in vocabulary order."""
    norm = normalize(text)
    return [canonical for canonical, terms in vocabulary.items() if _pattern(terms).search(norm)]


def detect_materials(text: str) -> list[str]:
    return detect_terms(text, MATERIALS)


def detect_garment_types(text: str) -> list[str]:
    return detect_terms(text, GARMENT_TYPES)
