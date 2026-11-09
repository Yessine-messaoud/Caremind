"""Question router: LLM with a JSON schema, keyword fallback when the LLM fails."""

import json
import logging
import re

from pydantic import ValidationError

from caremind.agent.models import ROUTES, SERVICE_TYPES, RouteDecision, ServiceType
from caremind.generation.llm import ChatMessage, LLMClient, LLMResponse
from caremind.generation.prompts import load_prompt
from caremind.ingestion.vocabulary import (
    GARMENT_TYPES,
    MATERIALS,
    detect_garment_types,
    detect_materials,
)
from caremind.text import normalize

logger = logging.getLogger(__name__)

ROUTER_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "route": {"type": "string", "enum": [r for r in ROUTES if r != "label"]},
        "material": {"type": ["string", "null"], "enum": [*MATERIALS, None]},
        "garment_type": {"type": ["string", "null"], "enum": [*GARMENT_TYPES, None]},
        "service_type": {"type": ["string", "null"], "enum": [*SERVICE_TYPES, None]},
        "city": {"type": ["string", "null"]},
    },
    "required": ["route", "material", "garment_type", "service_type", "city"],
}

_DAMAGE_STEMS = (
    "trou",
    "dechir",
    "craquel",
    "casse",
    "decousu",
    "usure",
    "usee",
    "abime",
    "retreci",
    "feutre",
    "bouloch",
    "accroc",
    "repar",
    "retouch",
    "ourlet",
    "fermeture",
    "bouton",
    "semelle",
    "talon",
    "elasticite",
    "decolor",
    "hole",
    "tear",
    "torn",
    "crack",
    "broken",
    "ripped",
    "worn",
    "shrunk",
    "felted",
    "repair",
    "fix",
    "mend",
    "zip",
    "button",
    "sole",
    "heel",
    "hem",
    "pilling",
    "snag",
)
_CARE_STEMS = (
    "lav",
    "sech",
    "repass",
    "tache",
    "detach",
    "ranger",
    "stock",
    "etiquet",
    "symbole",
    "entretien",
    "nettoy",
    "pressing",
    "javel",
    "assouplis",
    "mite",
    "vapeur",
    "wash",
    "dry",
    "iron",
    "stain",
    "store",
    "storage",
    "label",
    "symbol",
    "care",
    "clean",
    "bleach",
    "softener",
    "moth",
    "steam",
)
_SERVICE_STEMS: tuple[tuple[ServiceType, tuple[str, ...]], ...] = (
    (
        "alterations",
        (
            "ourlet",
            "fermeture",
            "bouton",
            "elastique",
            "retouch",
            "hem",
            "zip",
            "button",
            "resize",
            "taille",
        ),
    ),
    ("dry_cleaning", ("tache", "stain", "pressing", "nettoy", "clean")),
)


def _has_stem(text: str, stems: tuple[str, ...]) -> bool:
    words = re.findall(r"\w+", text)
    return any(w.startswith(stem) for w in words for stem in stems)


def default_service_type(material: str | None, garment: str | None, text: str) -> ServiceType:
    """Heuristic service type for a repair question."""
    if garment == "shoes":
        return "cobbler"
    for service, stems in _SERVICE_STEMS:
        if _has_stem(text, stems):
            return service
    return "repair"


COBBLER_GARMENTS = frozenset({"shoes", "bag"})


def fix_service_type(decision: RouteDecision, question: str) -> ServiceType:
    """Fill a missing service type and correct an implausible one.

    A cobbler only handles shoes and bags; small LLMs tend to send any leather item there.
    """
    service = decision.service_type
    if service is None:
        return default_service_type(decision.material, decision.garment_type, normalize(question))
    if service == "cobbler" and decision.garment_type not in COBBLER_GARMENTS:
        garments = set(detect_garment_types(question))
        if not garments & COBBLER_GARMENTS:
            return "repair"
    return service


def keyword_route(question: str) -> RouteDecision:
    """Deterministic fallback router based on the FR/EN vocabulary and keyword stems."""
    text = normalize(question)
    materials = detect_materials(question)
    garments = detect_garment_types(question)
    material = materials[0] if materials else None
    garment = garments[0] if garments else None
    if _has_stem(text, _DAMAGE_STEMS):
        return RouteDecision(
            route="repair",
            material=material,
            garment_type=garment,
            service_type=default_service_type(material, garment, text),
            source="keywords",
        )
    if materials or garments or _has_stem(text, _CARE_STEMS):
        return RouteDecision(
            route="care", material=material, garment_type=garment, source="keywords"
        )
    return RouteDecision(route="off_topic", source="keywords")


def parse_decision(raw: str) -> RouteDecision:
    """Parse and normalize the router's JSON reply (raises ValueError if unusable)."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Router reply is not JSON: {raw[:200]!r}") from exc
    if not isinstance(data, dict):
        raise ValueError("Router reply is not a JSON object")
    data = {k: (None if v in ("", "null", "none") else v) for k, v in data.items()}
    if data.get("material") not in MATERIALS:
        data["material"] = None
    if data.get("garment_type") not in GARMENT_TYPES:
        data["garment_type"] = None
    if data.get("route") != "repair":
        data["service_type"] = None
    try:
        return RouteDecision.model_validate({**data, "source": "llm"})
    except ValidationError as exc:
        raise ValueError(f"Invalid router decision: {exc}") from exc


class Router:
    def __init__(self, llm: LLMClient, prompt_version: str = "v1") -> None:
        self.llm = llm
        self.prompt_version = prompt_version
        self.last_response: LLMResponse | None = None

    def route(self, question: str) -> RouteDecision:
        system = load_prompt("router", self.prompt_version, "system").format(
            materials=", ".join(MATERIALS), garments=", ".join(GARMENT_TYPES)
        )
        user = load_prompt("router", self.prompt_version, "user").format(question=question)
        self.last_response = None
        try:
            self.last_response = self.llm.chat(
                [
                    ChatMessage(role="system", content=system),
                    ChatMessage(role="user", content=user),
                ],
                temperature=0.0,
                max_tokens=200,
                json_schema=ROUTER_SCHEMA,
            )
            decision = parse_decision(self.last_response.text)
        except Exception as exc:  # LLM down, bad JSON...: never block the request
            logger.warning("LLM routing failed, using keywords: %s", exc)
            return keyword_route(question)
        if decision.route == "repair":
            decision.service_type = fix_service_type(decision, question)
        return decision
