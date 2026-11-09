import json

import pytest

from caremind.agent.models import RouteDecision
from caremind.agent.router import (
    ROUTER_SCHEMA,
    Router,
    fix_service_type,
    keyword_route,
    parse_decision,
)
from tests.conftest import ScriptedLLM


@pytest.mark.parametrize(
    ("question", "route", "service"),
    [
        ("Comment laver mon pull en mérinos ?", "care", None),
        ("Que signifie le triangle barré sur l'étiquette ?", "care", None),
        ("How do I iron a linen shirt?", "care", None),
        ("Ma veste en cuir est craquelée, que faire ?", "repair", "repair"),
        ("Mon jean est troué à l'entrejambe", "repair", "repair"),
        ("La semelle de mes bottes est usée", "repair", "cobbler"),
        ("Il faut refaire l'ourlet de mon pantalon", "repair", "alterations"),
        ("My zip is broken", "repair", "alterations"),
        ("Quelle est la capitale de l'Australie ?", "off_topic", None),
        ("Give me a pasta recipe", "off_topic", None),
    ],
)
def test_keyword_route(question: str, route: str, service: str | None) -> None:
    decision = keyword_route(question)
    assert decision.route == route
    assert decision.service_type == service
    assert decision.source == "keywords"


def test_keyword_route_extracts_material_and_garment() -> None:
    decision = keyword_route("Ma veste en cuir est craquelée")
    assert (decision.material, decision.garment_type) == ("leather", "jacket")


def test_parse_decision_normalizes_unknown_values() -> None:
    raw = json.dumps(
        {
            "route": "care",
            "material": "unobtainium",
            "garment_type": "",
            "service_type": "cobbler",
            "city": "null",
        }
    )
    decision = parse_decision(raw)
    assert decision.route == "care"
    assert decision.material is None
    assert decision.garment_type is None
    assert decision.service_type is None  # only meaningful for repair
    assert decision.city is None


@pytest.mark.parametrize("raw", ["not json", "[1, 2]", '{"route": "weather"}'])
def test_parse_decision_rejects_bad_replies(raw: str) -> None:
    with pytest.raises(ValueError, match=r"Router reply|Invalid router"):
        parse_decision(raw)


def test_router_uses_llm_decision() -> None:
    reply = json.dumps(
        {
            "route": "repair",
            "material": "leather",
            "garment_type": "shoes",
            "service_type": None,
            "city": "Lyon",
        }
    )
    llm = ScriptedLLM(reply)
    decision = Router(llm).route("Mes chaussures en cuir sont abîmées à Lyon")
    assert decision.source == "llm"
    assert decision.city == "Lyon"
    assert decision.service_type == "cobbler"  # filled by heuristic for shoes
    assert llm.schema_calls == 1


@pytest.mark.parametrize("failure", [RuntimeError("ollama down"), "garbage"])
def test_router_falls_back_to_keywords(failure: str | Exception) -> None:
    decision = Router(ScriptedLLM(failure)).route("Mon jean est troué")
    assert decision.source == "keywords"
    assert decision.route == "repair"


def test_router_schema_excludes_label_route() -> None:
    route_schema = ROUTER_SCHEMA["properties"]["route"]  # type: ignore[index]
    assert "label" not in route_schema["enum"]


@pytest.mark.parametrize(
    ("question", "garment", "service", "expected"),
    [
        ("Ma veste en cuir est craquelée", "jacket", "cobbler", "repair"),
        ("Mes bottes en cuir sont abîmées", "shoes", "cobbler", "cobbler"),
        ("La anse de mon sac est cassée", None, "cobbler", "cobbler"),
        ("Mon pantalon est trop long", "trousers", None, "repair"),
        ("L'ourlet de mon pantalon est décousu", "trousers", None, "alterations"),
    ],
)
def test_fix_service_type(
    question: str, garment: str | None, service: str | None, expected: str
) -> None:
    decision = RouteDecision.model_validate(
        {"route": "repair", "garment_type": garment, "service_type": service}
    )
    assert fix_service_type(decision, question) == expected
