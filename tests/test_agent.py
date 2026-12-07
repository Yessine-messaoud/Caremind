import json
from decimal import Decimal

import pytest

from caremind.agent import CareAgent, LabelReadingUnavailableError, Router, ToolBox
from caremind.agent.agent import format_providers
from caremind.agent.tools import TOOL_SPECS, build_filters
from caremind.config import Settings
from caremind.db.providers import Provider, ServiceType
from tests.conftest import FakeRetriever, ScriptedLLM, make_chunk

SETTINGS = Settings(_env_file=None, use_filters=True)


def _decision(route: str, **kw: object) -> str:
    base: dict[str, object] = {
        "route": route,
        "material": None,
        "garment_type": None,
        "service_type": None,
        "city": None,
    }
    return json.dumps({**base, **kw})


class FakeFinder:
    def __init__(self, providers: list[Provider]) -> None:
        self.providers = providers
        self.calls: list[tuple[str, str, str | None]] = []

    def __call__(self, service: ServiceType, city: str, material: str | None) -> list[Provider]:
        self.calls.append((service, city, material))
        return [p for p in self.providers if material is None or material in p.materials]


PROVIDER = Provider(
    name="Maison du Cuir Imaginaire",
    service_type="repair",
    city="Paris",
    price_min_eur=Decimal(40),
    price_max_eur=Decimal(300),
    lead_time_days=14,
    materials=["leather"],
)


def _agent(
    router_reply: str, finder: FakeFinder | None = None, answer: str = "Nourrir [1]."
) -> tuple[CareAgent, ScriptedLLM, FakeRetriever, FakeFinder]:
    llm = ScriptedLLM(router_reply, answer)
    retriever = FakeRetriever([make_chunk(1)])
    finder = finder or FakeFinder([PROVIDER])
    tools = ToolBox(retriever, SETTINGS, provider_finder=finder)
    return CareAgent(Router(llm), tools, llm, SETTINGS), llm, retriever, finder


def test_care_route_searches_and_answers_without_providers() -> None:
    agent, _llm, retriever, finder = _agent(_decision("care", material="merino"))
    result = agent.ask("Comment laver mon pull en mérinos ?")
    assert result.route == "care"
    assert result.refused is False
    assert result.citations[0].chunk_id == "doc#1"
    assert result.providers == []
    assert finder.calls == []
    assert [s.name for s in result.trace] == ["route", "tool:rag_search", "generate"]
    assert retriever.filters[0] is not None
    assert retriever.filters[0].material == ["merino"]


def test_repair_route_adds_providers_for_request_city() -> None:
    agent, _, _, finder = _agent(
        _decision("repair", material="leather", garment_type="jacket", service_type="repair")
    )
    result = agent.ask("Ma veste en cuir est craquelée", city="Paris")
    assert finder.calls == [("repair", "Paris", "leather")]
    assert result.providers[0]["name"] == "Maison du Cuir Imaginaire"
    assert "Prestataires suggérés :" in result.answer
    assert "(données fictives de démonstration)" in result.answer
    assert "Maison du Cuir Imaginaire (Paris) : 40–300 €, ~14 j" in result.answer
    names = [s.name for s in result.trace]
    assert names == ["route", "tool:rag_search", "generate", "tool:find_provider"]
    assert result.trace[0].input_tokens == 50


def test_repair_uses_city_from_question_and_relaxes_material() -> None:
    agent, _, _, finder = _agent(
        _decision("repair", material="silk", service_type="repair", city="Paris")
    )
    result = agent.ask("Ma chemise en soie est déchirée, je suis à Paris")
    assert finder.calls == [("repair", "Paris", "silk"), ("repair", "Paris", None)]
    assert result.trace[-1].details["material_relaxed"] is True


def test_repair_without_city_asks_for_it() -> None:
    agent, _, _, finder = _agent(_decision("repair", service_type="repair"))
    result = agent.ask("Mon jean est troué")
    assert finder.calls == []
    assert result.answer.endswith(
        "Indiquez votre ville pour que je vous oriente vers un prestataire."
    )


def test_repair_with_no_provider_says_so() -> None:
    agent, _, _, _ = _agent(_decision("repair", service_type="cobbler"), FakeFinder([]))
    result = agent.ask("Ma semelle est usée", city="Lille")
    assert "Je n'ai pas de prestataire" in result.answer


def test_off_topic_refuses_without_tools() -> None:
    agent, llm, retriever, _finder = _agent(_decision("off_topic"))
    result = agent.ask("Give me a pasta recipe")
    assert result.route == "off_topic"
    assert result.refused is True
    assert result.answer.startswith("I am CareMind")
    assert retriever.queries == []
    assert llm.answer_calls == 0
    assert [s.name for s in result.trace] == ["route"]


def test_image_without_label_reader_raises() -> None:
    agent, _, _, _ = _agent(_decision("care"))
    with pytest.raises(LabelReadingUnavailableError):
        agent.ask("Que dit mon étiquette ?", image="aGVsbG8=")


def test_build_filters_only_uses_materials_named_in_question() -> None:
    assert build_filters("mon pull en laine").material == ["wool"]
    assert build_filters("Pourquoi mes leggings perdent leur élasticité ?").is_empty


def test_tool_specs_are_openai_compatible() -> None:
    names = [spec.as_openai_tool()["function"]["name"] for spec in TOOL_SPECS]
    assert names == ["rag_search", "find_provider", "read_label"]


def test_format_providers_never_shows_unknown_prices() -> None:
    real = Provider(
        name="Cordonnerie A",
        service_type="cobbler",
        city="Paris",
        address="3 rue X, 75001",
        is_fictional=False,
        source="OpenStreetMap",
    )
    fr = format_providers([real], "fr")
    assert "- Cordonnerie A (Paris) : 3 rue X, 75001" in fr
    assert "€" not in fr
    assert "OpenStreetMap" in fr
    assert "fictives" not in fr
    en = format_providers([PROVIDER], "en")
    assert "40–300 €, ~14 d" in en
    assert "(fictional demo data)" in en
