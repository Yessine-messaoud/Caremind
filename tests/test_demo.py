from caremind.agent.agent import PROVIDERS_HEADER
from caremind.config import Settings
from caremind.demo import (
    answer_body,
    pipeline_description,
    provider_rows,
    total_tokens,
    trace_rows,
)
from caremind.observability import TraceStep
from caremind.pipeline import AskResult

STEPS = [
    TraceStep(name="route", latency_ms=812.4, input_tokens=300, output_tokens=40),
    TraceStep(name="tool:rag_search", latency_ms=95.0, details={"query": "x" * 500}),
]


def _result(answer: str, providers: list[dict[str, object]] | None = None) -> AskResult:
    return AskResult(answer=answer, citations=[], providers=providers or [], trace=STEPS)


PROVIDERS = f"{PROVIDERS_HEADER['fr']}\n- A"


def test_answer_body_strips_sources_but_keeps_providers() -> None:
    answer = (
        "Nourrir le cuir [1].\n\nSources :\n[1] Cuir — Réparations (cuir.md)\n"
        f"[2] Cuir — Stockage (cuir.md)\n\n{PROVIDERS}"
    )
    assert answer_body(_result(answer)) == f"Nourrir le cuir [1].\n\n{PROVIDERS}"
    assert answer_body(_result("Wash at 30 °C [1].\n\nSources:\n[1] Wool")) == (
        "Wash at 30 °C [1]."
    )
    assert answer_body(_result(answer), drop_providers=True) == "Nourrir le cuir [1]."
    assert answer_body(_result("Hors sujet.")) == "Hors sujet."


def test_trace_rows_and_tokens() -> None:
    rows = trace_rows(STEPS)
    assert rows[0] == {
        "step": "route",
        "latency (ms)": 812,
        "tokens in": 300,
        "tokens out": 40,
        "details": "{}",
    }
    assert len(rows[1]["details"]) == 160
    assert total_tokens(STEPS) == 340


def test_provider_rows() -> None:
    provider = {
        "name": "Maison",
        "service_type": "repair",
        "city": "Paris",
        "price_min_eur": "40.00",
        "price_max_eur": "300.00",
        "lead_time_days": 14,
    }
    assert provider_rows(_result("x", [provider]))[0]["price (€)"] == "40–300"
    real = {
        "name": "A",
        "service_type": "cobbler",
        "city": "Paris",
        "is_fictional": False,
        "price_min_eur": None,
        "price_max_eur": None,
        "lead_time_days": None,
    }
    row = provider_rows(_result("x", [real]))[0]
    assert row["price (€)"] == "not listed"
    assert row["source"] == "© OpenStreetMap"


def test_pipeline_description_reflects_settings() -> None:
    settings = Settings(_env_file=None, use_lexical=True, use_rerank=False, vision_enabled=False)
    described = dict(pipeline_description(settings))
    assert described["Retrieval"] == "dense + lexical + RRF + metadata filters, top-5"
    assert described["Label photos"] == "unavailable"
