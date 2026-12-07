"""Pure helpers for the Streamlit demo (kept out of the UI script so they can be tested)."""

import json
from collections.abc import Sequence
from typing import Any

from caremind.agent.agent import PROVIDERS_HEADER
from caremind.config import Settings
from caremind.observability import TraceStep
from caremind.pipeline import AskResult

EXAMPLES: tuple[tuple[str, str | None], ...] = (
    ("Comment laver mon pull en mérinos ?", None),
    ("Ma veste en cuir est craquelée, que faire ?", "Paris"),
    ("Le talon de mes bottes est usé, où le faire réparer ?", "Lyon"),
    ("How do I iron a linen shirt?", None),
    ("Que signifie un triangle barré sur une étiquette ?", None),
    ("Comment teindre un jean en noir ?", None),
    ("Quelle est la capitale de l'Australie ?", None),
)

ROUTE_LABELS: dict[str, str] = {
    "care": "Entretien / care",
    "repair": "Réparation / repair",
    "label": "Étiquette / label",
    "off_topic": "Hors sujet / off-topic",
}


def pipeline_description(settings: Settings) -> list[tuple[str, str]]:
    """What the running configuration does, for the sidebar."""
    stages = ["dense"]
    if settings.use_lexical:
        stages.append("lexical + RRF")
    if settings.use_rerank:
        stages.append("rerank")
    if settings.use_filters:
        stages.append("metadata filters")
    return [
        ("LLM", f"{settings.llm_model} ({settings.llm_provider})"),
        ("Embeddings", settings.embedding_model),
        ("Retrieval", " + ".join(stages) + f", top-{settings.top_k}"),
        ("Answer prompt", settings.prompt_version),
        ("Label photos", settings.vision_model if settings.vision_enabled else "unavailable"),
    ]


def _short(value: Any, limit: int = 160) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def trace_rows(steps: Sequence[TraceStep]) -> list[dict[str, Any]]:
    return [
        {
            "step": s.name,
            "latency (ms)": round(s.latency_ms),
            "tokens in": s.input_tokens or 0,
            "tokens out": s.output_tokens or 0,
            "details": _short(s.details),
        }
        for s in steps
    ]


def _price_range(provider: dict[str, Any]) -> str:
    low, high = provider.get("price_min_eur"), provider.get("price_max_eur")
    if low is None or high is None:
        return "not listed"
    return f"{float(low):.0f}–{float(high):.0f}"


def provider_rows(result: AskResult) -> list[dict[str, Any]]:
    return [
        {
            "name": p["name"],
            "service": p["service_type"],
            "city": p["city"],
            "price (€)": _price_range(p),
            "lead time (days)": p.get("lead_time_days"),
            "address": p.get("address"),
            "source": "fictional" if p.get("is_fictional", True) else "© OpenStreetMap",
        }
        for p in result.providers
    ]


def answer_body(result: AskResult, drop_providers: bool = False) -> str:
    """The answer without the appended source list (sources are shown separately).

    With `drop_providers`, the provider block is removed too (shown as a table).
    """
    answer = result.answer
    if drop_providers:
        for header in PROVIDERS_HEADER.values():
            answer = answer.split(f"\n\n{header}", 1)[0]
    for header in ("\n\nSources :", "\n\nSources:"):
        if header in answer:
            before, _, after = answer.partition(header)
            # Keep what may follow the source list (provider block or city hint).
            tail = after.split("\n\n", 1)[1] if "\n\n" in after else ""
            return f"{before}\n\n{tail}".strip()
    return answer


def total_tokens(steps: Sequence[TraceStep]) -> int:
    return sum((s.input_tokens or 0) + (s.output_tokens or 0) for s in steps)
