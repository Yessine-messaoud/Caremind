"""Agent tools with JSON-schema specs (documented, and usable for native tool calling).

Every call goes through `ToolBox.call`, which records a trace step with the tool name,
its arguments, latency and a result summary.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from caremind.agent.models import SERVICE_TYPES, Provider, ServiceType
from caremind.config import Settings
from caremind.db.providers import find_providers
from caremind.ingestion.vocabulary import GARMENT_TYPES, MATERIALS
from caremind.observability import Tracer
from caremind.pipeline import retrieve_step
from caremind.retrieval.filters import extract_filters
from caremind.retrieval.models import Filters, RetrievedChunk, Retriever
from caremind.vision.labels import LabelReading
from caremind.vision.reader import LabelReader


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]

    def as_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


RAG_SEARCH = ToolSpec(
    name="rag_search",
    description="Search the indexed garment care knowledge base (material sheets, care "
    "label symbols). Returns the most relevant passages.",
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "filters": {
                "type": "object",
                "properties": {
                    "material": {"type": "array", "items": {"enum": list(MATERIALS)}},
                    "garment_type": {"type": "array", "items": {"enum": list(GARMENT_TYPES)}},
                    "brand": {"type": ["string", "null"]},
                },
            },
        },
        "required": ["query"],
    },
)

FIND_PROVIDER = ToolSpec(
    name="find_provider",
    description="Find (fictional) local service providers able to clean, alter or repair "
    "a garment.",
    parameters={
        "type": "object",
        "properties": {
            "service_type": {"enum": list(SERVICE_TYPES)},
            "city": {"type": "string"},
            "material": {"type": ["string", "null"], "enum": [*MATERIALS, None]},
        },
        "required": ["service_type", "city"],
    },
)

READ_LABEL = ToolSpec(
    name="read_label",
    description="Extract the fibre composition and care symbols from a photo of a care label.",
    parameters={
        "type": "object",
        "properties": {"image": {"type": "string", "description": "base64-encoded image"}},
        "required": ["image"],
    },
)

TOOL_SPECS: tuple[ToolSpec, ...] = (RAG_SEARCH, FIND_PROVIDER, READ_LABEL)

ProviderFinder = Callable[[ServiceType, str, str | None], list[Provider]]


def build_filters(question: str) -> Filters:
    """Retrieval filters: only materials and brands named in the question.

    The router's material is deliberately not used here. The 7B router guesses a
    material the user never named (e.g. "nylon" for leggings), and filtering on that
    guess hides the right sheet (elastane): it cost 6 points of hit@5 in evaluation.
    The router's material is still used to match providers.
    """
    return extract_filters(question)


class ToolBox:
    def __init__(
        self,
        retriever: Retriever,
        settings: Settings,
        provider_finder: ProviderFinder | None = None,
        label_reader: LabelReader | None = None,
    ) -> None:
        self.retriever = retriever
        self.settings = settings
        self._find: ProviderFinder = provider_finder or self._find_in_db
        self.label_reader = label_reader

    def _find_in_db(
        self, service_type: ServiceType, city: str, material: str | None
    ) -> list[Provider]:
        return find_providers(self.settings.database_url, service_type, city, material)

    def rag_search(
        self, tracer: Tracer, query: str, filters: Filters | None = None
    ) -> list[RetrievedChunk]:
        return retrieve_step(
            tracer,
            self.retriever,
            query,
            self.settings,
            filters=filters,
            step_name="tool:rag_search",
        )

    def find_provider(
        self, tracer: Tracer, service_type: ServiceType, city: str, material: str | None = None
    ) -> list[Provider]:
        """Providers for this service in the city; drops the material constraint if empty."""
        args = {"service_type": service_type, "city": city, "material": material}
        with tracer.step("tool:find_provider", **args) as step:
            providers = self._find(service_type, city, material)
            if not providers and material is not None:
                providers = self._find(service_type, city, None)
                step.details["material_relaxed"] = True
            step.details["results"] = [p.name for p in providers]
        return providers

    def read_label(self, tracer: Tracer, image_b64: str) -> LabelReading:
        """Composition and care symbols read from a label photo by the vision model."""
        if self.label_reader is None:
            raise RuntimeError("No label reader configured")
        with tracer.step("tool:read_label", image_chars=len(image_b64)) as step:
            result = self.label_reader.read(image_b64)
            step.input_tokens = result.input_tokens
            step.output_tokens = result.output_tokens
            step.details["model"] = result.model
            step.details.update(result.reading.model_dump(exclude={"text"}))
        return result.reading
