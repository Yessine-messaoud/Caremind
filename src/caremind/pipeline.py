"""RAG orchestration: retrieve -> relevance gate -> generate, with tracing."""

from typing import Any

from pydantic import BaseModel, Field

from caremind.config import Settings
from caremind.generation.answer import Citation, generate_answer
from caremind.generation.llm import LLMClient
from caremind.observability import Tracer, TraceStep
from caremind.retrieval.factory import is_relevant
from caremind.retrieval.models import Retriever


class AskResult(BaseModel):
    answer: str
    citations: list[Citation]
    providers: list[dict[str, Any]] = Field(default_factory=list)
    trace: list[TraceStep]


class RagPipeline:
    def __init__(self, retriever: Retriever, llm: LLMClient, settings: Settings) -> None:
        self.retriever = retriever
        self.llm = llm
        self.settings = settings

    def ask(self, question: str, city: str | None = None) -> AskResult:
        tracer = Tracer()
        with tracer.step("retrieve", query=question, k=self.settings.top_k) as step:
            result = self.retriever.search(question, self.settings.top_k)
            chunks = [c for c in result.chunks if is_relevant(c, self.settings)]
            step.details.update(result.details)
            step.details["chunk_ids"] = [c.chunk_id for c in chunks]
            step.details["scores"] = [round(c.score, 4) for c in result.chunks]
            step.details["below_min_score"] = len(result.chunks) - len(chunks)

        with tracer.step("generate", prompt_version=self.settings.prompt_version) as step:
            generated = generate_answer(
                question,
                chunks,
                self.llm,
                prompt_version=self.settings.prompt_version,
                temperature=self.settings.llm_temperature,
                max_tokens=self.settings.llm_max_tokens,
            )
            if generated.llm:
                step.input_tokens = generated.llm.input_tokens
                step.output_tokens = generated.llm.output_tokens
                step.details["model"] = generated.llm.model
            step.details["language"] = generated.language
            step.details["cited"] = [c.number for c in generated.citations]

        return AskResult(answer=generated.answer, citations=generated.citations, trace=tracer.steps)
