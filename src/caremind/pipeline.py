"""RAG building blocks (traced retrieve and generate steps) and the plain RAG pipeline.

`RagPipeline` answers every question with retrieval + generation, without routing; it is
used to evaluate retrieval variants in isolation. The agent (`caremind.agent`) reuses
the same steps.
"""

from typing import Any

from pydantic import BaseModel, Field

from caremind.config import Settings
from caremind.generation.answer import Citation, GeneratedAnswer, generate_answer
from caremind.generation.llm import LLMClient
from caremind.observability import Tracer, TraceStep
from caremind.retrieval.factory import is_relevant
from caremind.retrieval.models import Filters, RetrievedChunk, Retriever


class AskResult(BaseModel):
    answer: str
    citations: list[Citation]
    providers: list[dict[str, Any]] = Field(default_factory=list)
    route: str | None = None
    refused: bool = False
    trace: list[TraceStep]


def retrieve_step(
    tracer: Tracer,
    retriever: Retriever,
    query: str,
    settings: Settings,
    filters: Filters | None = None,
    step_name: str = "retrieve",
) -> list[RetrievedChunk]:
    """Retrieve top-k chunks and drop those below the relevance threshold."""
    with tracer.step(step_name, query=query, k=settings.top_k) as step:
        result = retriever.search(query, settings.top_k, filters=filters)
        chunks = [c for c in result.chunks if is_relevant(c, settings)]
        step.details.update(result.details)
        step.details["chunk_ids"] = [c.chunk_id for c in chunks]
        step.details["chunk_scores"] = [round(c.score, 4) for c in chunks]
        step.details["scores"] = [round(c.score, 4) for c in result.chunks]
        step.details["below_min_score"] = len(result.chunks) - len(chunks)
    return chunks


def generate_step(
    tracer: Tracer,
    llm: LLMClient,
    question: str,
    chunks: list[RetrievedChunk],
    settings: Settings,
) -> GeneratedAnswer:
    with tracer.step("generate", prompt_version=settings.prompt_version) as step:
        generated = generate_answer(
            question,
            chunks,
            llm,
            prompt_version=settings.prompt_version,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
        if generated.llm:
            step.input_tokens = generated.llm.input_tokens
            step.output_tokens = generated.llm.output_tokens
            step.details["model"] = generated.llm.model
        step.details["language"] = generated.language
        step.details["cited"] = [c.number for c in generated.citations]
        step.details["raw_citations"] = generated.raw_citations
        step.details["n_sources"] = generated.n_sources
        step.details["refused"] = generated.refused
    return generated


class RagPipeline:
    def __init__(self, retriever: Retriever, llm: LLMClient, settings: Settings) -> None:
        self.retriever = retriever
        self.llm = llm
        self.settings = settings

    def ask(self, question: str, city: str | None = None) -> AskResult:
        tracer = Tracer()
        chunks = retrieve_step(tracer, self.retriever, question, self.settings)
        generated = generate_step(tracer, self.llm, question, chunks, self.settings)
        return AskResult(
            answer=generated.answer,
            citations=generated.citations,
            refused=generated.refused,
            trace=tracer.steps,
        )
