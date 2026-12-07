"""Grounded answer generation with numbered citations."""

import re
from collections.abc import Sequence

from pydantic import BaseModel, Field

from caremind.generation.llm import ChatMessage, LLMClient, LLMResponse
from caremind.generation.prompts import load_prompt
from caremind.retrieval.models import RetrievedChunk
from caremind.text import Language, detect_language

LANGUAGE_NAMES: dict[Language, str] = {"fr": "French", "en": "English"}
SOURCES_HEADER: dict[Language, str] = {"fr": "Sources :", "en": "Sources:"}
NO_CONTEXT_ANSWER: dict[Language, str] = {
    "fr": "Je n'ai trouvé aucune source pertinente dans ma base pour répondre à cette question.",
    "en": "I could not find any relevant source in my knowledge base to answer this question.",
}

_CITATION_RE = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")
_MODEL_SOURCES_RE = re.compile(
    r"\n+\s*(?:\*\*)?(?:#+\s*)?(?:sources?|références?|references?)(?:\*\*)?\s*:?\s*(?:\*\*)?\s*\n"
    r"(?:\s*(?:[-*]|\[\d+\]|\d+[.)]).*(?:\n|$))+\s*\Z",
    re.IGNORECASE,
)
# Phrases a model uses when the sources do not answer the question.
_REFUSAL_RE = re.compile(
    r"(ne (?:contiennent|contient|mentionnent|mentionne|fournissent|fournit|traitent|traite|"
    r"précisent|précise|abordent|aborde) (?:pas|aucune?)|n'(?:abordent|aborde|indiquent|indique|"
    r"expliquent|explique) pas|pas d'information|aucune information|je ne (?:peux|suis) pas"
    r"|do(?:es)? not (?:contain|mention|provide|cover|include|address|explain)"
    r"|no (?:specific )?information|(?:can ?not|can't|unable to) (?:provide|answer|find))",
    re.IGNORECASE,
)
REFUSAL_MAX_CHARS = 400


EXCERPT_MAX_CHARS = 600


def excerpt(text: str, limit: int = EXCERPT_MAX_CHARS) -> str:
    """The passage shortened on a word boundary."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + " …"


class Citation(BaseModel):
    number: int
    chunk_id: str
    doc_id: str
    title: str
    section: str
    source: str
    # Start of the cited passage, for source cards in the web UI.
    excerpt: str = ""


class GeneratedAnswer(BaseModel):
    answer: str
    citations: list[Citation]
    language: Language
    # True when no answer could be grounded (no relevant source, or the model declined).
    refused: bool = False
    # Every [n] the model wrote (before invalid numbers were dropped), and the number of
    # sources it was given: measures citation validity.
    raw_citations: list[int] = Field(default_factory=list)
    n_sources: int = 0
    llm: LLMResponse | None = None


def format_context(chunks: Sequence[RetrievedChunk]) -> str:
    return "\n\n".join(
        f"[{i}] {c.title} — {c.section}\n{c.content}" for i, c in enumerate(chunks, start=1)
    )


def cited_numbers(text: str, n_sources: int) -> list[int]:
    """Valid source numbers cited in `text`, in order of first appearance."""
    numbers: list[int] = []
    for match in _CITATION_RE.finditer(text):
        for raw in re.split(r"[,;]", match.group(1)):
            n = int(raw)
            if 1 <= n <= n_sources and n not in numbers:
                numbers.append(n)
    return numbers


def raw_cited_numbers(text: str) -> list[int]:
    """Every source number cited in the model's text, valid or not (its own list excluded)."""
    body = _MODEL_SOURCES_RE.sub("", text.strip())
    return [
        int(raw)
        for match in _CITATION_RE.finditer(body)
        for raw in re.split(r"\s*[,;]\s*", match.group(1))
    ]


def clean_answer(text: str, n_sources: int) -> str:
    """Drop a sources list written by the model and citations to unknown sources."""
    text = _MODEL_SOURCES_RE.sub("", text.strip())

    def keep_valid(match: re.Match[str]) -> str:
        valid = [n for n in re.split(r"\s*[,;]\s*", match.group(1)) if 1 <= int(n) <= n_sources]
        return "".join(f"[{n}]" for n in valid)

    return _CITATION_RE.sub(keep_valid, text).strip()


def looks_like_refusal(text: str) -> bool:
    """Short answer stating that the sources do not answer the question.

    Long answers mentioning a gap ("the sources do not cover X, but ...") are partial
    answers and are not refusals.
    """
    body = _CITATION_RE.sub("", text).strip()
    return len(body) <= REFUSAL_MAX_CHARS and bool(_REFUSAL_RE.search(body))


def format_sources(citations: Sequence[Citation], language: Language) -> str:
    lines = [SOURCES_HEADER[language]]
    lines += [f"[{c.number}] {c.title} — {c.section} ({c.source})" for c in citations]
    return "\n".join(lines)


def generate_answer(
    question: str,
    chunks: Sequence[RetrievedChunk],
    llm: LLMClient,
    *,
    prompt_version: str = "v1",
    temperature: float = 0.0,
    max_tokens: int = 1024,
) -> GeneratedAnswer:
    language = detect_language(question)
    if not chunks:
        return GeneratedAnswer(
            answer=NO_CONTEXT_ANSWER[language], citations=[], language=language, refused=True
        )

    language_name = LANGUAGE_NAMES[language]
    system = load_prompt("answer", prompt_version, "system").format(language=language_name)
    user = load_prompt("answer", prompt_version, "user").format(
        context=format_context(chunks), question=question.strip(), language=language_name
    )
    response = llm.chat(
        [ChatMessage(role="system", content=system), ChatMessage(role="user", content=user)],
        temperature=temperature,
        max_tokens=max_tokens,
    )

    body = clean_answer(response.text, len(chunks))
    raw = raw_cited_numbers(response.text)
    if looks_like_refusal(body):
        # Small models still cite sources while declining: a refusal cites nothing.
        body = _CITATION_RE.sub("", body)
        body = re.sub(r"\s+([.,])", r"\1", body).strip()
        return GeneratedAnswer(
            answer=body,
            citations=[],
            language=language,
            refused=True,
            llm=response,
            raw_citations=raw,
            n_sources=len(chunks),
        )
    citations = [
        Citation(
            number=n,
            chunk_id=chunks[n - 1].chunk_id,
            doc_id=chunks[n - 1].doc_id,
            title=chunks[n - 1].title,
            section=chunks[n - 1].section,
            source=chunks[n - 1].source,
            excerpt=excerpt(chunks[n - 1].content),
        )
        for n in sorted(cited_numbers(body, len(chunks)))
    ]
    answer = f"{body}\n\n{format_sources(citations, language)}" if citations else body
    return GeneratedAnswer(
        answer=answer,
        citations=citations,
        language=language,
        llm=response,
        raw_citations=raw,
        n_sources=len(chunks),
    )
