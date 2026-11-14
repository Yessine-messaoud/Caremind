"""Chunking strategies compared in B1.

- `section`: production chunking (markdown sections, split above ~500 tokens).
- `fixed`: windows of N tokens with overlap over the whole document, ignoring headings.
- `recursive`: lines merged up to N tokens across section boundaries (long lines split
  into sentences, then words), in the spirit of LangChain's recursive splitter.
- `parent_child`: small children (~128 tokens) are searched, their parent section is
  returned.

A chunk may span several sections (`fixed`, `recursive`); it is relevant to a question
when it covers one of the expected sections.
"""

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel

from caremind.ingestion.chunking import chunk_document, split_text
from caremind.ingestion.markdown import split_sections
from caremind.ingestion.models import SourceDocument
from caremind.ingestion.vocabulary import detect_materials
from caremind.text import estimate_tokens

ChunkingName = Literal["section", "fixed", "recursive", "parent_child"]


class BenchChunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    sections: list[str]  # sections covered, in reading order
    text: str
    embed_text: str
    material: list[str]
    language: str
    parent: str | None = None  # parent-child: the section returned instead of the child

    @property
    def tokens(self) -> int:
        return estimate_tokens(self.text)


def _materials(doc: SourceDocument, text: str) -> list[str]:
    return doc.material or detect_materials(text)


def section_chunks(docs: Sequence[SourceDocument], size: int, overlap: int) -> list[BenchChunk]:
    out: list[BenchChunk] = []
    for doc in docs:
        for c in chunk_document(doc, size, overlap):
            out.append(
                BenchChunk(
                    chunk_id=c.chunk_id,
                    doc_id=c.doc_id,
                    title=c.title,
                    sections=[c.section],
                    text=c.content,
                    embed_text=c.embedding_text(),
                    material=c.material,
                    language=c.language,
                )
            )
    return out


def _labelled_words(doc: SourceDocument) -> list[tuple[str, str]]:
    """(word, section) pairs of the document, headings included as words."""
    words: list[tuple[str, str]] = []
    for section in split_sections(doc.body):
        for word in f"{section.heading}\n{section.text}".split():
            words.append((word, section.heading))
    return words


def _word_cost(word: str) -> float:
    """Token cost of one word, consistent with `estimate_tokens` (1.3 + punctuation)."""
    return 1.3 + sum(1 for ch in word if not (ch.isalnum() or ch == "_"))


def _windows(costs: Sequence[float], size: int, overlap: int) -> list[tuple[int, int]]:
    """[start, end) word windows of <= `size` tokens, consecutive ones sharing ~`overlap`."""
    windows: list[tuple[int, int]] = []
    start = 0
    while start < len(costs):
        end, total = start, 0.0
        while end < len(costs) and (end == start or total + costs[end] <= size):
            total += costs[end]
            end += 1
        windows.append((start, end))
        if end >= len(costs):
            break
        back, shared = end, 0.0
        while back - 1 > start and shared + costs[back - 1] <= overlap:
            back -= 1
            shared += costs[back]
        start = back
    return windows


def fixed_chunks(docs: Sequence[SourceDocument], size: int, overlap: int) -> list[BenchChunk]:
    out: list[BenchChunk] = []
    for doc in docs:
        words = _labelled_words(doc)
        costs = [_word_cost(w) for w, _ in words]
        for i, (start, end) in enumerate(_windows(costs, size, overlap)):
            window = words[start:end]
            text = " ".join(w for w, _ in window)
            out.append(
                BenchChunk(
                    chunk_id=f"{doc.doc_id}#f{i}",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    sections=list(dict.fromkeys(s for _, s in window)),
                    text=text,
                    embed_text=f"{doc.title}\n{text}",
                    material=_materials(doc, text),
                    language=doc.language,
                )
            )
    return out


def recursive_chunks(docs: Sequence[SourceDocument], size: int, overlap: int) -> list[BenchChunk]:
    out: list[BenchChunk] = []
    for doc in docs:
        lines: list[tuple[str, str]] = []
        for section in split_sections(doc.body):
            lines.append((section.heading, section.heading))
            for piece in split_text(section.text, size, 0):
                lines += [(ln, section.heading) for ln in piece.splitlines() if ln.strip()]
        current: list[tuple[str, str]] = []
        pieces: list[list[tuple[str, str]]] = []
        for line in lines:
            candidate = [*current, line]
            if current and estimate_tokens("\n".join(t for t, _ in candidate)) > size:
                pieces.append(current)
                tail: list[tuple[str, str]] = []
                for prev in reversed(current):
                    if estimate_tokens("\n".join(t for t, _ in [prev, *tail])) > overlap:
                        break
                    tail.insert(0, prev)
                current = [*tail, line]
            else:
                current = candidate
        if current:
            pieces.append(current)
        for i, group in enumerate(pieces):
            text = "\n".join(t for t, _ in group)
            out.append(
                BenchChunk(
                    chunk_id=f"{doc.doc_id}#r{i}",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    sections=list(dict.fromkeys(s for _, s in group)),
                    text=text,
                    embed_text=f"{doc.title}\n{text}",
                    material=_materials(doc, text),
                    language=doc.language,
                )
            )
    return out


def parent_child_chunks(
    docs: Sequence[SourceDocument], size: int, overlap: int
) -> list[BenchChunk]:
    out: list[BenchChunk] = []
    for doc in docs:
        for s_index, section in enumerate(split_sections(doc.body)):
            for c_index, child in enumerate(split_text(section.text, size, overlap)):
                out.append(
                    BenchChunk(
                        chunk_id=f"{doc.doc_id}#p{s_index}c{c_index}",
                        doc_id=doc.doc_id,
                        title=doc.title,
                        sections=[section.heading],
                        text=child,
                        embed_text=f"{doc.title} — {section.heading}\n{child}",
                        material=_materials(doc, f"{section.heading}\n{child}"),
                        language=doc.language,
                        parent=f"{doc.doc_id}#p{s_index}",
                    )
                )
    return out


def parent_passages(docs: Sequence[SourceDocument]) -> dict[str, str]:
    """Parent id -> full section text (what parent-child retrieval returns)."""
    return {
        f"{doc.doc_id}#p{i}": f"{doc.title} — {s.heading}\n{s.text}"
        for doc in docs
        for i, s in enumerate(split_sections(doc.body))
    }


def build_chunks(
    docs: Sequence[SourceDocument], name: ChunkingName, size: int, overlap: int
) -> list[BenchChunk]:
    builders = {
        "section": section_chunks,
        "fixed": fixed_chunks,
        "recursive": recursive_chunks,
        "parent_child": parent_child_chunks,
    }
    return builders[name](docs, size, overlap)
