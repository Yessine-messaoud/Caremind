"""Section-based chunking with a size-based fallback for long sections."""

import re

from caremind.ingestion.markdown import split_sections
from caremind.ingestion.models import Chunk, SourceDocument
from caremind.ingestion.vocabulary import detect_garment_types, detect_materials
from caremind.text import estimate_tokens

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;:])\s+")


def _units(text: str, max_tokens: int) -> list[str]:
    """Split text into lines, and over-long lines into sentences, then words."""
    units: list[str] = []
    for line in (ln for ln in text.splitlines() if ln.strip()):
        if estimate_tokens(line) <= max_tokens:
            units.append(line)
            continue
        for sentence in _SENTENCE_SPLIT_RE.split(line):
            if estimate_tokens(sentence) <= max_tokens:
                units.append(sentence)
            else:
                units.extend(_split_words(sentence, max_tokens))
    return units


def _split_words(text: str, max_tokens: int) -> list[str]:
    words = text.split()
    per_piece = max(1, int(max_tokens / 1.5))
    return [" ".join(words[i : i + per_piece]) for i in range(0, len(words), per_piece)]


def _tail(units: list[str], overlap_tokens: int) -> list[str]:
    """Trailing units totalling at most `overlap_tokens` (or the end of the last one)."""
    tail: list[str] = []
    total = 0
    for unit in reversed(units):
        cost = estimate_tokens(unit)
        if total + cost > overlap_tokens:
            break
        tail.insert(0, unit)
        total += cost
    if not tail and units and overlap_tokens > 0:
        words = units[-1].split()
        tail = [" ".join(words[-max(1, int(overlap_tokens / 1.5)) :])]
    return tail


def split_text(text: str, max_tokens: int = 500, overlap_tokens: int = 50) -> list[str]:
    """Return `text` unchanged if it fits, else pieces of <= ~max_tokens with overlap."""
    if overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must be smaller than max_tokens")
    if estimate_tokens(text) <= max_tokens:
        return [text.strip()]
    pieces: list[str] = []
    current: list[str] = []
    for unit in _units(text, max_tokens - overlap_tokens):
        candidate = [*current, unit]
        if current and estimate_tokens("\n".join(candidate)) > max_tokens:
            pieces.append("\n".join(current))
            current = [*_tail(current, overlap_tokens), unit]
        else:
            current = candidate
    if current:
        pieces.append("\n".join(current))
    return pieces


def chunk_document(
    doc: SourceDocument, max_tokens: int = 500, overlap_tokens: int = 50
) -> list[Chunk]:
    """Chunk a document by markdown section, splitting only over-long sections.

    Materials come from the document when declared (avoids tagging a wool sheet as
    cotton because it mentions cotton); otherwise they are detected in the chunk text.
    Garment types are the union of document-level and detected ones.
    """
    chunks: list[Chunk] = []
    for section in split_sections(doc.body):
        for piece in split_text(section.text, max_tokens, overlap_tokens):
            scope = f"{section.heading}\n{piece}"
            materials = doc.material or detect_materials(scope)
            garments = list(dict.fromkeys([*doc.garment_type, *detect_garment_types(scope)]))
            index = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#{index}",
                    doc_id=doc.doc_id,
                    chunk_index=index,
                    title=doc.title,
                    section=section.heading,
                    content=piece,
                    language=doc.language,
                    collected_at=doc.collected_at,
                    source_url=doc.source_url,
                    source_file=doc.source_file,
                    brand=doc.brand,
                    material=materials,
                    garment_type=garments,
                    token_count=estimate_tokens(piece),
                )
            )
    return chunks
