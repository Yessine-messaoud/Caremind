"""Helpers to pass vectors to pgvector without a numpy dependency."""

from collections.abc import Sequence


def to_pgvector(values: Sequence[float]) -> str:
    """Serialize a vector as a pgvector literal, to be used with a `%s::vector` cast."""
    return "[" + ",".join(f"{v:.7g}" for v in values) + "]"
