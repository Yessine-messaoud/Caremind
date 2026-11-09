import pytest

from caremind.config import Settings
from caremind.retrieval.factory import VARIANTS, is_relevant, settings_for_variant
from caremind.retrieval.fusion import rrf_fuse
from caremind.retrieval.hybrid import fuse_rankings
from caremind.retrieval.rerank import apply_rerank_scores
from tests.conftest import make_chunk


def test_rrf_scores_and_order() -> None:
    fused = rrf_fuse([["a", "b", "c"], ["b", "d"]], k=60)
    ids = [doc_id for doc_id, _ in fused]
    assert ids == ["b", "a", "d", "c"]
    scores = dict(fused)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["a"] == pytest.approx(1 / 61)


def test_rrf_ties_keep_first_appearance() -> None:
    assert [d for d, _ in rrf_fuse([["x"], ["y"]])] == ["x", "y"]


def test_rrf_empty() -> None:
    assert rrf_fuse([]) == []
    assert rrf_fuse([[], []]) == []


def test_fuse_rankings_promotes_chunks_found_by_both() -> None:
    dense = [make_chunk(1), make_chunk(2), make_chunk(3)]
    lexical = [make_chunk(3), make_chunk(4)]
    fused = fuse_rankings(dense, lexical, rrf_k=60)
    assert [c.chunk_id for c in fused] == ["doc#3", "doc#1", "doc#2", "doc#4"]
    assert fused[0].score == pytest.approx(1 / 63 + 1 / 61)


def test_apply_rerank_scores_sorts_and_records() -> None:
    reranked = apply_rerank_scores([make_chunk(1), make_chunk(2)], [0.1, 0.8])
    assert [c.chunk_id for c in reranked] == ["doc#2", "doc#1"]
    assert reranked[0].rerank_score == 0.8


def test_relevance_gate_prefers_rerank_then_dense_score() -> None:
    settings = Settings(_env_file=None, min_score=0.4, min_rerank_score=0.1)
    assert is_relevant(make_chunk(score=0.01, dense_score=0.6), settings)
    assert not is_relevant(make_chunk(score=0.9, dense_score=0.2), settings)
    assert not is_relevant(make_chunk(dense_score=0.9, rerank_score=0.05), settings)
    assert is_relevant(make_chunk(dense_score=0.1, rerank_score=0.5), settings)


def test_variants() -> None:
    base = Settings(_env_file=None)
    dense = settings_for_variant(base, "dense")
    assert (dense.use_lexical, dense.use_rerank, dense.use_filters) == (False, False, False)
    full = settings_for_variant(base, "hybrid_rerank_filters")
    assert (full.use_lexical, full.use_rerank, full.use_filters) == (True, True, True)
    assert list(VARIANTS) == [
        "dense",
        "dense_filters",
        "hybrid",
        "hybrid_rerank",
        "hybrid_rerank_filters",
    ]
    with pytest.raises(ValueError, match="Unknown variant"):
        settings_for_variant(base, "nope")


def test_rrf_weights() -> None:
    fused = dict(rrf_fuse([["a"], ["b"]], k=60, weights=[1.0, 0.5]))
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(0.5 / 61)
    with pytest.raises(ValueError, match="one weight"):
        rrf_fuse([["a"]], weights=[1.0, 2.0])


def test_low_lexical_weight_keeps_dense_order() -> None:
    dense = [make_chunk(1), make_chunk(2)]
    lexical = [make_chunk(2), make_chunk(3)]
    fused = fuse_rankings(dense, lexical, rrf_k=60, lexical_weight=0.0)
    assert [c.chunk_id for c in fused][:2] == ["doc#1", "doc#2"]
