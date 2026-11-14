from datetime import UTC, datetime
from pathlib import Path

import pytest

from caremind.bench.bm25 import BM25, tokenize
from caremind.bench.chunkers import (
    BenchChunk,
    build_chunks,
    parent_passages,
)
from caremind.bench.embedders import DocumentCache
from caremind.bench.pipeline import BenchConfig, BenchRetriever, Ranked, keys_for
from caremind.bench.runner import base_config, decide, index_stats
from caremind.bench.stages import STAGES, apply_decision, build_stage
from caremind.config import Settings
from caremind.ingestion.chunking import chunk_document
from caremind.ingestion.models import SourceDocument
from caremind.ingestion.run import load_documents
from tests.conftest import FakeEmbedder

ROOT = Path(__file__).resolve().parents[1]
DOCS = load_documents(ROOT / "data")
WOOL = next(d for d in DOCS if d.doc_id == "material-wool")


def _doc(doc_id: str, body: str, material: list[str]) -> SourceDocument:
    return SourceDocument(
        doc_id=doc_id,
        title=doc_id.title(),
        body=body,
        language="fr",
        collected_at=datetime(2026, 11, 6, tzinfo=UTC),
        source_file=f"{doc_id}.md",
        material=material,
    )


def test_section_chunks_match_production() -> None:
    bench = build_chunks([WOOL], "section", 500, 50)
    prod = chunk_document(WOOL, 500, 50)
    assert [c.chunk_id for c in bench] == [c.chunk_id for c in prod]
    assert [c.embed_text for c in bench] == [c.embedding_text() for c in prod]


@pytest.mark.parametrize(("name", "size"), [("fixed", 256), ("fixed", 512), ("recursive", 300)])
def test_size_based_chunks_cover_the_document(name: str, size: int) -> None:
    chunks = build_chunks([WOOL], name, size, 50)  # type: ignore[arg-type]
    assert len(chunks) > 1
    assert all(c.tokens <= size * 1.25 for c in chunks)
    covered = {s for c in chunks for s in c.sections}
    assert covered == {s.section for s in chunk_document(WOOL)}
    assert any(len(c.sections) > 1 for c in chunks)  # they cross section boundaries


def test_parent_child_chunks_point_to_their_section() -> None:
    chunks = build_chunks([WOOL], "parent_child", 128, 20)
    parents = parent_passages([WOOL])
    assert len(chunks) > len(chunk_document(WOOL))
    assert all(c.parent in parents for c in chunks)
    assert all(len(c.sections) == 1 for c in chunks)


def test_bm25_weights_rare_terms() -> None:
    assert tokenize("Les pulls en laine") == ["pull", "laine"]
    bm25 = BM25(["laver laine pull", "laver coton", "laver soie", "laver lin"])
    scores = bm25.scores("laver laine")
    assert scores[0] > scores[1] > 0
    assert bm25.rank("cuir") == []
    assert bm25.idf["laine"] > bm25.idf["laver"]


def _chunk(chunk_id: str, text: str, sections: list[str], material: list[str]) -> BenchChunk:
    return BenchChunk(
        chunk_id=chunk_id,
        doc_id=chunk_id.split("#")[0],
        title="T",
        sections=sections,
        text=text,
        embed_text=text,
        material=material,
        language="fr",
    )


CHUNKS = [
    _chunk("wool#0", "laver la laine à froid", ["Lavage"], ["wool"]),
    _chunk("silk#0", "laver la soie à froid", ["Lavage"], ["silk"]),
    _chunk("sym#0", "symbole bassine lavage", ["Lavage"], []),
]


def _retriever(config: BenchConfig, chunks: list[BenchChunk] = CHUNKS) -> BenchRetriever:
    embedder = FakeEmbedder(dim=64)
    vectors = embedder.embed_documents([c.embed_text for c in chunks])
    return BenchRetriever(config, chunks, vectors, embedder, parents={"wool#p0": "parent text"})


def test_filters_keep_material_and_generic_chunks_with_fallback() -> None:
    ranked, timings = _retriever(BenchConfig(filters="filters")).search("laver la soie", 5)
    assert [r.chunk.chunk_id for r in ranked] == ["silk#0", "sym#0"]
    assert "embed_ms" in timings
    unfiltered, _ = _retriever(BenchConfig(filters="none")).search("laver la soie", 5)
    assert len(unfiltered) == 3
    # filters_min3: only 2 chunks pass, so the filter is dropped
    relaxed, _ = _retriever(BenchConfig(filters="filters_min3")).search("laver la soie", 5)
    assert len(relaxed) == 3


def test_hybrid_and_lexical_shapes() -> None:
    config = BenchConfig(shape="hybrid", lexical="bm25", filters="none")
    ranked, _ = _retriever(config).search("bassine", 5)
    assert ranked[0].chunk.chunk_id == "sym#0"
    lexical, _ = _retriever(config.with_(shape="lexical")).search("bassine", 5)
    assert [r.chunk.chunk_id for r in lexical] == ["sym#0"]
    with pytest.raises(ValueError, match="tsvector"):
        _retriever(BenchConfig(chunking="fixed", lexical="tsvector"))


def test_parent_child_collapses_children() -> None:
    children = [
        _chunk("wool#p0c0", "laver la laine", ["Lavage"], ["wool"]),
        _chunk("wool#p0c1", "laine à froid", ["Lavage"], ["wool"]),
    ]
    children = [c.model_copy(update={"parent": "wool#p0"}) for c in children]
    ranked, _ = _retriever(BenchConfig(chunking="parent_child", filters="none"), children).search(
        "laver la laine", 5
    )
    assert len(ranked) == 1
    assert ranked[0].chunk.text == "parent text"


def test_keys_for_multi_section_chunks() -> None:
    def ranked(sections: list[str]) -> Ranked:
        return Ranked(chunk=_chunk("d#0", "x", sections, []), score=1.0, dense_score=1.0)

    expected = [("d", "Lavage"), ("d", "Séchage")]
    keys = keys_for(
        [ranked(["Intro", "Lavage"]), ranked(["Lavage", "Séchage"]), ranked(["Stockage"])],
        expected,
    )
    assert keys == [("d", "Lavage"), ("d", "Séchage"), ("d", "Stockage")]


def test_document_cache(tmp_path: Path) -> None:
    cache = DocumentCache(tmp_path / "c.jsonl", "fake")
    embedder = FakeEmbedder(dim=8)
    first = cache.embed(embedder, ["a b", "c"])
    again = DocumentCache(tmp_path / "c.jsonl", "fake").embed(embedder, ["c", "a b"])
    assert again == [first[1], first[0]]
    assert index_stats(CHUNKS, 1024)["chunks"] == 3


def test_stages_chain_decisions() -> None:
    base = BenchConfig()
    assert base.chunking == "section"
    assert base.filters == "filters"  # production defaults
    for name in STAGES:
        stage = build_stage(name, base)
        assert stage.simplest in stage.variants
    b3 = build_stage("b3", base)
    assert "hybrid_tsvector" in b3.variants
    b3_fixed = build_stage("b3", base.with_(chunking="fixed", chunk_size=256))
    assert "hybrid_tsvector" not in b3_fixed.variants
    b4 = build_stage("b4", base.with_(lexical="bm25"))
    assert len(b4.variants) == 10
    after = apply_decision(base, b4, "rrf_k30_w0.7")
    assert (after.shape, after.lexical, after.rrf_k, after.dense_weight) == (
        "hybrid",
        "bm25",
        30,
        0.7,
    )
    assert base_config({}, STAGES, "b3") == base


def test_decide_keeps_simplest_unless_significant(tmp_path: Path) -> None:
    from caremind.evaluation.runner import finalize
    from caremind.evaluation.summary import QuestionResult
    from caremind.evaluation.tracking import GitState, RunManifest, RunStore

    settings = Settings(_env_file=None)

    def make_run(run_id: str, hits: list[bool]) -> str:
        store = RunStore(tmp_path, run_id)
        manifest = RunManifest(
            run_id=run_id,
            created_at="2026-11-14T00:00:00+00:00",
            dataset="dev",
            dataset_sha256="0" * 64,
            n_questions=len(hits),
            mode="retrieval",
            variant=run_id,
            repeats=1,
            seed=42,
            git=GitState(commit=None, dirty=None),
            config={"index": {"chunks": 1, "vector_mb": 0.1}},
            config_sha256="0" * 64,
            models={},
            machine={},
            command=[],
        )
        store.write_manifest(manifest)
        for i, hit in enumerate(hits):
            store.append(
                QuestionResult(
                    id=f"q{i}",
                    category="care",
                    variant=run_id,
                    mode="retrieval",
                    should_refuse=False,
                    refused=False,
                    expected_route="care",
                    retrieved=[("a", "s")] if hit else [("b", "s")],
                    expected=[("a", "s")],
                    latency_ms=1.0,
                )
            )
        finalize(store, manifest, settings)
        return run_id

    stage = build_stage("b5", BenchConfig())
    runs = {
        "none": make_run("none", [True] * 20 + [False] * 20),
        "bge-reranker-base": make_run("base", [True] * 21 + [False] * 19),  # +1: noise
        "bge-reranker-v2-m3": make_run("v2", [True] * 38 + [False] * 2),  # clearly better
    }
    decision = decide(stage, runs, tmp_path, top_k=5)
    assert decision.chosen == "bge-reranker-v2-m3"
    assert decision.comparisons["bge-reranker-v2-m3"]["significant"]

    noisy = {k: v for k, v in runs.items() if k != "bge-reranker-v2-m3"}
    stage_small = build_stage("b5", BenchConfig())
    stage_small.variants.pop("bge-reranker-v2-m3")
    assert decide(stage_small, noisy, tmp_path, top_k=5).chosen == "none"
