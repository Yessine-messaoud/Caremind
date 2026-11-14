"""The R2 stages (B1-B6): variants to compare and the decision rule.

Decision rule (same for every stage): the primary metric is nDCG@5 on dev. The best
variant replaces the stage's simplest option only if the paired bootstrap CI of the
difference excludes 0; otherwise the simplest option is kept.

B3 is a choice of *which* lexical method to carry into B4 (the better hybrid); whether
to fuse at all is decided in B4 against dense-only.
"""

from collections.abc import Callable
from dataclasses import dataclass

from caremind.bench.pipeline import BenchConfig

STAGES = ("b1", "b2", "b3", "b4", "b5", "b6")
PRIMARY = "ndcg_at_5"
STAGE_TITLES = {
    "b1": "Chunking",
    "b2": "Embeddings",
    "b3": "Lexical retrieval",
    "b4": "Fusion (RRF)",
    "b5": "Reranking",
    "b6": "Metadata filters",
}


@dataclass(frozen=True)
class Stage:
    name: str
    variants: dict[str, BenchConfig]
    simplest: str
    # Settings this stage decides (copied from the chosen variant into the next base).
    decides: tuple[str, ...]
    # B3 only: choose among these variants without a significance test.
    choose_among: tuple[str, ...] = ()


def _b1(base: BenchConfig) -> Stage:
    return Stage(
        "b1",
        {
            "section": base.with_(chunking="section", chunk_size=500, chunk_overlap=50),
            "fixed256": base.with_(chunking="fixed", chunk_size=256, chunk_overlap=50),
            "fixed512": base.with_(chunking="fixed", chunk_size=512, chunk_overlap=50),
            "recursive300": base.with_(chunking="recursive", chunk_size=300, chunk_overlap=50),
            "parent_child128": base.with_(
                chunking="parent_child", chunk_size=128, chunk_overlap=20
            ),
        },
        simplest="section",
        decides=("chunking", "chunk_size", "chunk_overlap"),
    )


def _b2(base: BenchConfig) -> Stage:
    return Stage(
        "b2",
        {name: base.with_(embedding=name) for name in ("bge-m3", "e5-base", "e5-large", "minilm")},
        simplest="bge-m3",
        decides=("embedding",),
    )


def _b3(base: BenchConfig) -> Stage:
    dense = base.with_(shape="dense", lexical="none")
    variants = {
        "dense": dense,
        "bm25_only": dense.with_(shape="lexical", lexical="bm25"),
        "hybrid_bm25": dense.with_(shape="hybrid", lexical="bm25", rrf_k=60, dense_weight=0.5),
    }
    hybrids: tuple[str, ...] = ("hybrid_bm25",)
    if base.chunking == "section":  # tsvector exists only for the production chunks
        variants["tsvector_only"] = dense.with_(shape="lexical", lexical="tsvector")
        variants["hybrid_tsvector"] = dense.with_(
            shape="hybrid", lexical="tsvector", rrf_k=60, dense_weight=0.5
        )
        hybrids = ("hybrid_tsvector", "hybrid_bm25")
    return Stage("b3", variants, simplest="dense", decides=("lexical",), choose_among=hybrids)


def _b4(base: BenchConfig) -> Stage:
    lexical = base.lexical if base.lexical != "none" else "bm25"
    variants = {"dense": base.with_(shape="dense")}
    for k in (10, 30, 60):
        for w in (0.5, 0.7, 0.9):
            variants[f"rrf_k{k}_w{w}"] = base.with_(
                shape="hybrid", lexical=lexical, rrf_k=k, dense_weight=w
            )
    return Stage(
        "b4", variants, simplest="dense", decides=("shape", "lexical", "rrf_k", "dense_weight")
    )


def _b5(base: BenchConfig) -> Stage:
    return Stage(
        "b5",
        {
            name: base.with_(rerank=name)
            for name in ("none", "bge-reranker-base", "bge-reranker-v2-m3")
        },
        simplest="none",
        decides=("rerank",),
    )


def _b6(base: BenchConfig) -> Stage:
    return Stage(
        "b6",
        {name: base.with_(filters=name) for name in ("none", "filters", "filters_min3")},
        simplest="none",
        decides=("filters",),
    )


BUILDERS: dict[str, Callable[[BenchConfig], Stage]] = {
    "b1": _b1,
    "b2": _b2,
    "b3": _b3,
    "b4": _b4,
    "b5": _b5,
    "b6": _b6,
}


def build_stage(name: str, base: BenchConfig) -> Stage:
    return BUILDERS[name](base)


def apply_decision(base: BenchConfig, stage: Stage, chosen: str) -> BenchConfig:
    chosen_config = stage.variants[chosen]
    return base.with_(**{field: getattr(chosen_config, field) for field in stage.decides})
