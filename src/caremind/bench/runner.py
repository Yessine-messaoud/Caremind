"""Run benchmark stages: one traced run per variant, then the stage decision.

Each variant is a normal evaluation run (`eval/runs/<id>/`, retrieval mode) whose
manifest also records the benchmark configuration and the index size. Each stage writes
`eval/bench/<stage>.md` and records its decision in `eval/bench/decisions.json`; the
next stage starts from the configuration decided so far.
"""

import json
import math
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from caremind.bench.chunkers import BenchChunk, build_chunks, parent_passages
from caremind.bench.embedders import DocumentCache, get_bench_embedder
from caremind.bench.pipeline import (
    RERANKER_MODELS,
    BenchConfig,
    BenchRetriever,
    Ranked,
    keys_for,
    tsvector_ranking,
)
from caremind.bench.stages import PRIMARY, STAGE_TITLES, Stage, apply_decision, build_stage
from caremind.config import Settings
from caremind.evaluation.comparison import MetricComparison, compare_results
from caremind.evaluation.dataset import EvalQuestion
from caremind.evaluation.runner import finalize
from caremind.evaluation.summary import RETRIEVAL_MAX_K, QuestionResult, format_value
from caremind.evaluation.tracking import (
    RunManifest,
    RunStore,
    config_hash,
    git_state,
    machine_info,
    make_run_id,
    ollama_digests,
    public_config,
)
from caremind.indexing.embedder import Embedder
from caremind.ingestion.models import SourceDocument
from caremind.retrieval.rerank import CrossEncoderReranker, Reranker

Progress = Callable[[str], None]
WARMUP = "Comment entretenir un vêtement en laine ?"


class StageDecision(BaseModel):
    stage: str
    chosen: str
    simplest: str
    rule: str
    runs: dict[str, str]
    config: dict[str, Any]
    comparisons: dict[str, dict[str, Any]]


class Resources:
    """Models shared across variants (loaded once)."""

    def __init__(self, settings: Settings, cache_dir: Path) -> None:
        self.settings = settings
        self.cache_dir = cache_dir
        self._embedders: dict[str, Embedder] = {}
        self._rerankers: dict[str, Reranker] = {}

    def embedder(self, name: str) -> Embedder:
        if name not in self._embedders:
            self._embedders[name] = get_bench_embedder(name, self.settings)  # type: ignore[arg-type]
        return self._embedders[name]

    def reranker(self, name: str) -> Reranker | None:
        if name == "none":
            return None
        if name not in self._rerankers:
            self._rerankers[name] = CrossEncoderReranker(RERANKER_MODELS[name], device="cpu")
        return self._rerankers[name]


def is_kept(r: Ranked, settings: Settings) -> bool:
    if r.rerank_score is not None:
        return r.rerank_score >= settings.min_rerank_score
    return r.dense_score >= settings.min_score


def index_stats(chunks: Sequence[BenchChunk], dim: int) -> dict[str, float]:
    return {
        "chunks": len(chunks),
        "tokens": sum(c.tokens for c in chunks),
        "vector_mb": round(len(chunks) * dim * 4 / 1e6, 3),
    }


def run_variant(
    variant: str,
    config: BenchConfig,
    questions: Sequence[EvalQuestion],
    dataset_sha256: str,
    docs: Sequence[SourceDocument],
    resources: Resources,
    runs_dir: Path,
    repo: Path,
    say: Progress,
    dataset: str = "dev",
) -> str:
    settings = resources.settings
    chunks = build_chunks(docs, config.chunking, config.chunk_size, config.chunk_overlap)
    embedder = resources.embedder(config.embedding)
    cache = DocumentCache(resources.cache_dir / f"{config.embedding}.jsonl", config.embedding)
    vectors = cache.embed(embedder, [c.embed_text for c in chunks])
    dim = len(vectors[0]) if vectors else 0
    retriever = BenchRetriever(
        config,
        chunks,
        vectors,
        embedder,
        parents=parent_passages(docs),
        reranker=resources.reranker(config.rerank),
        tsvector=lambda q, k: tsvector_ranking(settings.database_url, q, k),
    )

    cfg = {**public_config(settings), "bench": config.model_dump()}
    cfg_hash = config_hash(cfg)
    created = datetime.now(UTC)
    run_id = make_run_id(created, dataset, variant, cfg_hash)
    models: dict[str, dict[str, str | None]] = {
        "embedding": {
            "name": config.embedding,
            "provider": "ollama" if config.embedding == "bge-m3" else "sentence-transformers",
            "digest": ollama_digests(settings.ollama_base_url, [settings.embedding_model]).get(
                settings.embedding_model
            )
            if config.embedding == "bge-m3"
            else None,
        }
    }
    if config.rerank != "none":
        models["reranker"] = {
            "name": RERANKER_MODELS[config.rerank],
            "provider": "sentence-transformers",
            "digest": None,
        }
    store = RunStore(runs_dir, run_id)
    manifest = RunManifest(
        run_id=run_id,
        created_at=created.isoformat(timespec="seconds"),
        dataset=dataset,
        dataset_sha256=dataset_sha256,
        n_questions=len(questions),
        mode="retrieval",
        variant=variant,
        repeats=1,
        seed=42,
        git=git_state(repo),
        config={**cfg, "index": index_stats(chunks, dim)},
        config_sha256=cfg_hash,
        models=models,
        machine=machine_info(),
        command=["bench_retrieval.py", variant],
    )
    store.write_manifest(manifest)

    retriever.search(WARMUP, 1)  # loads models; not measured
    k = max(RETRIEVAL_MAX_K, settings.top_k)
    for q in questions:
        start = time.perf_counter()
        ranked, timings = retriever.search(q.question, k)
        latency = (time.perf_counter() - start) * 1000
        kept = [r for r in ranked if is_kept(r, settings)]
        expected = [s.key for s in q.expected_sources]
        store.append(
            QuestionResult(
                id=q.id,
                category=q.category,
                language=q.language,
                variant=variant,
                mode="retrieval",
                should_refuse=q.should_refuse,
                refused=not any(is_kept(r, settings) for r in ranked[: settings.top_k]),
                expected_route=q.expected_route,
                expected_service_type=q.expected_service_type,
                retrieved=keys_for(kept, expected),
                retrieved_scores=[round(r.score, 4) for r in kept],
                expected=expected,
                latency_ms=latency,
                step_latency_ms=timings,
            )
        )
    finalize(store, manifest, settings)
    summary = json.loads((store.dir / "summary.json").read_text(encoding="utf-8"))
    primary = summary["metrics"][PRIMARY]["value"]
    say(f"  {variant:<22} nDCG@5={primary:.3f}  chunks={len(chunks)}  -> {run_id}")
    return run_id


def _load(runs_dir: Path, run_id: str) -> tuple[list[QuestionResult], dict[str, Any], RunManifest]:
    store = RunStore(runs_dir, run_id)
    results = [QuestionResult.model_validate(r) for r in store.read_rows()]
    summary = json.loads((store.dir / "summary.json").read_text(encoding="utf-8"))
    return results, summary["metrics"], store.read_manifest()


def decide(stage: Stage, runs: dict[str, str], runs_dir: Path, top_k: int) -> StageDecision:
    loaded = {name: _load(runs_dir, run_id) for name, run_id in runs.items()}
    primary = {name: m[PRIMARY]["value"] for name, (_, m, _) in loaded.items()}
    comparisons: dict[str, MetricComparison] = {}
    base_results = loaded[stage.simplest][0]
    for name, (results, _, _) in loaded.items():
        if name == stage.simplest:
            continue
        for c in compare_results(base_results, results, "retrieval", top_k):
            if c.name == PRIMARY:
                comparisons[name] = c
    if stage.choose_among:
        chosen = max(stage.choose_among, key=lambda n: primary[n])
        rule = (
            f"choose the lexical method of the best hybrid by {PRIMARY} "
            f"({', '.join(stage.choose_among)}); fusion itself is decided in B4"
        )
    else:
        best = max(primary, key=lambda n: (primary[n], n == stage.simplest))
        better = (
            best != stage.simplest and comparisons[best].significant and comparisons[best].diff > 0
        )
        chosen = best if better else stage.simplest
        rule = (
            f"best by {PRIMARY} replaces '{stage.simplest}' only if the paired 95 % CI "
            "of the difference excludes 0"
        )
    return StageDecision(
        stage=stage.name,
        chosen=chosen,
        simplest=stage.simplest,
        rule=rule,
        runs=runs,
        config=stage.variants[chosen].model_dump(),
        comparisons={n: c.model_dump() for n, c in comparisons.items()},
    )


def _signed_pts(c: dict[str, Any]) -> str:
    if c["low"] is None or (isinstance(c["low"], float) and math.isnan(c["low"])):
        return "–"
    return f"{c['diff']:+.3f} [{c['low']:+.3f}, {c['high']:+.3f}]"


def stage_markdown(stage: Stage, decision: StageDecision, runs_dir: Path) -> str:
    lines = [
        f"# {stage.name.upper()} — {STAGE_TITLES[stage.name]}",
        "",
        f"Dataset `dev` (80 questions; ranking metrics on the {{n}} answerable ones). "
        f"Rule: {decision.rule}. **Chosen: `{decision.chosen}`.**",
        "",
        "| Variant | Hit@1 | Hit@5 | Hit@10 | MRR@10 | nDCG@5 [95 % CI] | Recall@5 "
        f"| Δ nDCG@5 vs `{stage.simplest}` [95 % CI] | Chunks | Vectors | p50 | p95 | Run |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    n, dataset, total = 0, "?", 0
    for name, run_id in decision.runs.items():
        _, m, manifest = _load(runs_dir, run_id)
        n = m["hit_at_5"]["n"]
        dataset, total = manifest.dataset, manifest.n_questions
        index = manifest.config.get("index", {})
        nd = m[PRIMARY]
        ci = f"{nd['value']:.3f} [{nd['low']:.3f}, {nd['high']:.3f}]"
        comp = decision.comparisons.get(name)
        delta = (
            "—"
            if comp is None
            else _signed_pts(comp) + (" **sig.**" if comp["significant"] else "")
        )
        mark = " ✅" if name == decision.chosen else ""
        lines.append(
            f"| `{name}`{mark} | {format_value(m['hit_at_1']['value'], 'pct')} "
            f"| {format_value(m['hit_at_5']['value'], 'pct')} "
            f"| {format_value(m['hit_at_10']['value'], 'pct')} | {m['mrr']['value']:.3f} | {ci} "
            f"| {format_value(m['recall_at_5']['value'], 'pct')} | {delta} "
            f"| {index.get('chunks', '?')} | {index.get('vector_mb', '?')} MB "
            f"| {format_value(m['latency_p50_ms']['value'], 'ms')} "
            f"| {format_value(m['latency_p95_ms']['value'], 'ms')} | `{run_id}` |"
        )
    lines[2] = (
        lines[2].replace("{n}", str(n)).replace("{dataset}", dataset).replace("{total}", str(total))
    )
    return "\n".join(lines) + "\n"


def read_decisions(path: Path) -> dict[str, StageDecision]:
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {k: StageDecision.model_validate(v) for k, v in raw.items()}


def write_decisions(path: Path, decisions: dict[str, StageDecision]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {k: v.model_dump() for k, v in sorted(decisions.items())}, indent=2, ensure_ascii=False
        )
        + "\n",
        encoding="utf-8",
    )


def base_config(
    decisions: dict[str, StageDecision], stages: Sequence[str], upto: str
) -> BenchConfig:
    """Production defaults, updated by the decisions of the stages before `upto`."""
    base = BenchConfig()
    for name in stages:
        if name == upto:
            break
        if name in decisions:
            stage = build_stage(name, base)
            base = apply_decision(base, stage, decisions[name].chosen)
    return base
