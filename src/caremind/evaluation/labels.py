"""Metrics for care label reading (vision): materials, percentages and symbols."""

import json
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from caremind.evaluation.metrics import percentile
from caremind.vision.labels import FibreShare, LabelReading


class LabelCase(BaseModel):
    id: str
    image: str  # path relative to the cases file
    synthetic: bool = False
    composition: list[FibreShare]
    symbols: list[str]


class LabelResult(BaseModel):
    id: str
    expected_materials: list[str]
    read_materials: list[str]
    percent_matches: int
    expected_symbols: list[str]
    read_symbols: list[str]
    unknown_materials: list[str] = Field(default_factory=list)
    unknown_symbols: list[str] = Field(default_factory=list)
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    error: str | None = None


class LabelSummary(BaseModel):
    model: str
    n: int
    material_precision: float
    material_recall: float
    percent_accuracy: float
    symbol_precision: float
    symbol_recall: float
    symbols_exact: float
    labels_exact: float
    latency_p50_ms: float
    latency_p95_ms: float


def load_label_cases(path: Path) -> list[LabelCase]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [LabelCase.model_validate_json(line) for line in lines if line.strip()]


def score_label(
    case: LabelCase,
    reading: LabelReading,
    latency_ms: float,
    input_tokens: int = 0,
    output_tokens: int = 0,
) -> LabelResult:
    read_percent = {f.material: f.percent for f in reading.composition}
    matches = sum(
        1
        for f in case.composition
        if f.percent is not None
        and read_percent.get(f.material) is not None
        and abs((read_percent[f.material] or 0.0) - f.percent) < 0.5
    )
    return LabelResult(
        id=case.id,
        expected_materials=[f.material for f in case.composition],
        read_materials=reading.materials,
        percent_matches=matches,
        expected_symbols=case.symbols,
        read_symbols=reading.symbols,
        unknown_materials=reading.unknown_materials,
        unknown_symbols=reading.unknown_symbols,
        latency_ms=latency_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


def _ratio(num: int, den: int) -> float:
    return num / den if den else 0.0


def summarize_labels(model: str, results: Sequence[LabelResult]) -> LabelSummary:
    """Micro-averaged precision/recall over all materials and symbols of the set."""

    def overlap(a: list[str], b: list[str]) -> int:
        return len(set(a) & set(b))

    mat_tp = sum(overlap(r.read_materials, r.expected_materials) for r in results)
    sym_tp = sum(overlap(r.read_symbols, r.expected_symbols) for r in results)
    symbols_exact = [set(r.read_symbols) == set(r.expected_symbols) for r in results]
    labels_exact = [
        ok
        and set(r.read_materials) == set(r.expected_materials)
        and r.percent_matches == len(r.expected_materials)
        for ok, r in zip(symbols_exact, results, strict=True)
    ]
    latencies = [r.latency_ms for r in results]
    return LabelSummary(
        model=model,
        n=len(results),
        material_precision=_ratio(mat_tp, sum(len(set(r.read_materials)) for r in results)),
        material_recall=_ratio(mat_tp, sum(len(set(r.expected_materials)) for r in results)),
        percent_accuracy=_ratio(
            sum(r.percent_matches for r in results),
            sum(len(r.expected_materials) for r in results),
        ),
        symbol_precision=_ratio(sym_tp, sum(len(set(r.read_symbols)) for r in results)),
        symbol_recall=_ratio(sym_tp, sum(len(set(r.expected_symbols)) for r in results)),
        symbols_exact=_ratio(sum(symbols_exact), len(results)),
        labels_exact=_ratio(sum(labels_exact), len(results)),
        latency_p50_ms=percentile(latencies, 50) if latencies else 0.0,
        latency_p95_ms=percentile(latencies, 95) if latencies else 0.0,
    )


def label_summary_table(summaries: Sequence[LabelSummary]) -> str:
    header = (
        "| Model | Labels | Material P | Material R | % exact | Symbol P | Symbol R "
        "| Symbols all right | Label fully right | p50 | p95 |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|"
    )
    rows = [
        f"| `{s.model}` | {s.n} | {s.material_precision:.1%} | {s.material_recall:.1%} "
        f"| {s.percent_accuracy:.1%} | {s.symbol_precision:.1%} | {s.symbol_recall:.1%} "
        f"| {s.symbols_exact:.1%} | {s.labels_exact:.1%} "
        f"| {s.latency_p50_ms / 1000:.1f} s | {s.latency_p95_ms / 1000:.1f} s |"
        for s in summaries
    ]
    return "\n".join([header, *rows])


def write_label_results(
    out_dir: Path, summary: LabelSummary, results: Sequence[LabelResult]
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "labels_" + summary.model.replace(":", "_").replace("/", "_")
    with (out_dir / f"{stem}.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r.model_dump(), ensure_ascii=False) + "\n")
    md = out_dir / f"{stem}.md"
    md.write_text(
        f"# Label reading — `{summary.model}`\n\n{label_summary_table([summary])}\n",
        encoding="utf-8",
    )
    return md
