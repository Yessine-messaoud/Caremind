"""Generate the benchmark figures from the recorded runs (never edited by hand).

    uv run python eval/make_figures.py            # -> docs/figures/*.png

R2 figures (from eval/bench/decisions.json and the runs it points to):
- F1_hit_at_k_<stage>.png  Hit@k for k = 1..10, one line per variant
- F2_mrr_ndcg_<stage>.png  MRR@10 and nDCG@5 per variant, with 95 % CI error bars
- F3_rrf_heatmap.png       B4 grid: RRF k x dense weight -> nDCG@5
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "eval" / "runs"
BENCH = ROOT / "eval" / "bench"
OUT = ROOT / "docs" / "figures"

# Reference categorical order (validated light-mode steps), fixed order, never cycled.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"
TITLES = {
    "b1": "B1 Chunking",
    "b2": "B2 Embeddings",
    "b3": "B3 Lexical retrieval",
    "b4": "B4 Fusion (RRF)",
    "b5": "B5 Reranking",
    "b6": "B6 Metadata filters",
}

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_2,
        "axes.titlecolor": TEXT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "grid.color": GRID,
        "font.size": 10,
        "legend.frameon": False,
    }
)


def metrics(run_id: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((RUNS / run_id / "summary.json").read_text(encoding="utf-8"))
    result: dict[str, Any] = data["metrics"]
    return result


def caption(fig: Any, n: int, runs: list[str]) -> None:
    dates = sorted(r[:8] for r in runs)
    fig.text(
        0.01,
        0.01,
        f"dev set, n = {n} answerable questions · runs {dates[0]}–{dates[-1]} · "
        f"generated {datetime.now(UTC):%Y-%m-%d} by eval/make_figures.py",
        fontsize=8,
        color=TEXT_2,
    )


def f1_hit_at_k(stage: str, runs: dict[str, str], chosen: str) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ks = list(range(1, 11))
    n = 0
    direct_labels = len(runs) <= 4
    for i, (name, run_id) in enumerate(runs.items()):
        m = metrics(run_id)
        n = m["hit_at_1"]["n"]
        ys = [m[f"hit_at_{k}"]["value"] * 100 for k in ks]
        width = 2.6 if name == chosen else 2.0
        ax.plot(ks, ys, color=SERIES[i], lw=width, marker="o", ms=5, label=name)
        if direct_labels:
            ax.annotate(
                name,
                (ks[-1], ys[-1]),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                color=TEXT,
            )
    ax.set_xticks(ks)
    ax.set_xlabel("k (number of retrieved sections)")
    ax.set_ylabel("Hit@k (%)")
    ax.set_ylim(top=100)
    ax.grid(axis="y")
    ax.set_title(f"{TITLES[stage]} — Hit@k (chosen: {chosen})", loc="left")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 0.92 if direct_labels else 1, 1))
    caption(fig, n, list(runs.values()))
    fig.savefig(OUT / f"F1_hit_at_k_{stage}.png", dpi=150)
    plt.close(fig)


def f2_mrr_ndcg(stage: str, runs: dict[str, str], chosen: str) -> None:
    names = list(runs)
    fig, ax = plt.subplots(figsize=(max(6.5, 1.1 * len(names) + 2), 4.5))
    width = 0.38
    n = 0
    for j, (metric, label) in enumerate((("mrr", "MRR@10"), ("ndcg_at_5", "nDCG@5"))):
        xs, ys, lows, highs = [], [], [], []
        for i, name in enumerate(names):
            m = metrics(runs[name])[metric]
            n = m["n"]
            xs.append(i + (j - 0.5) * (width + 0.02))
            ys.append(m["value"])
            lows.append(m["value"] - m["low"])
            highs.append(m["high"] - m["value"])
        ax.bar(xs, ys, width=width, color=SERIES[j], label=label, edgecolor=SURFACE, linewidth=2)
        ax.errorbar(
            xs, ys, yerr=[lows, highs], fmt="none", ecolor=TEXT_2, elinewidth=1.2, capsize=3
        )
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(
        [f"{n_}{' ✓' if n_ == chosen else ''}" for n_ in names], rotation=20, ha="right"
    )
    ax.set_ylabel("Score (0–1)")
    ax.set_ylim(0, 1)
    ax.grid(axis="y")
    ax.set_title(f"{TITLES[stage]} — MRR and nDCG@5 with 95 % CI (✓ chosen)", loc="left")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    caption(fig, n, list(runs.values()))
    fig.savefig(OUT / f"F2_mrr_ndcg_{stage}.png", dpi=150)
    plt.close(fig)


def f3_rrf_heatmap(runs: dict[str, str], chosen: str) -> None:
    ks, weights = [10, 30, 60], [0.5, 0.7, 0.9]
    grid = [[metrics(runs[f"rrf_k{k}_w{w}"])["ndcg_at_5"]["value"] for w in weights] for k in ks]
    dense = metrics(runs["dense"])["ndcg_at_5"]["value"]
    n = metrics(runs["dense"])["ndcg_at_5"]["n"]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    image = ax.imshow(grid, cmap="Blues", aspect="auto")
    lo, hi = min(min(r) for r in grid), max(max(r) for r in grid)
    for r, k in enumerate(ks):
        for c, w in enumerate(weights):
            value = grid[r][c]
            dark = (value - lo) / ((hi - lo) or 1) > 0.6
            mark = " ✓" if chosen == f"rrf_k{k}_w{w}" else ""
            ax.text(
                c,
                r,
                f"{value:.3f}{mark}",
                ha="center",
                va="center",
                color=SURFACE if dark else TEXT,
                fontsize=10,
            )
    ax.set_xticks(range(len(weights)), [f"{w:.1f}" for w in weights])
    ax.set_yticks(range(len(ks)), [str(k) for k in ks])
    ax.set_xlabel("Dense weight in RRF (lexical = 1 - weight)")
    ax.set_ylabel("RRF k")
    ax.spines[:].set_visible(False)
    ax.set_title(
        f"B4 — nDCG@5 by RRF setting (dense only: {dense:.3f}; chosen: {chosen})",
        loc="left",
        fontsize=10,
    )
    fig.colorbar(image, ax=ax, label="nDCG@5")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    caption(fig, n, list(runs.values()))
    fig.savefig(OUT / "F3_rrf_heatmap.png", dpi=150)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = BENCH / "decisions.json"
    if not path.exists():
        raise SystemExit("No benchmark decisions yet: run eval/bench_retrieval.py first.")
    decisions = json.loads(path.read_text(encoding="utf-8"))
    for stage, decision in sorted(decisions.items()):
        runs: dict[str, str] = decision["runs"]
        chosen: str = decision["chosen"]
        f2_mrr_ndcg(stage, runs, chosen)
        if stage == "b4":
            f3_rrf_heatmap(runs, chosen)
            ranked = sorted(runs, key=lambda n: -metrics(runs[n])["ndcg_at_5"]["value"])
            keep = list(dict.fromkeys(["dense", chosen, *ranked[:2]]))[:4]
            f1_hit_at_k(stage, {n: runs[n] for n in keep}, chosen)
        else:
            f1_hit_at_k(stage, runs, chosen)
        print(f"{stage}: figures written")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
