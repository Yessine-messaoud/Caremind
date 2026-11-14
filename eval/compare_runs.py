"""Paired comparison of two runs (same dataset): B - A with CIs and McNemar tests.

    uv run python eval/compare_runs.py <run A> <run B>

Writes eval/runs/comparisons/<A>__vs__<B>.md.
"""

import argparse
import sys
from pathlib import Path

from caremind.evaluation.comparison import compare_results, comparison_markdown
from caremind.evaluation.summary import Mode, QuestionResult
from caremind.evaluation.tracking import RunStore

RUNS_DIR = Path(__file__).resolve().parent / "runs"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_a")
    parser.add_argument("run_b")
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]

    stores = [RunStore(args.runs_dir, run) for run in (args.run_a, args.run_b)]
    manifests = [s.read_manifest() for s in stores]
    if manifests[0].dataset_sha256 != manifests[1].dataset_sha256:
        raise SystemExit("The two runs were made on different datasets.")
    mode: Mode = "full" if all(m.mode == "full" for m in manifests) else "retrieval"
    top_k = min(int(m.config.get("top_k", 5)) for m in manifests)
    results = [[QuestionResult.model_validate(r) for r in s.read_rows()] for s in stores]
    comparisons = compare_results(results[0], results[1], mode, top_k)
    markdown = comparison_markdown(args.run_a, args.run_b, comparisons)
    out = args.runs_dir / "comparisons" / f"{args.run_a}__vs__{args.run_b}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"Written to {out}")


if __name__ == "__main__":
    main()
