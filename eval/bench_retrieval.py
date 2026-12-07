"""R2 retrieval benchmark on the dev set (no LLM).

    uv run python eval/bench_retrieval.py --stage b1            # one stage
    uv run python eval/bench_retrieval.py --stage b1 --to b6    # B1 then B2 ... B6

Each variant is a traced run in eval/runs/; each stage writes eval/bench/<stage>.md and
its decision in eval/bench/decisions.json. A stage starts from the configuration
decided by the previous ones. Re-running a stage replaces its decision.
"""

import argparse
import sys
from pathlib import Path

from caremind.bench.analysis import detection_markdown, material_detection
from caremind.bench.runner import (
    Resources,
    base_config,
    decide,
    read_decisions,
    run_variant,
    stage_markdown,
    write_decisions,
)
from caremind.bench.stages import STAGES, build_stage
from caremind.config import get_settings
from caremind.evaluation.dataset import DATASETS, load_frozen
from caremind.ingestion.run import load_documents

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "eval" / "bench"
RUNS_DIR = ROOT / "eval" / "runs"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--dataset", choices=DATASETS, default="dev")
    parser.add_argument("--to", choices=STAGES, help="run every stage up to this one")
    parser.add_argument("--only", nargs="*", help="run only these variants of the stage")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]

    def say(msg: str) -> None:
        print(msg, flush=True)

    settings = get_settings()
    questions, digest = load_frozen(ROOT / "eval" / "datasets", args.dataset)
    docs = load_documents(settings.data_dir, settings.kb_corpus)
    # Decisions and reports of a v2 (real corpus) benchmark are kept apart from v1.
    bench_dir = BENCH_DIR if args.dataset == "dev" else BENCH_DIR / args.dataset
    bench_dir.mkdir(parents=True, exist_ok=True)
    resources = Resources(settings, RUNS_DIR / "cache")
    decisions_path = bench_dir / "decisions.json"
    first, last = STAGES.index(args.stage), STAGES.index(args.to or args.stage)

    for stage_name in STAGES[first : last + 1]:
        decisions = read_decisions(decisions_path)
        base = base_config(decisions, STAGES, stage_name)
        stage = build_stage(stage_name, base)
        say(f"\n=== {stage_name.upper()} from {base.model_dump()}")
        names = args.only or list(stage.variants)
        runs = {
            name: run_variant(
                f"r2-{stage_name}-{name}",
                stage.variants[name],
                questions,
                digest,
                docs,
                resources,
                RUNS_DIR,
                ROOT,
                say,
                args.dataset,
            )
            for name in names
        }
        if args.only:
            say("Partial stage (--only): no decision recorded.")
            continue
        if stage_name == "b6":
            detection = detection_markdown(material_detection(questions, docs))
            (bench_dir / "b6_material_detection.md").write_text(detection, encoding="utf-8")
        decision = decide(stage, runs, RUNS_DIR, settings.top_k)
        decisions[stage_name] = decision
        write_decisions(decisions_path, decisions)
        report = stage_markdown(stage, decision, RUNS_DIR)
        (bench_dir / f"{stage_name}.md").write_text(report, encoding="utf-8")
        say(report)


if __name__ == "__main__":
    main()
