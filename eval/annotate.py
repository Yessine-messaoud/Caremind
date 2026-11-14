"""Annotate a judged run by hand, then measure human/judge agreement.

    uv run python eval/annotate.py <run id>               # 40 answers, resumable
    uv run python eval/annotate.py <run id> --agreement   # % agreement + Cohen's kappa

For each answer: is it faithful to the shown sources (y/n, or s if not applicable,
e.g. a refusal)? How relevant is it (1-3)? Was the decision to answer or refuse right
(y/n)? Judge scores are hidden to avoid anchoring. Annotations are saved after each
answer in eval/annotations/<run id>.jsonl.
"""

import argparse
import sys
import textwrap
from pathlib import Path

from caremind.config import get_settings
from caremind.evaluation.annotation import (
    Annotation,
    agreement_markdown,
    append_annotation,
    judge_agreement,
    load_annotations,
    stratified_sample,
)
from caremind.evaluation.runner import load_chunk_index
from caremind.evaluation.summary import QuestionResult
from caremind.evaluation.tracking import RunStore

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs"
ANNOTATIONS_DIR = ROOT / "annotations"


def ask(prompt: str, allowed: tuple[str, ...]) -> str:
    while True:
        answer = input(prompt).strip().lower()
        if answer in allowed:
            return answer
        print(f"  -> one of {', '.join(allowed)}")


def show(
    i: int, n: int, r: QuestionResult, question: str, passages: dict[tuple[str, str], str]
) -> None:
    print("\n" + "=" * 88)
    print(f"[{i}/{n}] {r.id} ({r.category})  route={r.route}  refused={r.refused}")
    print(f"QUESTION: {question}")
    print("-" * 88 + "\nSOURCES SHOWN TO THE MODEL:")
    for k, key in enumerate(dict.fromkeys(r.retrieved), start=1):
        text = passages.get(key, "")
        print(f"  [{k}] {key[0]} / {key[1]}")
        print(textwrap.indent(textwrap.shorten(text, 600, placeholder=" …"), "      "))
    print("-" * 88 + "\nANSWER:")
    print(textwrap.indent(r.answer or "(empty)", "  "))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run_id")
    parser.add_argument("--n", type=int, default=40)
    parser.add_argument("--agreement", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]

    store = RunStore(RUNS_DIR, args.run_id)
    manifest = store.read_manifest()
    if manifest.mode != "full":
        raise SystemExit("Annotate a full-mode (judged) run.")
    results = [QuestionResult.model_validate(r) for r in store.read_rows()]
    path = ANNOTATIONS_DIR / f"{args.run_id}.jsonl"
    done = {(a.id, a.repeat) for a in load_annotations(path)}

    if args.agreement:
        rows = judge_agreement(load_annotations(path), results)
        markdown = agreement_markdown(args.run_id, rows)
        out = ANNOTATIONS_DIR / f"{args.run_id}_agreement.md"
        out.write_text(markdown, encoding="utf-8")
        print(markdown + f"\nWritten to {out}")
        return

    from caremind.evaluation.dataset import load_questions

    questions = {
        q.id: q.question for q in load_questions(ROOT / "datasets" / f"{manifest.dataset}.jsonl")
    }
    _, passages = load_chunk_index(get_settings().data_dir / "processed" / "chunks.jsonl")
    sample = stratified_sample(results, args.n, seed=manifest.seed)
    todo = [r for r in sample if (r.id, r.repeat) not in done]
    print(
        f"{len(sample) - len(todo)}/{len(sample)} already annotated. Ctrl+C to stop, resume later."
    )
    for i, r in enumerate(todo, start=len(sample) - len(todo) + 1):
        show(i, len(sample), r, questions.get(r.id, "?"), passages)
        faithful = ask("Faithful to the sources? [y/n/s=not applicable] ", ("y", "n", "s"))
        relevance = ask(
            "Relevance to the question? [1/2/3, s=not applicable] ", ("1", "2", "3", "s")
        )
        refusal = ask("Right decision to answer / refuse? [y/n] ", ("y", "n"))
        comment = input("Comment (optional): ").strip()
        append_annotation(
            path,
            Annotation(
                id=r.id,
                repeat=r.repeat,
                faithful=None if faithful == "s" else faithful == "y",
                relevance=None if relevance == "s" else int(relevance),
                refusal_correct=refusal == "y",
                comment=comment,
            ),
        )
    print(f"\nDone: {path}. Next: python eval/annotate.py {args.run_id} --agreement")


if __name__ == "__main__":
    main()
