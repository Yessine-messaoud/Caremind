"""Build an evaluation set annotated on the real corpus (KB_CORPUS=real).

    uv run python eval/build_eval_v2.py dev    # -> eval/datasets/dev.v2.draft.jsonl
    uv run python eval/build_eval_v2.py test   # -> eval/datasets/test.v2.draft.jsonl

Expected sources are written in eval/annotation/<set>_v2_spec.py as (doc_id, passage)
pairs. This script finds the chunk of the real corpus that contains each passage and
records its exact (doc_id, section) key, so every annotation can be checked against the
text. It fails if a passage is not found: the corpus changed, or the passage is wrong.
Expected sources are then completed with eval/annotation/<set>_v2_pooled_qrels.json:
chunks retrieved in the top 5 by several systems and judged relevant on their content.
The draft is reviewed by hand, then frozen with eval/freeze_dataset.py.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from caremind.config import Settings  # noqa: E402
from caremind.ingestion.models import Chunk  # noqa: E402
from caremind.ingestion.run import build_chunks, load_documents  # noqa: E402

DATASETS = ROOT / "eval" / "datasets"
ANNOTATION = ROOT / "eval" / "annotation"


def normalize(text: str) -> str:
    return " ".join(text.replace("\\", "").split()).lower()


def resolve(chunks: list[Chunk], doc_id: str, passage: str) -> dict[str, str]:
    """The (doc_id, section) key of the first chunk of doc_id containing the passage."""
    needle = normalize(passage)
    for chunk in chunks:
        if chunk.doc_id == doc_id and needle in normalize(chunk.content):
            return {"doc_id": doc_id, "section": chunk.section}
    raise LookupError(f"passage not found in {doc_id}: {passage!r}")


def load_spec(name: str) -> dict[str, dict[str, Any]]:
    path = ANNOTATION / f"{name}_v2_spec.py"
    spec = importlib.util.spec_from_file_location(f"{name}_v2_spec", path)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return dict(module.SPEC)


def annotate(
    question: dict[str, Any], entry: dict[str, Any], chunks: list[Chunk]
) -> dict[str, Any]:
    q = {**question, "annotation": "v2-real-corpus"}
    if "unanswerable" in entry:
        if q["category"] != "damage":
            q["category"] = "unanswerable"
        q["should_refuse"] = True
        q["expected_sources"] = []
        q["reference_answer"] = entry["unanswerable"]
        q["annotation_note"] = "answerable on the written sheets, not on the real corpus"
        return q
    for field in ("category", "should_refuse"):
        if field in entry:
            q[field] = entry[field]
    keys: list[dict[str, str]] = []
    for doc_id, passage in entry["sources"]:
        key = resolve(chunks, doc_id, passage)
        if key not in keys:
            keys.append(key)
    q["expected_sources"] = keys
    q["reference_answer"] = entry["answer"]
    return q


def build(name: str, base: Path, out: Path) -> list[dict[str, Any]]:
    chunks = build_chunks(load_documents(ROOT / "data", "real"), Settings(_env_file=None))
    spec = load_spec(name)
    questions = [json.loads(line) for line in base.read_text(encoding="utf-8").splitlines() if line]
    extra = ANNOTATION / f"{name}_v2_new.jsonl"  # questions added in v2 (dev: stains)
    if extra.exists():
        questions += [
            json.loads(line) for line in extra.read_text(encoding="utf-8").splitlines() if line
        ]
    unknown = set(spec) - {q["id"] for q in questions}
    if unknown:
        raise KeyError(f"spec ids not in {base.name}: {sorted(unknown)}")
    rows = []
    for question in questions:
        entry = spec.get(question["id"])
        rows.append(
            annotate(question, entry, chunks)
            if entry
            else {**question, "annotation": "v1-unchanged"}
        )
    pooled = ANNOTATION / f"{name}_v2_pooled_qrels.json"
    if pooled.exists():
        rows = add_pooled_qrels(rows, json.loads(pooled.read_text(encoding="utf-8"))["added"])
    out.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    return rows


def add_pooled_qrels(
    rows: list[dict[str, Any]], added: dict[str, list[dict[str, str]]]
) -> list[dict[str, Any]]:
    """Complete expected sources with the pooled chunks judged relevant (TREC-style pooling).

    The first annotation listed one to three sources per question; pooling the top 5 of
    several retrieval systems found other passages that answer it just as well.
    """
    unknown = set(added) - {r["id"] for r in rows}
    if unknown:
        raise KeyError(f"pooled qrels for unknown questions: {sorted(unknown)}")
    for row in rows:
        for key in added.get(row["id"], []):
            if row["should_refuse"]:
                raise ValueError(f"{row['id']}: a refusal question cannot have sources")
            if key not in row["expected_sources"]:
                row["expected_sources"].append(key)
                row["annotation"] = "v2-real-corpus+pooled"
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("name", choices=["dev", "test"])
    args = parser.parse_args()
    base = DATASETS / ("dev.jsonl" if args.name == "dev" else "test.v2.questions.jsonl")
    out = DATASETS / f"{args.name}.v2.draft.jsonl"
    rows = build(args.name, base, out)
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["category"]] = counts.get(r["category"], 0) + 1
    refuse = sum(r["should_refuse"] for r in rows)
    print(f"{len(rows)} questions -> {out.relative_to(ROOT)}  {counts}  should_refuse={refuse}")


if __name__ == "__main__":
    main()
