"""B6 side analysis: how well materials are detected in the questions.

The expected materials of a question are those of its expected source documents (the
care-symbols document has none). Detection is `extract_filters(question).material`.
A false positive narrows retrieval to the wrong sheet; a miss leaves it unfiltered.
"""

from collections.abc import Sequence

from pydantic import BaseModel

from caremind.evaluation.dataset import EvalQuestion
from caremind.ingestion.models import SourceDocument
from caremind.retrieval.filters import extract_filters


class DetectionRow(BaseModel):
    id: str
    question: str
    expected: list[str]
    detected: list[str]

    @property
    def missed(self) -> list[str]:
        return [m for m in self.expected if m not in self.detected]

    @property
    def spurious(self) -> list[str]:
        return [m for m in self.detected if m not in self.expected]


def material_detection(
    questions: Sequence[EvalQuestion], docs: Sequence[SourceDocument]
) -> list[DetectionRow]:
    materials = {d.doc_id: d.material for d in docs}
    rows = []
    for q in questions:
        if q.should_refuse:
            continue
        expected = list(
            dict.fromkeys(m for s in q.expected_sources for m in materials.get(s.doc_id, []))
        )
        rows.append(
            DetectionRow(
                id=q.id,
                question=q.question,
                expected=expected,
                detected=extract_filters(q.question).material,
            )
        )
    return rows


def detection_markdown(rows: Sequence[DetectionRow]) -> str:
    tp = sum(len(set(r.expected) & set(r.detected)) for r in rows)
    detected = sum(len(r.detected) for r in rows)
    expected = sum(len(r.expected) for r in rows)
    with_material = [r for r in rows if r.expected]
    fully = sum(1 for r in with_material if not r.missed)
    wrong = [r for r in rows if r.spurious]
    lines = [
        "# B6 — Material detection in questions (dev, answerable questions)",
        "",
        f"- Precision: {tp}/{detected} = {tp / detected:.1%}" if detected else "- Precision: –",
        f"- Recall: {tp}/{expected} = {tp / expected:.1%}" if expected else "- Recall: –",
        f"- Questions whose expected materials are all detected: {fully}/{len(with_material)}",
        f"- Questions with a spurious material (filter on the wrong sheet): {len(wrong)}",
        "",
        "Note: a sheet can carry two materials (merino sheet: merino + wool; denim: denim +",
        "cotton), so a question naming only one of them counts a partial miss without",
        "hurting the filter, which keeps a chunk sharing any material.",
        "",
        "| Question | Expected | Detected | Missed | Spurious |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        if r.missed or r.spurious:
            lines.append(
                f"| {r.id}: {r.question} | {', '.join(r.expected) or '–'} "
                f"| {', '.join(r.detected) or '–'} | {', '.join(r.missed) or '–'} "
                f"| {', '.join(r.spurious) or '–'} |"
            )
    return "\n".join(lines) + "\n"
