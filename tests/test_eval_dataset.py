from collections import Counter
from pathlib import Path

from caremind.config import Settings
from caremind.evaluation.dataset import load_questions
from caremind.ingestion.run import build_chunks, load_documents

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = load_questions(ROOT / "eval" / "questions.jsonl")


def test_dataset_size_and_unique_ids() -> None:
    assert 60 <= len(QUESTIONS) <= 100
    ids = [q.id for q in QUESTIONS]
    assert len(ids) == len(set(ids))


def test_dataset_covers_every_category() -> None:
    counts = Counter(q.category for q in QUESTIONS)
    assert set(counts) == {"care", "label", "damage", "unanswerable", "off_topic"}
    assert min(counts.values()) >= 5


def test_expected_sources_exist_in_the_index() -> None:
    chunks = build_chunks(load_documents(ROOT / "data"), Settings(_env_file=None))
    available = {(c.doc_id, c.section) for c in chunks}
    missing = [
        (q.id, ref.key) for q in QUESTIONS for ref in q.expected_sources if ref.key not in available
    ]
    assert missing == []


def test_annotations_are_consistent() -> None:
    for q in QUESTIONS:
        if q.should_refuse:
            assert q.expected_sources == [], q.id
        else:
            assert q.expected_sources, q.id
            assert q.reference_answer, q.id
        if q.category == "off_topic":
            assert q.expected_route == "off_topic", q.id
        if q.expected_service_type is not None:
            assert q.expected_route == "repair", q.id
            assert q.city, q.id
