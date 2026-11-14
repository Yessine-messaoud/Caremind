from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import pytest

from caremind.config import Settings
from caremind.evaluation.dataset import (
    DatasetChangedError,
    EvalQuestion,
    file_sha256,
    freeze_dataset,
    load_frozen,
    load_questions,
    read_manifest,
)
from caremind.ingestion.run import build_chunks, load_documents
from caremind.text import normalize

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "eval" / "datasets"
DEV = load_questions(DATASETS / "dev.jsonl")
TEST_FILE = DATASETS / "test.jsonl"
if not TEST_FILE.exists():
    TEST_FILE = DATASETS / "test.draft.jsonl"
TEST = load_questions(TEST_FILE)
CATEGORIES = {"care", "label", "damage", "unanswerable", "off_topic"}


@pytest.fixture(scope="module")
def available_sources() -> set[tuple[str, str]]:
    chunks = build_chunks(load_documents(ROOT / "data"), Settings(_env_file=None))
    return {(c.doc_id, c.section) for c in chunks}


def _check_annotations(questions: list[EvalQuestion]) -> None:
    for q in questions:
        if q.should_refuse:
            assert q.expected_sources == [], q.id
        else:
            assert q.expected_sources, q.id
            assert q.reference_answer, q.id
        if q.category == "off_topic":
            assert q.expected_route == "off_topic", q.id
        if q.category == "unanswerable":
            assert q.should_refuse, q.id
        if q.expected_service_type is not None:
            assert q.expected_route == "repair", q.id
            assert q.city, q.id


def test_dev_set() -> None:
    assert len(DEV) == 80
    assert len({q.id for q in DEV}) == len(DEV)
    assert set(Counter(q.category for q in DEV)) == CATEGORIES
    _check_annotations(DEV)


def test_test_set_composition() -> None:
    assert len(TEST) == 40
    assert len({q.id for q in TEST}) == len(TEST)
    counts = Counter(q.category for q in TEST)
    assert set(counts) == CATEGORIES
    assert counts["unanswerable"] >= 15
    _check_annotations(TEST)


def test_test_set_does_not_overlap_dev() -> None:
    assert not {q.id for q in TEST} & {q.id for q in DEV}
    assert not {normalize(q.question) for q in TEST} & {normalize(q.question) for q in DEV}


def test_expected_sources_exist_in_the_index(available_sources: set[tuple[str, str]]) -> None:
    missing = [
        (q.id, ref.key)
        for q in [*DEV, *TEST]
        for ref in q.expected_sources
        if ref.key not in available_sources
    ]
    assert missing == []


def test_dev_is_frozen_and_unchanged() -> None:
    questions, digest = load_frozen(DATASETS, "dev")
    assert len(questions) == 80
    assert digest == read_manifest(DATASETS)["dev"].sha256


def _write(path: Path, questions: list[EvalQuestion]) -> None:
    path.write_text("".join(q.model_dump_json() + "\n" for q in questions), encoding="utf-8")


def test_freeze_and_verify(tmp_path: Path) -> None:
    _write(tmp_path / "dev.jsonl", DEV[:3])
    with pytest.raises(DatasetChangedError, match="not frozen"):
        load_frozen(tmp_path, "dev")
    entry = freeze_dataset(tmp_path, "dev", now=datetime(2026, 11, 14, tzinfo=UTC))
    assert entry.n == 3
    assert load_frozen(tmp_path, "dev")[1] == entry.sha256

    _write(tmp_path / "dev.jsonl", DEV[:4])  # edited after freezing
    with pytest.raises(DatasetChangedError, match="changed"):
        load_frozen(tmp_path, "dev")
    with pytest.raises(DatasetChangedError, match="already frozen"):
        freeze_dataset(tmp_path, "dev")


def test_hash_ignores_line_endings(tmp_path: Path) -> None:
    (tmp_path / "a.jsonl").write_bytes(b'{"x": 1}\n{"y": 2}\n')
    (tmp_path / "b.jsonl").write_bytes(b'{"x": 1}\r\n{"y": 2}\r\n')
    assert file_sha256(tmp_path / "a.jsonl") == file_sha256(tmp_path / "b.jsonl")
