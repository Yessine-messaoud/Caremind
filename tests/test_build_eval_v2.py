"""The v2 evaluation drafts (real corpus) and the passage resolver behind them."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from caremind.evaluation.dataset import load_questions
from tests.conftest import make_chunk

ROOT = Path(__file__).resolve().parents[1]


def _builder() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "build_eval_v2", ROOT / "eval" / "build_eval_v2.py"
    )
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_eval_v2"] = module
    spec.loader.exec_module(module)
    return module


build = _builder()


def test_resolve_finds_the_chunk_section_of_a_passage() -> None:
    chunk = make_chunk(1)
    passage = " ".join(chunk.content.split()[:4]).upper()
    assert build.resolve([chunk], chunk.doc_id, passage) == {
        "doc_id": chunk.doc_id,
        "section": chunk.section,
    }
    with pytest.raises(LookupError):
        build.resolve([chunk], chunk.doc_id, "a passage that is not there")


@pytest.mark.parametrize(("name", "n"), [("dev_v2", 86), ("test_v2", 40)])
def test_v2_drafts_are_valid_and_consistent(name: str, n: int) -> None:
    questions = load_questions(ROOT / "eval" / "datasets" / f"{name}.jsonl")
    assert len(questions) == n
    assert len({q.id for q in questions}) == n
    for q in questions:
        if q.should_refuse:
            assert q.expected_sources == []
        elif q.category != "off_topic":
            assert q.expected_sources, q.id
            assert q.reference_answer, q.id
            assert all(s.doc_id.startswith(("src-", "care-symbols")) for s in q.expected_sources)


def test_pooled_qrels_complete_sources_without_touching_refusals() -> None:
    rows = [
        {"id": "a", "should_refuse": False, "expected_sources": [{"doc_id": "x", "section": "s"}]},
        {"id": "b", "should_refuse": True, "expected_sources": []},
    ]
    added = {"a": [{"doc_id": "x", "section": "s"}, {"doc_id": "y", "section": "t"}]}
    out = build.add_pooled_qrels(rows, added)
    assert out[0]["expected_sources"] == [
        {"doc_id": "x", "section": "s"},
        {"doc_id": "y", "section": "t"},
    ]
    with pytest.raises(ValueError, match="refusal"):
        build.add_pooled_qrels(rows, {"b": [{"doc_id": "y", "section": "t"}]})
    with pytest.raises(KeyError):
        build.add_pooled_qrels(rows, {"zzz": []})
