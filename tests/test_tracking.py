import csv
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from caremind.config import Settings
from caremind.evaluation.summary import QuestionResult
from caremind.evaluation.tracking import (
    GitState,
    RunManifest,
    RunStore,
    config_hash,
    git_state,
    make_run_id,
    ollama_digests,
    public_config,
)


def test_public_config_masks_secrets_and_hash_ignores_them() -> None:
    a = public_config(Settings(_env_file=None, groq_api_key=SecretStr("gsk_secret")))
    b = public_config(Settings(_env_file=None, groq_api_key=SecretStr("gsk_other")))
    assert a["groq_api_key"] == "***"
    assert "gsk_secret" not in str(a)
    assert config_hash(a) == config_hash(b)
    c = public_config(Settings(_env_file=None, top_k=3, candidate_k=20))
    assert config_hash(c) != config_hash(a)


def test_run_id_format() -> None:
    run_id = make_run_id(
        datetime(2026, 11, 14, 9, 5, 7, tzinfo=UTC), "dev", "dense", "abcdef123456"
    )
    assert run_id == "20261114-090507_dev_dense_abcdef12"


def test_git_state_outside_a_repo(tmp_path: Path) -> None:
    state = git_state(tmp_path)
    assert state.commit is None or isinstance(state.commit, str)


def test_ollama_digests_tolerates_ollama_down(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_: object, **__: object) -> httpx.Response:
        raise httpx.ConnectError("down")

    monkeypatch.setattr(httpx, "get", boom)
    assert ollama_digests("http://x", ["bge-m3"]) == {"bge-m3": None}


def _manifest(run_id: str) -> RunManifest:
    return RunManifest(
        run_id=run_id,
        created_at="2026-11-14T09:05:07+00:00",
        dataset="dev",
        dataset_sha256="0" * 64,
        n_questions=1,
        mode="retrieval",
        variant="dense",
        repeats=1,
        seed=42,
        git=GitState(commit="abc", dirty=False),
        config={"top_k": 5},
        config_sha256="1" * 64,
        models={},
        machine={},
        command=[],
    )


def test_run_store_roundtrip_and_index(tmp_path: Path) -> None:
    store = RunStore(tmp_path, "r1")
    store.write_manifest(_manifest("r1"))
    assert store.read_manifest().run_id == "r1"
    row = QuestionResult(
        id="q",
        category="care",
        variant="dense",
        mode="retrieval",
        should_refuse=False,
        refused=False,
        expected_route="care",
        retrieved=[("a", "s")],
        expected=[("a", "s")],
        latency_ms=12.0,
    )
    store.append(row)
    store.append(row.model_copy(update={"repeat": 1}))
    assert [r["repeat"] for r in store.read_rows()] == [0, 1]
    store.rewrite_rows([row])
    assert len(store.read_rows()) == 1

    store.update_index({"run_id": "r1", "hit_at_5": 0.5, "dataset": "dev"})
    store.update_index({"run_id": "r1", "hit_at_5": 0.75, "dataset": "dev"})  # replaced
    RunStore(tmp_path, "r0").update_index({"run_id": "r0", "hit_at_5": float("nan")})
    with (tmp_path / "index.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["run_id"] for r in rows] == ["r0", "r1"]
    assert rows[1]["hit_at_5"] == "0.7500"
    assert rows[0]["hit_at_5"] == ""
