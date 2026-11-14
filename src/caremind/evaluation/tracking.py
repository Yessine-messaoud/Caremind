"""Run tracking: one directory per evaluation run, plus a CSV index of all runs.

eval/runs/<YYYYmmdd-HHMMSS>_<dataset>_<variant>_<config hash>/
    manifest.json       commit, dirty flag, full config + hash, model digests,
                        dataset hash, seed, date, machine, command line
    per_question.jsonl  one line per (question, repeat), written as the run goes
    summary.json        aggregated metrics with 95 % bootstrap CIs
    summary.md          the same, as a table readable on GitHub
eval/runs/index.csv     one row per run
"""

import csv
import hashlib
import json
import platform
import subprocess
import sys
from collections.abc import Iterable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel

from caremind.config import Settings

INDEX_COLUMNS = (
    "run_id",
    "created_at",
    "dataset",
    "mode",
    "variant",
    "n_questions",
    "repeats",
    "commit",
    "dirty",
    "hit_at_5",
    "mrr",
    "ndcg_at_5",
    "refusal_f1",
    "false_refusal_rate",
    "faithfulness",
    "answer_relevancy",
    "latency_p50_ms",
)
SECRET_FIELDS = ("groq_api_key",)
RESULT_AFFECTING = ("src/", "data/", "eval/datasets/", "pyproject.toml", "uv.lock")


class GitState(BaseModel):
    commit: str | None
    dirty: bool | None


class RunManifest(BaseModel):
    run_id: str
    created_at: str
    dataset: str
    dataset_sha256: str
    n_questions: int
    mode: str
    variant: str
    repeats: int
    seed: int
    git: GitState
    config: dict[str, Any]
    config_sha256: str
    models: dict[str, dict[str, str | None]]
    machine: dict[str, str]
    command: list[str]


def public_config(settings: Settings) -> dict[str, Any]:
    """Every setting, JSON-serialisable, secrets masked."""
    data = settings.model_dump(mode="json")
    for name in SECRET_FIELDS:
        if data.get(name):
            data[name] = "***"
    return data


def config_hash(config: Mapping[str, Any]) -> str:
    """Hash of the settings that change results (secrets and paths excluded)."""
    relevant = {k: v for k, v in config.items() if k not in (*SECRET_FIELDS, "database_url")}
    payload = json.dumps(relevant, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def make_run_id(created_at: datetime, dataset: str, variant: str, cfg_hash: str) -> str:
    return f"{created_at:%Y%m%d-%H%M%S}_{dataset}_{variant}_{cfg_hash[:8]}"


def git_state(repo: Path, ignore_prefixes: Iterable[str] = ("eval/runs/",)) -> GitState:
    """Current commit and whether tracked/untracked files differ (run outputs ignored)."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        return GitState(commit=None, dirty=None)
    prefixes = tuple(ignore_prefixes)
    changed = [
        line[3:]
        for line in status
        if not line[3:].startswith(prefixes)
        # Untracked files only matter where they can change results.
        and (not line.startswith("??") or line[3:].startswith(RESULT_AFFECTING))
    ]
    return GitState(commit=commit, dirty=bool(changed))


def ollama_digests(base_url: str, names: Iterable[str]) -> dict[str, str | None]:
    """Digest of each local Ollama model (None if Ollama or the model is unavailable)."""
    wanted = list(dict.fromkeys(names))
    try:
        response = httpx.get(f"{base_url}/api/tags", timeout=5.0)
        response.raise_for_status()
        models = response.json().get("models", [])
    except (httpx.HTTPError, ValueError):
        return dict.fromkeys(wanted)
    by_name: dict[str, str] = {}
    for model in models:
        name = model.get("name", "")
        by_name[name] = model.get("digest")
        by_name.setdefault(name.removesuffix(":latest"), model.get("digest"))
    return {name: by_name.get(name) or by_name.get(f"{name}:latest") for name in wanted}


def model_inventory(
    settings: Settings, judge: bool, generator: bool = True
) -> dict[str, dict[str, str | None]]:
    local = [settings.embedding_model]
    if generator and settings.llm_provider == "ollama":
        local.append(settings.llm_model)
    if judge and settings.judge_provider == "ollama":
        local.append(settings.judge_model)
    digests = ollama_digests(settings.ollama_base_url, local)
    inventory: dict[str, dict[str, str | None]] = {
        "embedding": {
            "name": settings.embedding_model,
            "provider": "ollama",
            "digest": digests.get(settings.embedding_model),
        },
    }
    if generator:
        inventory["generator"] = {
            "name": settings.llm_model,
            "provider": settings.llm_provider,
            "digest": digests.get(settings.llm_model),
        }
    if settings.use_rerank:
        inventory["reranker"] = {"name": settings.reranker_model, "provider": "hf", "digest": None}
    if judge:
        inventory["judge"] = {
            "name": settings.judge_model,
            "provider": settings.judge_provider,
            "digest": digests.get(settings.judge_model),
        }
    return inventory


def machine_info() -> dict[str, str]:
    """Hardware/software context (no hostname: the repository is public)."""
    return {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python": sys.version.split()[0],
    }


class RunStore:
    """Writes one run's files; per-question results are appended so a run can resume."""

    def __init__(self, runs_dir: Path, run_id: str) -> None:
        self.runs_dir = runs_dir
        self.run_id = run_id
        self.dir = runs_dir / run_id

    @property
    def manifest_path(self) -> Path:
        return self.dir / "manifest.json"

    @property
    def per_question_path(self) -> Path:
        return self.dir / "per_question.jsonl"

    def write_manifest(self, manifest: RunManifest) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")

    def read_manifest(self) -> RunManifest:
        return RunManifest.model_validate_json(self.manifest_path.read_text(encoding="utf-8"))

    def append(self, row: BaseModel) -> None:
        with self.per_question_path.open("a", encoding="utf-8") as f:
            f.write(row.model_dump_json() + "\n")

    def read_rows(self) -> list[dict[str, Any]]:
        if not self.per_question_path.exists():
            return []
        lines = self.per_question_path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]

    def rewrite_rows(self, rows: Iterable[BaseModel]) -> None:
        tmp = self.per_question_path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(row.model_dump_json() + "\n")
        tmp.replace(self.per_question_path)

    def write_summary(self, summary: Mapping[str, Any], markdown: str) -> None:
        (self.dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (self.dir / "summary.md").write_text(markdown, encoding="utf-8")

    def update_index(self, row: Mapping[str, Any]) -> None:
        """Insert or replace this run's row in eval/runs/index.csv."""
        index = self.runs_dir / "index.csv"
        rows: list[dict[str, str]] = []
        if index.exists():
            with index.open(encoding="utf-8", newline="") as f:
                rows = [r for r in csv.DictReader(f) if r.get("run_id") != self.run_id]
        rows.append({k: _csv_value(row.get(k)) for k in INDEX_COLUMNS})
        rows.sort(key=lambda r: r["run_id"])
        with index.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=INDEX_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)


def _csv_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return "" if value != value else f"{value:.4f}"
    return str(value)
