"""Evaluation datasets: question model, loader and frozen-dataset manifest.

Datasets live in `eval/datasets/<name>.jsonl`. A dataset is *frozen* by writing its
SHA-256 in `eval/datasets/MANIFEST.json`; the runner refuses a dataset that is not
frozen or whose content changed since. `dev` is used for every comparison and choice;
`test` is used once, to measure the final configuration.
"""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from caremind.agent.models import Route, ServiceType
from caremind.text import Language

Category = Literal["care", "label", "damage", "unanswerable", "off_topic"]
# v2: the sets re-annotated on the real corpus (KB_CORPUS=real), see eval/build_eval_v2.py.
DatasetName = Literal["dev", "test", "dev_v2", "test_v2"]
DATASETS: tuple[DatasetName, ...] = ("dev", "test", "dev_v2", "test_v2")


class SourceRef(BaseModel):
    doc_id: str
    section: str

    @property
    def key(self) -> tuple[str, str]:
        return (self.doc_id, self.section)


class EvalQuestion(BaseModel):
    id: str
    category: Category
    language: Language
    question: str
    city: str | None = None
    expected_route: Route
    expected_service_type: ServiceType | None = None
    should_refuse: bool
    expected_sources: list[SourceRef] = Field(default_factory=list)
    reference_answer: str = ""


class DatasetChangedError(RuntimeError):
    """The dataset is not frozen, or its content no longer matches the manifest."""


class FrozenDataset(BaseModel):
    file: str
    sha256: str
    n: int
    frozen_at: str


def load_questions(path: Path) -> list[EvalQuestion]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [EvalQuestion.model_validate_json(line) for line in lines if line.strip()]


def file_sha256(path: Path) -> str:
    """Hash of the file's lines (line endings normalised, so a CRLF checkout matches)."""
    text = path.read_bytes().decode("utf-8").replace("\r\n", "\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _manifest_path(datasets_dir: Path) -> Path:
    return datasets_dir / "MANIFEST.json"


def read_manifest(datasets_dir: Path) -> dict[str, FrozenDataset]:
    path = _manifest_path(datasets_dir)
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {name: FrozenDataset.model_validate(entry) for name, entry in raw.items()}


def freeze_dataset(
    datasets_dir: Path, name: str, now: datetime | None = None, force: bool = False
) -> FrozenDataset:
    """Record the dataset's hash. Refuses to re-freeze a changed dataset unless forced."""
    path = datasets_dir / f"{name}.jsonl"
    questions = load_questions(path)  # validates every line
    ids = [q.id for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{name}: duplicate question ids")
    manifest = read_manifest(datasets_dir)
    digest = file_sha256(path)
    previous = manifest.get(name)
    if previous and previous.sha256 != digest and not force:
        raise DatasetChangedError(
            f"{name} is already frozen with another content; it must not be edited."
        )
    entry = FrozenDataset(
        file=path.name,
        sha256=digest,
        n=len(questions),
        frozen_at=(now or datetime.now(UTC)).isoformat(timespec="seconds"),
    )
    if previous and previous.sha256 == digest:
        entry = previous
    manifest[name] = entry
    _manifest_path(datasets_dir).write_text(
        json.dumps({k: v.model_dump() for k, v in sorted(manifest.items())}, indent=2) + "\n",
        encoding="utf-8",
    )
    return entry


def load_frozen(datasets_dir: Path, name: str) -> tuple[list[EvalQuestion], str]:
    """Questions of a frozen dataset and its hash; raises if not frozen or changed."""
    entry = read_manifest(datasets_dir).get(name)
    if entry is None:
        raise DatasetChangedError(
            f"Dataset '{name}' is not frozen: run eval/freeze_dataset.py {name}"
        )
    path = datasets_dir / entry.file
    digest = file_sha256(path)
    if digest != entry.sha256:
        raise DatasetChangedError(
            f"Dataset '{name}' changed since it was frozen "
            f"({digest[:12]} != {entry.sha256[:12]}). Frozen datasets must not be edited."
        )
    return load_questions(path), digest
