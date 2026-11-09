"""Evaluation dataset model and loader (`eval/questions.jsonl`)."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from caremind.agent.models import Route, ServiceType
from caremind.text import Language

Category = Literal["care", "label", "damage", "unanswerable", "off_topic"]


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


def load_questions(path: Path) -> list[EvalQuestion]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [EvalQuestion.model_validate_json(line) for line in lines if line.strip()]
