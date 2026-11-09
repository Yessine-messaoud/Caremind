"""LLM-as-judge metrics following RAGAS's definitions (no `ragas` dependency).

- faithfulness = supported claims / claims, claims extracted from the answer and checked
  against the retrieved context by the judge.
- answer relevancy = mean cosine similarity between the question and 3 questions the
  judge generates from the answer (embedded with the project's embedder), set to 0 when
  the answer is noncommittal.

Results are cached on disk (keyed by question, answer and context), so an interrupted
run on a rate-limited free tier can resume without paying the calls again.
"""

import hashlib
import json
import math
import re
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ValidationError

from caremind.generation.llm import ChatMessage, LLMClient
from caremind.generation.prompts import load_prompt
from caremind.indexing.embedder import Embedder

_CITATION_RE = re.compile(r"\s*\[\d+(?:\s*[,;]\s*\d+)*\]")
_TRAILING_BLOCK_RE = re.compile(
    r"\n\s*\n(?:Sources ?:|Prestataires suggérés|Suggested providers).*\Z", re.DOTALL
)


class Claim(BaseModel):
    claim: str
    supported: bool


class JudgeVerdict(BaseModel):
    claims: list[Claim]
    generated_questions: list[str]
    noncommittal: bool


class JudgeScores(BaseModel):
    faithfulness: float | None
    answer_relevancy: float
    n_claims: int
    input_tokens: int = 0
    output_tokens: int = 0


def strip_answer_extras(answer: str) -> str:
    """Keep the generated text only: no citation markers, source list or providers."""
    return _CITATION_RE.sub("", _TRAILING_BLOCK_RE.sub("", answer)).strip()


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def faithfulness(claims: Sequence[Claim]) -> float | None:
    if not claims:
        return None
    return sum(c.supported for c in claims) / len(claims)


def answer_relevancy(
    question: str, generated: Sequence[str], noncommittal: bool, embedder: Embedder
) -> float:
    questions = [q for q in generated if q.strip()]
    if noncommittal or not questions:
        return 0.0
    vectors = embedder.embed_documents([question, *questions])
    return sum(cosine(vectors[0], v) for v in vectors[1:]) / len(questions)


def cache_key(question: str, answer: str, contexts: Sequence[str], model: str) -> str:
    payload = json.dumps([question, answer, list(contexts), model], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class Judge:
    def __init__(
        self,
        llm: LLMClient,
        embedder: Embedder,
        model_name: str,
        prompt_version: str = "v1",
        cache_path: Path | None = None,
    ) -> None:
        self.llm = llm
        self.embedder = embedder
        self.model_name = model_name
        self.prompt_version = prompt_version
        self.cache_path = cache_path
        self._cache: dict[str, JudgeScores] = {}
        if cache_path and cache_path.exists():
            for line in cache_path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self._cache[row["key"]] = JudgeScores.model_validate(row["scores"])

    def _verdict(
        self, question: str, answer: str, contexts: Sequence[str]
    ) -> tuple[JudgeVerdict, int, int]:
        system = load_prompt("judge", self.prompt_version, "system").format()
        user = load_prompt("judge", self.prompt_version, "user").format(
            question=question,
            context="\n\n".join(f"- {c}" for c in contexts) or "(empty)",
            answer=answer,
        )
        messages = [
            ChatMessage(role="system", content=system),
            ChatMessage(role="user", content=user),
        ]
        last_error: Exception | None = None
        for _ in range(2):  # one retry on malformed JSON
            response = self.llm.chat(
                messages, temperature=0.0, max_tokens=3000, json_schema={"type": "object"}
            )
            try:
                verdict = JudgeVerdict.model_validate_json(response.text)
            except ValidationError as exc:
                last_error = exc
                continue
            return verdict, response.input_tokens, response.output_tokens
        raise ValueError(f"Judge returned invalid JSON: {last_error}")

    def score(self, question: str, answer: str, contexts: Sequence[str]) -> JudgeScores:
        text = strip_answer_extras(answer)
        key = cache_key(question, text, contexts, self.model_name)
        if key in self._cache:
            return self._cache[key]
        verdict, tokens_in, tokens_out = self._verdict(question, text, contexts)
        scores = JudgeScores(
            faithfulness=faithfulness(verdict.claims),
            answer_relevancy=answer_relevancy(
                question, verdict.generated_questions, verdict.noncommittal, self.embedder
            ),
            n_claims=len(verdict.claims),
            input_tokens=tokens_in,
            output_tokens=tokens_out,
        )
        self._cache[key] = scores
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "scores": scores.model_dump()}) + "\n")
        return scores
