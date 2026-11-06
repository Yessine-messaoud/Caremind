"""Versioned prompt templates: `<name>_<version>.<role>.md`."""

from functools import cache
from pathlib import Path

PROMPTS_DIR = Path(__file__).parent


@cache
def load_prompt(name: str, version: str, role: str) -> str:
    path = PROMPTS_DIR / f"{name}_{version}.{role}.md"
    if not path.exists():
        raise FileNotFoundError(f"Prompt not found: {path.name}")
    return path.read_text(encoding="utf-8").strip()
