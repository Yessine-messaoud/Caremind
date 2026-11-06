import pytest

from caremind.config import Settings
from caremind.generation.prompts import PROMPTS_DIR, load_prompt

VERSIONS = sorted({p.name.split("_")[1].split(".")[0] for p in PROMPTS_DIR.glob("answer_*.md")})


@pytest.mark.parametrize("version", VERSIONS)
def test_answer_prompts_format(version: str) -> None:
    system = load_prompt("answer", version, "system").format(language="French")
    user = load_prompt("answer", version, "user").format(
        context="[1] X", question="Q ?", language="French"
    )
    assert "French" in system
    assert "[1] X" in user


def test_default_prompt_version_exists() -> None:
    version = Settings(_env_file=None).prompt_version
    assert version in VERSIONS


def test_missing_prompt_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_prompt("answer", "v999", "system")
