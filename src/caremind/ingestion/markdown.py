"""Markdown parsing: front matter and heading-based sections."""

import re
from dataclasses import dataclass

_FRONT_MATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")

LIST_KEYS = frozenset({"material", "garment_type"})


@dataclass(frozen=True)
class Section:
    heading: str
    text: str


def parse_front_matter(markdown: str) -> tuple[dict[str, str | list[str]], str]:
    """Split simple `key: value` front matter from the body.

    Keys in LIST_KEYS are parsed as comma-separated lists. No YAML dependency needed.
    """
    match = _FRONT_MATTER_RE.match(markdown)
    if not match:
        return {}, markdown
    meta: dict[str, str | list[str]] = {}
    for raw_line in match.group(1).splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition(":")
        if not sep:
            raise ValueError(f"Invalid front matter line: {raw_line!r}")
        key, value = key.strip(), value.strip()
        if key in LIST_KEYS:
            meta[key] = [v.strip() for v in value.split(",") if v.strip()]
        else:
            meta[key] = value
    return meta, markdown[match.end() :]


def split_sections(body: str, intro_heading: str = "Introduction") -> list[Section]:
    """Split markdown into sections on level >= 2 headings.

    The level-1 heading is treated as the document title and dropped. Nested headings
    produce a path such as "Lavage > En machine". Empty sections are skipped.
    """
    sections: list[Section] = []
    path: list[tuple[int, str]] = []
    buffer: list[str] = []

    def flush() -> None:
        text = "\n".join(buffer).strip()
        if text:
            heading = " > ".join(h for _, h in path) if path else intro_heading
            sections.append(Section(heading=heading, text=text))
        buffer.clear()

    for line in body.splitlines():
        match = _HEADING_RE.match(line)
        if not match:
            buffer.append(line)
            continue
        level, heading = len(match.group(1)), match.group(2).strip()
        flush()
        if level == 1:
            path = []
            continue
        path = [(lvl, h) for lvl, h in path if lvl < level]
        path.append((level, heading))
    flush()
    return sections
