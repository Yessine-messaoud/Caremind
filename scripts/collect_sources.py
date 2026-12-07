"""Collect the real care-guide sources listed in data/sources/registry.toml.

Run it on a machine with internet access, from the repo root:

    uv run --with trafilatura --with pypdf python scripts/collect_sources.py
    uv run --with trafilatura --with pypdf python scripts/collect_sources.py --only ariel-wool
    uv run python scripts/collect_sources.py --dry-run      # validate the registry, fetch nothing

What it does, for each source:
  1. checks robots.txt for our user agent (a source is skipped if robots.txt disallows it
     or cannot be read);
  2. downloads the page politely (one request every --delay seconds per host);
  3. extracts the main text as markdown (trafilatura for HTML, pypdf for PDF);
  4. writes data/sources/docs/<doc_id>.md with the front matter read by the ingestion
     (doc_id, title, source_url, language, collected_at, material, garment_type, ...);
  5. appends one line per document to data/sources/manifest.jsonl (url, status, sha256 of
     the raw bytes, robots decision, licence, timestamp).

Raw downloads go to data/sources/raw/. raw/ and docs/ are git-ignored: third-party pages are
indexed locally and cited by URL, never republished. Only the registry and the manifest are
versioned, so anyone can rebuild the same corpus.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCES_DIR = ROOT / "data" / "sources"
REGISTRY = SOURCES_DIR / "registry.toml"
USER_AGENT = "CareMindCollector/0.1 (portfolio research project; respects robots.txt)"
MIN_CHARS = 400
KINDS = {"html", "pdf", "wikipedia", "wp_json"}

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


# --------------------------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Source:
    id: str
    kind: str
    lang: str
    title: str
    publisher: str
    license: str
    redistribute: bool
    topic: str
    url: str = ""
    materials: tuple[str, ...] = ()
    garment_type: tuple[str, ...] = ()
    brand: str | None = None
    keep_sections: str | None = None
    wiki_title: str | None = None
    search: str | None = None
    link_prefix: str | None = None
    verified: bool = False
    enabled: bool = True

    @property
    def doc_id(self) -> str:
        return f"src-{self.id}"


def load_registry(path: Path = REGISTRY) -> list[Source]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    sources: list[Source] = []
    seen: set[str] = set()
    for raw in data.get("source", []):
        src = Source(
            id=raw["id"],
            kind=raw["kind"],
            lang=raw["lang"],
            title=raw["title"],
            publisher=raw["publisher"],
            license=raw["license"],
            redistribute=bool(raw["redistribute"]),
            topic=raw["topic"],
            url=raw.get("url", ""),
            materials=tuple(raw.get("materials", [])),
            garment_type=tuple(raw.get("garment_type", [])),
            brand=raw.get("brand"),
            keep_sections=raw.get("keep_sections"),
            wiki_title=raw.get("wiki_title"),
            search=raw.get("search"),
            link_prefix=raw.get("link_prefix"),
            verified=bool(raw.get("verified", False)),
            enabled=bool(raw.get("enabled", True)),
        )
        validate_source(src)
        if src.id in seen:
            raise ValueError(f"duplicate source id: {src.id}")
        seen.add(src.id)
        sources.append(src)
    return sources


def validate_source(src: Source) -> None:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", src.id):
        raise ValueError(f"{src.id}: id must be lowercase letters, digits and dashes")
    if src.kind not in KINDS:
        raise ValueError(f"{src.id}: unknown kind {src.kind!r}")
    if src.lang not in {"fr", "en"}:
        raise ValueError(f"{src.id}: lang must be fr or en")
    if src.kind == "wikipedia" and not src.wiki_title:
        raise ValueError(f"{src.id}: wikipedia sources need wiki_title")
    if src.kind != "wikipedia" and not src.url.startswith("https://"):
        raise ValueError(f"{src.id}: url must be https")
    if src.kind == "wp_json" and not src.link_prefix:
        raise ValueError(f"{src.id}: wp_json sources need link_prefix")
    if src.keep_sections:
        re.compile(src.keep_sections)


def check_vocabulary(sources: list[Source]) -> list[str]:
    """Warn about materials or garment types unknown to the ingestion vocabulary."""
    sys.path.insert(0, str(ROOT / "src"))
    try:
        from caremind.ingestion.vocabulary import GARMENT_TYPES, MATERIALS
    except ImportError:
        return ["caremind package not importable: vocabulary not checked"]
    warnings = []
    for src in sources:
        warnings += [
            f"{src.id}: unknown material {m!r}" for m in src.materials if m not in MATERIALS
        ]
        warnings += [
            f"{src.id}: unknown garment type {g!r}"
            for g in src.garment_type
            if g not in GARMENT_TYPES
        ]
    return warnings


# --------------------------------------------------------------------------------------------
# Markdown helpers (pure, unit-tested)
# --------------------------------------------------------------------------------------------


def normalize_headings(markdown: str) -> str:
    """Demote level-1 headings to level 2: the ingestion uses level 1 as the document title."""
    lines = []
    for line in markdown.splitlines():
        match = _HEADING_RE.match(line)
        if match and len(match.group(1)) == 1:
            line = f"## {match.group(2)}"
        lines.append(line)
    return "\n".join(lines)


BOILERPLATE_HEADINGS = re.compile(
    r"(?i)^(notes?( et r[ée]f[ée]rences)?|r[ée]f[ée]rences?|voir aussi|liens? externes?|"
    r"bibliographie|articles? connexes?|see also|external links|further reading)$"
)
_EDIT_LINK_RE = re.compile(r"\\?\[\s*(modifier \| modifier le code|modifier|edit)\s*\\?\]")


def clean_markdown(markdown: str) -> str:
    """Drop wiki edit links and reference/see-also sections (with their sub-sections)."""
    kept: list[str] = []
    drop_level: int | None = None
    for line in markdown.splitlines():
        match = _HEADING_RE.match(line)
        if match:
            level = len(match.group(1))
            if drop_level is not None and level <= drop_level:
                drop_level = None
            if drop_level is None and BOILERPLATE_HEADINGS.match(match.group(2).strip()):
                drop_level = level
        if drop_level is None:
            kept.append(_EDIT_LINK_RE.sub("", line).rstrip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


def filter_sections(markdown: str, pattern: str | None) -> str:
    """Keep the text before the first section heading, plus sections whose heading matches.

    A level-1 heading (the page title) does not end the introduction. A kept heading keeps
    its sub-sections. Without a pattern the markdown is returned as is.
    """
    if not pattern:
        return markdown
    regex = re.compile(pattern)
    kept: list[str] = []
    keep_level: int | None = None  # level of the heading currently being kept
    in_preamble = True
    for line in markdown.splitlines():
        match = _HEADING_RE.match(line)
        if match and len(match.group(1)) > 1:
            in_preamble = False
            level = len(match.group(1))
            if keep_level is not None and level <= keep_level:
                keep_level = None
            if keep_level is None and regex.search(match.group(2)):
                keep_level = level
        if in_preamble or keep_level is not None:
            kept.append(line)
    return "\n".join(kept).strip()


def pdf_text_to_markdown(text: str) -> str:
    """Turn raw PDF text into markdown: short all-caps lines become level-2 headings."""
    out: list[str] = []
    for raw in text.splitlines():
        line = re.sub(r"\s+", " ", raw).strip()
        if not line:
            if out and out[-1] != "":
                out.append("")
            continue
        letters = [c for c in line if c.isalpha()]
        is_heading = (
            3 <= len(letters) <= 60
            and len(line) <= 70
            and sum(c.isupper() for c in letters) / len(letters) > 0.8
            and not line.endswith((".", ","))
        )
        if is_heading:
            out += ["", f"## {line.title()}", ""]
        else:
            out.append(line)
    markdown = "\n".join(out)
    markdown = re.sub(r"(\w)-\n(\w)", r"\1\2", markdown)  # re-join hyphenated words
    return re.sub(r"\n{3,}", "\n\n", markdown).strip()


def slug_from_url(url: str) -> str:
    path = urllib.parse.urlparse(url).path.rstrip("/")
    slug = path.rsplit("/", 1)[-1] or "index"
    return re.sub(r"[^a-z0-9-]+", "-", slug.lower()).strip("-")


def front_matter(meta: dict[str, Any]) -> str:
    """Simple `key: value` front matter, as parsed by caremind.ingestion.markdown."""
    lines = ["---"]
    for key, value in meta.items():
        if value is None or value == [] or value == ():
            continue
        if isinstance(value, (list, tuple)):
            value = ", ".join(value)
        text = str(value).replace("\n", " ").strip()
        lines.append(f"{key}: {text}")
    lines.append("---")
    return "\n".join(lines) + "\n\n"


def render_document(
    src: Source, doc_id: str, title: str, url: str, body: str, collected_at: str
) -> str:
    meta = {
        "doc_id": doc_id,
        "title": title,
        "source_url": url,
        "language": src.lang,
        "collected_at": collected_at,
        "material": src.materials,
        "garment_type": src.garment_type,
        "brand": src.brand,
        "publisher": src.publisher,
        "license": src.license,
        "redistribute": str(src.redistribute).lower(),
        "topic": src.topic,
    }
    body = normalize_headings(body).strip()
    first = body.split("\n", 1)
    if first and first[0].strip("# ").strip().lower() == title.strip().lower():
        body = first[1].strip() if len(first) > 1 else ""  # drop a heading that repeats the title
    return front_matter(meta) + f"# {title}\n\n{body}\n"


# --------------------------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------------------------


@dataclass
class Fetcher:
    delay: float = 2.0
    timeout: float = 30.0
    _last: dict[str, float] = field(default_factory=dict)
    _robots: dict[str, urllib.robotparser.RobotFileParser | None] = field(default_factory=dict)

    def _wait(self, host: str) -> None:
        elapsed = time.monotonic() - self._last.get(host, 0.0)
        if elapsed < self.delay:
            time.sleep(self.delay - elapsed)
        self._last[host] = time.monotonic()

    def get(self, url: str) -> tuple[int, bytes, str]:
        host = urllib.parse.urlparse(url).netloc
        self._wait(host)
        req = urllib.request.Request(
            url, headers={"User-Agent": USER_AGENT, "Accept-Language": "fr,en"}
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.status, resp.read(), resp.headers.get_content_type()
        except urllib.error.HTTPError as err:
            return err.code, b"", ""

    def allowed(self, url: str) -> bool | None:
        """True/False per robots.txt; None when robots.txt could not be read (treated as no)."""
        parts = urllib.parse.urlparse(url)
        base = f"{parts.scheme}://{parts.netloc}"
        if base not in self._robots:
            parser = urllib.robotparser.RobotFileParser()
            try:
                status, body, _ = self.get(f"{base}/robots.txt")
            except (urllib.error.URLError, TimeoutError, OSError):
                self._robots[base] = None
            else:
                if status == 200:
                    parser.parse(body.decode("utf-8", "replace").splitlines())
                    self._robots[base] = parser
                elif status in (404, 410):
                    parser.parse([])  # no robots.txt: everything allowed
                    self._robots[base] = parser
                else:
                    self._robots[base] = None
        parser = self._robots[base]
        return None if parser is None else parser.can_fetch(USER_AGENT, url)


def html_to_markdown(content: bytes | str, url: str) -> str | None:
    import trafilatura  # imported lazily: only needed when collecting

    text = content.decode("utf-8", "replace") if isinstance(content, bytes) else content
    return trafilatura.extract(
        text,
        url=url,
        output_format="markdown",
        include_tables=True,
        include_links=False,
        include_images=False,
        favor_recall=True,
    )


def pdf_to_markdown(content: bytes) -> str:
    import io

    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(content))
    return pdf_text_to_markdown("\n".join(page.extract_text() or "" for page in reader.pages))


# --------------------------------------------------------------------------------------------
# Collection
# --------------------------------------------------------------------------------------------


@dataclass
class Result:
    source_id: str
    doc_id: str
    url: str
    status: str
    detail: str = ""
    http_status: int | None = None
    robots: str = ""
    sha256: str | None = None
    chars: int = 0

    def manifest_line(self, src: Source, collected_at: str) -> str:
        return json.dumps(
            {
                "source_id": self.source_id,
                "doc_id": self.doc_id,
                "url": self.url,
                "status": self.status,
                "detail": self.detail,
                "http_status": self.http_status,
                "robots": self.robots,
                "sha256": self.sha256,
                "chars": self.chars,
                "license": src.license,
                "redistribute": src.redistribute,
                "collected_at": collected_at,
            },
            ensure_ascii=False,
        )


class Collector:
    def __init__(self, fetcher: Fetcher, out_dir: Path = SOURCES_DIR, force: bool = False) -> None:
        self.fetcher = fetcher
        self.raw_dir = out_dir / "raw"
        self.docs_dir = out_dir / "docs"
        self.manifest = out_dir / "manifest.jsonl"
        self.force = force
        self.collected_at = datetime.now(UTC).date().isoformat()

    def run(self, sources: list[Source]) -> list[Result]:
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        results: list[Result] = []
        with self.manifest.open("a", encoding="utf-8") as manifest:
            for src in sources:
                try:
                    batch = self.collect(src)
                except Exception as exc:  # one bad source must not stop the run
                    batch = [
                        Result(src.id, src.doc_id, src.url, "error", f"{type(exc).__name__}: {exc}")
                    ]
                for res in batch:
                    manifest.write(res.manifest_line(src, self.collected_at) + "\n")
                    print(f"[{res.status:>10}] {res.doc_id} {res.detail}", flush=True)
                results.extend(batch)
        return results

    def collect(self, src: Source) -> list[Result]:
        if src.kind == "wp_json":
            return self._collect_wp_json(src)
        if src.kind == "wikipedia":
            return [self._collect_wikipedia(src)]
        return [self._collect_page(src, src.doc_id, src.url, src.title)]

    def _skip_existing(self, doc_id: str, url: str) -> Result | None:
        if not self.force and (self.docs_dir / f"{doc_id}.md").exists():
            return Result("", doc_id, url, "cached", "already collected (use --force)")
        return None

    def _robots(self, url: str) -> str:
        allowed = self.fetcher.allowed(url)
        return {True: "allowed", False: "disallowed", None: "unreadable"}[allowed]

    def _save(
        self, src: Source, doc_id: str, title: str, url: str, body: str, res: Result
    ) -> Result:
        body = filter_sections(clean_markdown(body), src.keep_sections)
        res.chars = len(body)
        if res.chars < MIN_CHARS:
            res.status, res.detail = (
                "too_short",
                f"{res.chars} chars extracted (cookie wall or JS page?)",
            )
            stale = self.docs_dir / f"{doc_id}.md"
            if stale.exists():  # a previous collection must not survive a failed re-collection
                stale.unlink()
                res.detail += "; previous version removed"
            return res
        doc = render_document(src, doc_id, title, url, body, self.collected_at)
        (self.docs_dir / f"{doc_id}.md").write_text(doc, encoding="utf-8")
        res.status = "ok"
        return res

    def _collect_page(self, src: Source, doc_id: str, url: str, title: str) -> Result:
        cached = self._skip_existing(doc_id, url)
        if cached:
            cached.source_id = src.id
            return cached
        res = Result(src.id, doc_id, url, "error", robots=self._robots(url))
        if res.robots != "allowed":
            res.status, res.detail = "skipped", f"robots.txt {res.robots}"
            return res
        code, body, ctype = self.fetcher.get(url)
        res.http_status = code
        if code != 200 or not body:
            res.status, res.detail = "http_error", f"HTTP {code}"
            return res
        res.sha256 = hashlib.sha256(body).hexdigest()
        is_pdf = src.kind == "pdf" or ctype == "application/pdf"
        (self.raw_dir / f"{doc_id}.{'pdf' if is_pdf else 'html'}").write_bytes(body)
        text = pdf_to_markdown(body) if is_pdf else html_to_markdown(body, url)
        if not text:
            res.detail = "no text extracted"
            return res
        return self._save(src, doc_id, title, url, text, res)

    def _collect_wikipedia(self, src: Source) -> Result:
        assert src.wiki_title
        base = f"https://{src.lang}.wikipedia.org"
        title = src.wiki_title
        page_url = f"{base}/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
        cached = self._skip_existing(src.doc_id, page_url)
        if cached:
            cached.source_id = src.id
            return cached
        res = Result(src.id, src.doc_id, page_url, "error", robots=self._robots(page_url))
        if res.robots != "allowed":
            res.status, res.detail = "skipped", f"robots.txt {res.robots}"
            return res
        code, body, _ = self.fetcher.get(page_url)
        if code == 404 and src.search:
            # Title guess was wrong: resolve it with the search API, if robots.txt allows it.
            found = self._wikipedia_search(base, src.search)
            if found:
                title = found
                page_url = f"{base}/wiki/{urllib.parse.quote(title.replace(' ', '_'))}"
                code, body, _ = self.fetcher.get(page_url)
                res.url, res.detail = page_url, f"title resolved by search: {title}"
        res.http_status = code
        if code != 200 or not body:
            res.status, res.detail = "http_error", f"HTTP {code} for {title}"
            return res
        res.sha256 = hashlib.sha256(body).hexdigest()
        (self.raw_dir / f"{src.doc_id}.html").write_bytes(body)
        text = html_to_markdown(body, page_url)
        if not text:
            res.detail = "no text extracted"
            return res
        return self._save(src, src.doc_id, src.title, page_url, text, res)

    def _wikipedia_search(self, base: str, query: str) -> str | None:
        params = urllib.parse.urlencode(
            {"action": "opensearch", "search": query, "limit": 1, "format": "json"}
        )
        url = f"{base}/w/api.php?{params}"
        if self.fetcher.allowed(url) is not True:
            return None
        code, body, _ = self.fetcher.get(url)
        if code != 200:
            return None
        titles = json.loads(body)[1]
        return titles[0] if titles else None

    def _collect_wp_json(self, src: Source) -> list[Result]:
        assert src.link_prefix
        robots = self._robots(src.url)
        if robots != "allowed":
            return [
                Result(
                    src.id, src.doc_id, src.url, "skipped", f"robots.txt {robots}", robots=robots
                )
            ]
        results: list[Result] = []
        page = 1
        while True:
            query = urllib.parse.urlencode(
                {"per_page": 100, "page": page, "_fields": "id,title,link,content,modified"}
            )
            code, body, _ = self.fetcher.get(f"{src.url}?{query}")
            if code != 200:
                break  # WordPress answers 400 past the last page
            items = json.loads(body)
            for item in items:
                link = item.get("link", "")
                if not link.startswith(src.link_prefix) or link.rstrip(
                    "/"
                ) == src.link_prefix.rstrip("/"):
                    continue
                doc_id = f"{src.doc_id}-{slug_from_url(link)}"
                cached = self._skip_existing(doc_id, link)
                if cached:
                    cached.source_id = src.id
                    results.append(cached)
                    continue
                res = Result(src.id, doc_id, link, "error", http_status=code, robots=robots)
                content = item.get("content", {}).get("rendered", "")
                res.sha256 = hashlib.sha256(content.encode()).hexdigest()
                (self.raw_dir / f"{doc_id}.html").write_text(content, encoding="utf-8")
                title = (
                    html.unescape(item.get("title", {}).get("rendered", "")).strip() or src.title
                )
                text = html_to_markdown(
                    f"<html><body><article>{content}</article></body></html>", link
                )
                if not text:
                    res.detail = "no text extracted"
                    results.append(res)
                    continue
                results.append(self._save(src, doc_id, title, link, text, res))
            if len(items) < 100:
                break
            page += 1
        if not results:
            results.append(
                Result(src.id, src.doc_id, src.url, "http_error", "no page under link_prefix")
            )
        return results


def is_orphan(doc_id: str, enabled_ids: set[str]) -> bool:
    """A collected document is an orphan when no enabled source produced it."""
    source_id = doc_id.removeprefix("src-")
    return not any(source_id == i or source_id.startswith(f"{i}-") for i in enabled_ids)


def prune_orphans(registry: list[Source], docs_dir: Path = SOURCES_DIR / "docs") -> list[str]:
    enabled_ids = {s.id for s in registry if s.enabled}
    removed = []
    for path in sorted(docs_dir.glob("*.md")):
        if is_orphan(path.stem, enabled_ids):
            path.unlink()
            removed.append(path.stem)
    return removed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--only", help="comma-separated source ids")
    parser.add_argument("--force", action="store_true", help="re-collect documents already on disk")
    parser.add_argument("--dry-run", action="store_true", help="validate the registry and stop")
    parser.add_argument(
        "--prune",
        action="store_true",
        help="delete collected documents of removed or disabled sources",
    )
    parser.add_argument(
        "--delay", type=float, default=2.0, help="seconds between requests to one host"
    )
    args = parser.parse_args(argv)

    registry = load_registry()
    for warning in check_vocabulary(registry):
        print(f"warning: {warning}")
    disabled = [s for s in registry if not s.enabled]
    sources = [s for s in registry if s.enabled]
    if args.only:
        wanted = set(args.only.split(","))
        unknown = wanted - {s.id for s in sources}
        if unknown:
            parser.error(f"unknown or disabled source ids: {sorted(unknown)}")
        sources = [s for s in sources if s.id in wanted]
    shareable = sum(s.redistribute for s in sources)
    print(
        f"{len(sources)} sources to collect ({shareable} redistributable), "
        f"{len(disabled)} disabled in the registry"
    )
    if args.prune:
        removed = prune_orphans(registry)
        print(f"pruned {len(removed)} documents no longer in the registry: {removed}")
    if args.dry_run:
        return 0

    results = Collector(Fetcher(delay=args.delay), force=args.force).run(sources)
    counts: dict[str, int] = {}
    for res in results:
        counts[res.status] = counts.get(res.status, 0) + 1
    print("summary:", ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    print(f"documents in {SOURCES_DIR / 'docs'}: {len(list((SOURCES_DIR / 'docs').glob('*.md')))}")
    return 0 if counts.get("ok", 0) + counts.get("cached", 0) > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
