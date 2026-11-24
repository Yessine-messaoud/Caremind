"""Read a care label photo with a free local vision model (Ollama, e.g. qwen2.5vl)."""

import base64
import binascii
import logging
import re
from collections.abc import Mapping
from typing import Any, Literal, Protocol

import httpx
from pydantic import BaseModel, ValidationError

from caremind.config import Settings
from caremind.generation.prompts import load_prompt
from caremind.vision.labels import (
    INNER_LINES,
    SHAPES,
    CareSymbol,
    LabelReading,
    RawLabel,
    load_care_symbols,
    parse_label,
)

logger = logging.getLogger(__name__)

_DATA_URL_RE = re.compile(r"^data:image/[\w.+-]+;base64,", re.IGNORECASE)
# PNG, JPEG, WEBP and GIF signatures: what vision models accept.
_IMAGE_MAGIC = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"RIFF", b"GIF8")


class InvalidImageError(ValueError):
    """The image is not valid base64, not a supported format, or too large."""


class LabelReaderResult(BaseModel):
    reading: LabelReading
    model: str
    input_tokens: int = 0
    output_tokens: int = 0


class LabelReader(Protocol):
    @property
    def symbols(self) -> Mapping[str, CareSymbol]:
        """The care symbol catalogue the reader maps its output to."""
        ...

    def read(self, image_b64: str) -> LabelReaderResult: ...


def decode_image(image: str, max_bytes: int) -> str:
    """Validate a base64 image (optionally a data URL) and return plain base64."""
    payload = _DATA_URL_RE.sub("", image.strip())
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise InvalidImageError("The image must be base64-encoded.") from exc
    if len(raw) > max_bytes:
        raise InvalidImageError(f"The image is larger than {max_bytes // 1_000_000} MB.")
    if not raw.startswith(_IMAGE_MAGIC):
        raise InvalidImageError("Unsupported image format (PNG, JPEG, WEBP or GIF expected).")
    return payload


SymbolFormat = Literal["codes", "describe"]
# How each label prompt asks for symbols: catalogue codes (v1) or descriptions (v2).
PROMPT_SYMBOL_FORMAT: dict[str, SymbolFormat] = {"v1": "codes", "v2": "describe"}

SYMBOL_DETAIL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "shape": {"enum": list(SHAPES)},
        "crossed": {"type": "boolean"},
        "number": {"type": ["integer", "null"]},
        "letter": {"type": ["string", "null"]},
        "dots": {"type": "integer", "minimum": 0, "maximum": 3},
        "bars": {"type": "integer", "minimum": 0, "maximum": 2},
        "lines": {"enum": list(INNER_LINES)},
    },
    "required": ["shape", "crossed", "number", "letter", "dots", "bars", "lines"],
}


def label_schema(codes: list[str], symbol_format: SymbolFormat = "codes") -> dict[str, Any]:
    """JSON schema constraining the vision model's output."""
    symbols: dict[str, Any] = (
        {"symbols": {"type": "array", "items": {"enum": codes}}}
        if symbol_format == "codes"
        else {"symbol_details": {"type": "array", "items": SYMBOL_DETAIL_SCHEMA}}
    )
    return {
        "type": "object",
        "properties": {
            "composition": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "percent": {"type": ["number", "null"]},
                    },
                    "required": ["name", "percent"],
                },
            },
            **symbols,
            "text": {"type": "string"},
        },
        "required": ["composition", *symbols, "text"],
    }


def symbol_catalogue(symbols: Mapping[str, CareSymbol]) -> str:
    return "\n".join(f"- {s.code}: {s.name} — {s.meaning}" for s in symbols.values())


class OllamaLabelReader:
    def __init__(
        self,
        model: str,
        symbols: Mapping[str, CareSymbol],
        *,
        prompt_version: str = "v1",
        base_url: str = "http://localhost:11434",
        num_ctx: int = 4096,
        timeout_s: float = 300.0,
        keep_alive: str | None = None,
        max_image_bytes: int = 8_000_000,
        http: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self.symbols = symbols
        self.prompt_version = prompt_version
        self.num_ctx = num_ctx
        self.keep_alive = keep_alive
        self.max_image_bytes = max_image_bytes
        self.symbol_format = PROMPT_SYMBOL_FORMAT.get(prompt_version, "describe")
        self._schema = label_schema(list(symbols), self.symbol_format)
        self._http = http or httpx.Client(base_url=base_url, timeout=timeout_s)

    def read(self, image_b64: str) -> LabelReaderResult:
        image = decode_image(image_b64, self.max_image_bytes)
        system = load_prompt("label", self.prompt_version, "system")
        user = load_prompt("label", self.prompt_version, "user").format(
            catalogue=symbol_catalogue(self.symbols)
        )
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user, "images": [image]},
            ],
            "stream": False,
            "format": self._schema,
            "options": {"temperature": 0.0, "num_ctx": self.num_ctx, "num_predict": 1024},
        }
        if self.keep_alive is not None:
            payload["keep_alive"] = self.keep_alive
        response = self._http.post("/api/chat", json=payload)
        response.raise_for_status()
        data = response.json()
        text = data["message"]["content"]
        try:
            raw = RawLabel.model_validate_json(text)
        except ValidationError:
            logger.warning("Vision model returned invalid JSON: %.200s", text)
            raw = RawLabel()
        return LabelReaderResult(
            reading=parse_label(raw, self.symbols),
            model=data.get("model", self.model),
            input_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
        )


def get_label_reader(settings: Settings) -> LabelReader:
    text_reader = get_text_label_reader(settings)
    if settings.vision_symbol_detector is None:
        return text_reader
    from caremind.vision.detector import HybridLabelReader, YoloSymbolDetector

    detector = YoloSymbolDetector(
        settings.vision_symbol_detector, imgsz=settings.vision_detector_imgsz
    )
    return HybridLabelReader(
        detector,
        text_reader.symbols,
        text_reader=text_reader,
        min_confidence=settings.vision_detector_min_confidence,
        max_image_bytes=settings.max_image_bytes,
        model_name=settings.vision_symbol_detector.parent.parent.name,
    )


def get_text_label_reader(settings: Settings) -> OllamaLabelReader:
    return OllamaLabelReader(
        model=settings.vision_model,
        symbols=load_care_symbols(settings.care_symbols_path),
        prompt_version=settings.vision_prompt_version,
        base_url=settings.ollama_base_url,
        num_ctx=settings.vision_num_ctx,
        timeout_s=settings.llm_timeout_s,
        keep_alive=settings.vision_keep_alive,
        max_image_bytes=settings.max_image_bytes,
    )
