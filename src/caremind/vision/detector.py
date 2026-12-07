"""Care symbols from a trained YOLO detector, combined with the vision model's composition.

The vision LLM reads text (fibre composition) well but symbols poorly; a small detector
trained on care-symbol boxes does the opposite. `HybridLabelReader` takes the composition from
the first and the symbols from the second. Ultralytics is imported lazily (extra
`vision-train`), so the rest of the project does not need torch.
"""

import base64
import io
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel

from caremind.vision.labels import CareSymbol, RawLabel, parse_label
from caremind.vision.reader import LabelReader, LabelReaderResult, decode_image


class Detection(BaseModel):
    code: str
    confidence: float
    # Normalised xyxy box, for display and debugging.
    box: tuple[float, float, float, float]


class SymbolDetector(Protocol):
    def detect(self, image: bytes) -> list[Detection]: ...


def detections_to_codes(detections: Sequence[Detection], min_confidence: float) -> list[str]:
    """Codes above the threshold, most confident first (parse_label keeps one per family)."""
    kept = [d for d in detections if d.confidence >= min_confidence]
    kept.sort(key=lambda d: -d.confidence)
    codes: list[str] = []
    for d in kept:
        if d.code not in codes:
            codes.append(d.code)
    return codes


class YoloSymbolDetector:
    def __init__(self, weights: Path, *, imgsz: int = 640, device: str | None = None) -> None:
        from ultralytics import YOLO  # type: ignore[attr-defined,unused-ignore]

        self._model: Any = YOLO(str(weights))
        self._imgsz = imgsz
        self._device = device
        self.names: dict[int, str] = dict(self._model.names)

    def detect(self, image: bytes) -> list[Detection]:
        from PIL import Image

        with Image.open(io.BytesIO(image)) as img:
            rgb = img.convert("RGB")
        results = self._model.predict(
            rgb, imgsz=self._imgsz, conf=0.01, device=self._device, verbose=False
        )
        detections: list[Detection] = []
        for result in results:
            boxes = result.boxes
            for cls, conf, xyxyn in zip(
                boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxyn.tolist(), strict=True
            ):
                detections.append(
                    Detection(
                        code=self.names[int(cls)],
                        confidence=float(conf),
                        box=(xyxyn[0], xyxyn[1], xyxyn[2], xyxyn[3]),
                    )
                )
        return detections


class HybridLabelReader:
    """Composition from a vision LLM (optional), symbols from the detector."""

    def __init__(
        self,
        detector: SymbolDetector,
        symbols: Mapping[str, CareSymbol],
        *,
        text_reader: LabelReader | None = None,
        min_confidence: float = 0.5,
        max_image_bytes: int = 8_000_000,
        model_name: str = "yolo",
    ) -> None:
        self.detector = detector
        self.symbols = symbols
        self.text_reader = text_reader
        self.min_confidence = min_confidence
        self.max_image_bytes = max_image_bytes
        self.model_name = model_name

    def read(self, image_b64: str) -> LabelReaderResult:
        payload = decode_image(image_b64, self.max_image_bytes)
        codes = detections_to_codes(
            self.detector.detect(base64.b64decode(payload)), self.min_confidence
        )
        if self.text_reader is None:
            base = LabelReaderResult(reading=parse_label(RawLabel(), self.symbols), model="")
        else:
            base = self.text_reader.read(payload)
        raw = RawLabel(symbols=codes)
        symbol_reading = parse_label(raw, self.symbols)
        reading = base.reading.model_copy(
            update={
                "symbols": symbol_reading.symbols,
                "unknown_symbols": symbol_reading.unknown_symbols,
            }
        )
        model = f"{base.model}+{self.model_name}" if base.model else self.model_name
        return LabelReaderResult(
            reading=reading,
            model=model,
            input_tokens=base.input_tokens,
            output_tokens=base.output_tokens,
        )
