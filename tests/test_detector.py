import base64
from pathlib import Path

from caremind.config import Settings
from caremind.vision.detector import Detection, HybridLabelReader, detections_to_codes
from caremind.vision.labels import FibreShare, LabelReading, load_care_symbols
from caremind.vision.reader import LabelReaderResult, OllamaLabelReader, get_label_reader

SYMBOLS = load_care_symbols(Path("data/care_symbols.json"))
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
PNG_B64 = base64.b64encode(PNG).decode()
BOX = (0.1, 0.1, 0.2, 0.2)


class FakeDetector:
    def __init__(self, detections: list[Detection]) -> None:
        self.detections = detections
        self.seen: list[bytes] = []

    def detect(self, image: bytes) -> list[Detection]:
        self.seen.append(image)
        return self.detections


class FakeTextReader:
    symbols = SYMBOLS

    def read(self, image_b64: str) -> LabelReaderResult:
        reading = LabelReading(
            composition=[FibreShare(material="wool", percent=100)],
            symbols=["bleach_any"],  # the LLM's (unreliable) symbols must be replaced
        )
        return LabelReaderResult(reading=reading, model="qwen", input_tokens=10, output_tokens=5)


def _det(code: str, confidence: float) -> Detection:
    return Detection(code=code, confidence=confidence, box=BOX)


def test_detections_to_codes_filters_sorts_and_dedupes() -> None:
    detections = [_det("iron_low", 0.6), _det("wash_30", 0.9), _det("iron_low", 0.7)]
    detections.append(_det("bleach_no", 0.2))
    assert detections_to_codes(detections, 0.5) == ["wash_30", "iron_low"]


def test_hybrid_reader_takes_composition_from_llm_and_symbols_from_detector() -> None:
    detector = FakeDetector([_det("bleach_no", 0.9), _det("wash_30", 0.8)])
    reader = HybridLabelReader(detector, SYMBOLS, text_reader=FakeTextReader())
    result = reader.read(f"data:image/png;base64,{PNG_B64}")
    assert detector.seen == [PNG]
    assert result.reading.materials == ["wool"]
    assert result.reading.symbols == ["bleach_no", "wash_30"]
    assert result.model == "qwen+yolo"
    assert (result.input_tokens, result.output_tokens) == (10, 5)


def test_hybrid_reader_keeps_the_most_confident_symbol_per_family() -> None:
    detector = FakeDetector([_det("wash_40", 0.6), _det("wash_30", 0.95)])
    result = HybridLabelReader(detector, SYMBOLS).read(PNG_B64)
    assert result.reading.symbols == ["wash_30"]
    assert result.reading.composition == []
    assert result.model == "yolo"


def test_hybrid_reader_reports_codes_unknown_to_the_catalogue() -> None:
    detector = FakeDetector([_det("steam_no", 0.9)])
    result = HybridLabelReader(detector, SYMBOLS).read(PNG_B64)
    assert result.reading.symbols == []
    assert result.reading.unknown_symbols == ["steam_no"]


def test_label_reader_factory_without_detector_is_the_llm_reader() -> None:
    settings = Settings(_env_file=None)
    assert settings.vision_symbol_detector is None
    assert isinstance(get_label_reader(settings), OllamaLabelReader)
