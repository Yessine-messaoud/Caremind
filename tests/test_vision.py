import base64
import json
from pathlib import Path

import httpx
import pytest

from caremind.agent import CareAgent, Router, ToolBox
from caremind.config import Settings
from caremind.retrieval.models import Filters
from caremind.vision.labels import (
    CareSymbol,
    LabelReading,
    RawFibre,
    RawLabel,
    RawSymbol,
    canonical_material,
    label_chunk,
    label_filters,
    label_query,
    load_care_symbols,
    merge_filters,
    parse_label,
    symbol_code,
)
from caremind.vision.reader import (
    InvalidImageError,
    LabelReaderResult,
    OllamaLabelReader,
    decode_image,
    label_schema,
)
from tests.conftest import FakeRetriever, ScriptedLLM, make_chunk

SYMBOLS = load_care_symbols(Path("data/care_symbols.json"))
PNG_B64 = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32).decode()
SETTINGS = Settings(_env_file=None, use_filters=True)


def _raw(**kw: object) -> RawLabel:
    return RawLabel.model_validate(kw)


def test_care_symbols_catalogue_is_complete() -> None:
    assert len(SYMBOLS) == 34
    assert {"wash_30", "iron_no", "dryclean_p", "tumble_dry_no"} <= set(SYMBOLS)


@pytest.mark.parametrize(
    ("printed", "expected"),
    [
        ("Laine vierge", "wool"),
        ("POLYAMIDE", "nylon"),
        ("Élasthanne", "elastane"),
        ("Cotton", "cotton"),
        ("Acrylique", None),
    ],
)
def test_canonical_material(printed: str, expected: str | None) -> None:
    assert canonical_material(printed) == expected


def test_parse_label_maps_merges_and_sorts() -> None:
    raw = _raw(
        composition=[
            {"name": "Polyamide", "percent": 20},
            {"name": "Laine", "percent": 70},
            {"name": "Laine vierge", "percent": 10},
            {"name": "Acrylique", "percent": 5},
            {"name": "Soie", "percent": 250},
        ],
        symbols=["wash_30", "wash_40", "iron_low", "dryclean_p", "wetclean_w", "bogus", "iron_low"],
        text=" Made in Italy ",
    )
    reading = parse_label(raw, SYMBOLS)
    assert [(f.material, f.percent) for f in reading.composition] == [
        ("wool", 80.0),
        ("nylon", 20.0),
        ("silk", None),  # impossible percentage dropped, fibre kept
    ]
    # One washing symbol only (the first); professional care may carry two.
    assert reading.symbols == ["wash_30", "iron_low", "dryclean_p", "wetclean_w"]
    assert reading.unknown_symbols == ["bogus"]
    assert reading.unknown_materials == ["Acrylique"]
    assert reading.text == "Made in Italy"
    assert not reading.is_empty


def test_empty_reading() -> None:
    assert parse_label(_raw(composition=[{"name": "???", "percent": None}]), SYMBOLS).is_empty


def test_label_filters_keep_main_fibres_and_merge() -> None:
    reading = parse_label(
        _raw(
            composition=[
                {"name": "Coton", "percent": 95},
                {"name": "Élasthanne", "percent": 5},
                {"name": "Lin", "percent": None},
            ]
        ),
        SYMBOLS,
    )
    assert label_filters(reading) == ["cotton", "linen"]
    merged = merge_filters(Filters(material=["linen", "denim"]), label_filters(reading))
    assert merged.material == ["linen", "denim", "cotton"]


def test_label_query_and_chunk() -> None:
    reading = parse_label(
        _raw(
            composition=[{"name": "Laine", "percent": 80}, {"name": "Polyamide", "percent": 20}],
            symbols=["wash_hand", "iron_no"],
        ),
        SYMBOLS,
    )
    assert label_query("Comment le laver ?", reading, "fr") == ("Comment le laver ? (laine, nylon)")
    assert label_query("How to wash it?", reading, "en") == "How to wash it? (wool, nylon)"
    chunk = label_chunk(reading, SYMBOLS, "fr")
    assert chunk.doc_id == "label-photo"
    assert chunk.content.startswith("Composition : 80 % laine, 20 % nylon")
    assert SYMBOLS["wash_hand"].meaning in chunk.content
    assert SYMBOLS["iron_no"].meaning in chunk.content
    assert "à vérifier sur l'étiquette" in chunk.content
    assert "priment sur les conseils généraux" in chunk.content
    assert chunk.material == ["wool", "nylon"]


def test_decode_image() -> None:
    assert decode_image(PNG_B64, 1000) == PNG_B64
    assert decode_image(f"data:image/png;base64,{PNG_B64}", 1000) == PNG_B64
    with pytest.raises(InvalidImageError, match="base64"):
        decode_image("not base64 !!", 1000)
    with pytest.raises(InvalidImageError, match="format"):
        decode_image(base64.b64encode(b"hello world").decode(), 1000)
    with pytest.raises(InvalidImageError, match="larger"):
        decode_image(PNG_B64, 10)


def test_label_schema_restricts_symbols() -> None:
    schema = label_schema(["wash_30", "iron_no"])
    assert schema["properties"]["symbols"]["items"]["enum"] == ["wash_30", "iron_no"]


def _ollama(content: str, seen: list[dict[str, object]]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        body = {"model": "vl", "message": {"content": content}, "prompt_eval_count": 900}
        return httpx.Response(200, json=body)

    return httpx.Client(base_url="http://t", transport=httpx.MockTransport(handler))


def test_ollama_label_reader_sends_image_and_schema() -> None:
    seen: list[dict[str, object]] = []
    reply = json.dumps(
        {"composition": [{"name": "Laine", "percent": 100}], "symbols": ["wash_30"], "text": ""}
    )
    reader = OllamaLabelReader("vl", SYMBOLS, http=_ollama(reply, seen), keep_alive="2m")
    result = reader.read(f"data:image/png;base64,{PNG_B64}")
    assert result.reading.materials == ["wool"]
    assert result.reading.symbols == ["wash_30"]
    assert result.input_tokens == 900
    payload = seen[0]
    messages = payload["messages"]
    assert isinstance(messages, list)
    assert messages[1]["images"] == [PNG_B64]
    assert "wash_30: Bassine 30" in messages[1]["content"]
    assert payload["keep_alive"] == "2m"
    assert isinstance(payload["format"], dict)


def test_ollama_label_reader_tolerates_invalid_json() -> None:
    reader = OllamaLabelReader("vl", SYMBOLS, http=_ollama("oops", []))
    assert reader.read(PNG_B64).reading.is_empty


class FakeLabelReader:
    def __init__(self, reading: LabelReading) -> None:
        self.symbols: dict[str, CareSymbol] = SYMBOLS
        self.reading = reading
        self.images: list[str] = []

    def read(self, image_b64: str) -> LabelReaderResult:
        self.images.append(image_b64)
        return LabelReaderResult(reading=self.reading, model="fake-vl", input_tokens=50)


def _label_agent(
    reading: LabelReading,
    answer: str = "Lavage à la main [1], comme la laine [2].",
    settings: Settings = SETTINGS,
) -> tuple[CareAgent, ScriptedLLM, FakeRetriever]:
    llm = ScriptedLLM('{"route": "care"}', answer)
    retriever = FakeRetriever([make_chunk(1)])
    tools = ToolBox(retriever, settings, label_reader=FakeLabelReader(reading))
    return CareAgent(Router(llm), tools, llm, settings), llm, retriever


WOOL_HAND_WASH = _raw(composition=[{"name": "Laine", "percent": 100}], symbols=["wash_hand"])


def test_symbols_stay_out_of_the_answer_by_default() -> None:
    agent, llm, _ = _label_agent(parse_label(WOOL_HAND_WASH, SYMBOLS))
    agent.ask("Comment entretenir ce pull ?", image=PNG_B64)
    prompt = llm.answer_messages[0][-1].content
    assert "Composition : 100 % laine" in prompt
    assert SYMBOLS["wash_hand"].meaning not in prompt


def test_symbols_used_when_enabled() -> None:
    settings = Settings(_env_file=None, use_filters=True, vision_use_symbols=True)
    agent, llm, _ = _label_agent(parse_label(WOOL_HAND_WASH, SYMBOLS), settings=settings)
    agent.ask("Comment entretenir ce pull ?", image=PNG_B64)
    assert SYMBOLS["wash_hand"].meaning in llm.answer_messages[0][-1].content


def test_symbols_only_reading_is_refused_when_symbols_are_off() -> None:
    reading = parse_label(_raw(symbols=["wash_30"]), SYMBOLS)
    agent, llm, _ = _label_agent(reading)
    assert agent.ask("Comment le laver ?", image=PNG_B64).refused
    assert llm.answer_calls == 0


def test_label_route_reads_filters_searches_and_cites_label() -> None:
    reading = parse_label(
        _raw(composition=[{"name": "Laine", "percent": 100}], symbols=["wash_hand"]), SYMBOLS
    )
    agent, llm, retriever = _label_agent(reading)
    result = agent.ask("Comment entretenir ce pull ?", image=PNG_B64)
    assert result.route == "label"
    assert llm.schema_calls == 0  # no router call for photos
    assert [s.name for s in result.trace] == ["tool:read_label", "tool:rag_search", "generate"]
    assert result.trace[0].details["symbols"] == ["wash_hand"]
    assert retriever.queries[0][0] == "Comment entretenir ce pull ? (laine)"
    filters = retriever.filters[0]
    assert filters is not None
    assert filters.material == ["wool"]
    assert [c.doc_id for c in result.citations] == ["label-photo", "doc"]


def test_unreadable_label_is_refused_without_llm() -> None:
    agent, llm, retriever = _label_agent(LabelReading())
    result = agent.ask("Que dit cette étiquette ?", image=PNG_B64)
    assert result.refused
    assert result.route == "label"
    assert "photo plus nette" in result.answer
    assert llm.answer_calls == 0
    assert retriever.queries == []


def test_raw_fibre_percent_is_optional() -> None:
    assert RawFibre(name="Coton").percent is None


@pytest.mark.parametrize(
    ("detail", "code"),
    [
        ({"shape": "tub", "number": 30, "bars": 1}, "wash_30_gentle"),
        ({"shape": "tub", "number": 38}, "wash_40"),
        ({"shape": "tub", "number": 95, "bars": 2}, "wash_95"),
        ({"shape": "tub", "number": 60, "crossed": True}, "wash_no"),
        ({"shape": "hand_in_tub"}, "wash_hand"),
        ({"shape": "tub"}, None),
        ({"shape": "triangle"}, "bleach_any"),
        ({"shape": "triangle", "lines": "diagonal"}, "bleach_non_chlorine"),
        ({"shape": "triangle", "crossed": True}, "bleach_no"),
        ({"shape": "square_with_circle", "dots": 1}, "tumble_dry_low"),
        ({"shape": "square_with_circle", "dots": 2}, "tumble_dry_normal"),
        ({"shape": "square_with_circle", "crossed": True}, "tumble_dry_no"),
        ({"shape": "square", "lines": "horizontal"}, "dry_flat"),
        ({"shape": "square", "lines": "curved_top"}, "dry_line"),
        ({"shape": "square", "lines": "vertical"}, "dry_drip"),
        ({"shape": "square"}, None),
        ({"shape": "iron", "dots": 2}, "iron_medium"),
        ({"shape": "iron", "crossed": True}, "iron_no"),
        ({"shape": "iron"}, None),
        ({"shape": "circle", "letter": "p"}, "dryclean_p"),
        ({"shape": "circle", "letter": "P", "bars": 1}, "dryclean_p_gentle"),
        ({"shape": "circle", "letter": "W"}, "wetclean_w"),
        ({"shape": "circle", "letter": "W", "crossed": True}, "wetclean_no"),
        ({"shape": "circle", "crossed": True}, "dryclean_no"),
    ],
)
def test_symbol_code(detail: dict[str, object], code: str | None) -> None:
    assert symbol_code(RawSymbol.model_validate(detail), SYMBOLS) == code


def test_parse_label_maps_symbol_details() -> None:
    raw = _raw(
        composition=[{"name": "Laine mérinos / Merino wool", "percent": 100}],
        symbol_details=[
            {"shape": "tub", "number": 30, "bars": 1},
            {"shape": "iron", "dots": 0},
        ],
    )
    reading = parse_label(raw, SYMBOLS)
    assert reading.materials == ["merino"]
    assert reading.symbols == ["wash_30_gentle"]
    assert reading.unknown_symbols == ['{"shape":"iron"}']


def test_describe_schema() -> None:
    schema = label_schema(["wash_30"], "describe")
    assert "symbol_details" in schema["required"]
    assert "symbols" not in schema["properties"]
