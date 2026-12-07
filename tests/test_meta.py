from caremind.api.meta import build_meta
from caremind.config import Settings
from caremind.generation.answer import excerpt
from caremind.vision.labels import load_care_symbols


def test_build_meta_symbols_used_only_when_vision_is_on() -> None:
    settings = Settings(_env_file=None, vision_enabled=False, vision_use_symbols=True)
    symbols = load_care_symbols(settings.care_symbols_path)
    meta = build_meta(settings, ["Paris"], symbols)
    assert not meta.vision_symbols_used
    assert meta.cities == ["Paris"]
    assert len(meta.symbols) == len(symbols)
    on = Settings(_env_file=None, vision_enabled=True, vision_use_symbols=True)
    assert build_meta(on, [], symbols).vision_symbols_used


def test_excerpt_collapses_spaces_and_cuts_on_a_word() -> None:
    assert excerpt("a\n\n b  c") == "a b c"
    assert excerpt("alpha beta gamma", limit=12) == "alpha beta …"
