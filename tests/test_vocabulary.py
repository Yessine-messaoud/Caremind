from caremind.ingestion.vocabulary import detect_garment_types, detect_materials


def test_detects_french_and_english_materials() -> None:
    assert detect_materials("Comment laver mon pull en Mérinos ?") == ["merino"]
    assert detect_materials("cracked leather and suede boots") == ["leather", "suede"]
    assert detect_materials("Élasthanne et polyamide") == ["nylon", "elastane"]


def test_detects_garments_with_plurals_and_compounds() -> None:
    assert detect_garment_types("mes pulls et mes t-shirts") == ["sweater", "t-shirt"]
    assert detect_garment_types("un maillot de bain") == ["swimwear"]
    assert detect_garment_types("my jeans") == ["jeans"]


def test_no_partial_word_matches() -> None:
    assert detect_materials("linge propre, lingerie") == []
    assert detect_garment_types("pullman, robert") == []
