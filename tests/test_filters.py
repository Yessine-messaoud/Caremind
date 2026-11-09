from caremind.retrieval.filters import extract_filters, filter_sql
from caremind.retrieval.models import Filters


def test_extract_filters_from_french_question() -> None:
    filters = extract_filters("Comment laver mon pull en mérinos ?")
    assert filters.material == ["merino"]
    assert filters.garment_type == ["sweater"]
    assert not filters.is_empty


def test_garment_only_question_has_no_hard_filter() -> None:
    filters = extract_filters("Mon jean est troué")
    assert filters.garment_type == ["jeans"]
    assert filters.is_empty


def test_filter_sql() -> None:
    assert filter_sql(None) == ("", {})
    assert filter_sql(Filters(garment_type=["jeans"])) == ("", {})
    sql, params = filter_sql(Filters(material=["wool"], brand="Acme"))
    assert "c.material && %(f_material)s::text[]" in sql
    assert "cardinality(c.material) = 0" in sql
    assert params == {"f_material": ["wool"], "f_brand": "Acme"}
    assert sql.startswith(" AND ")
