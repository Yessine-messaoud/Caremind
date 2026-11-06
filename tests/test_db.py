import pytest

from caremind.db.connection import get_connection
from caremind.db.init import init_db, render_schema


def test_render_schema_substitutes_dimension() -> None:
    sql = render_schema(384)
    assert "vector(384)" in sql
    assert "{embedding_dim}" not in sql
    assert "DEFAULT '{}'" in sql


@pytest.mark.integration
def test_init_db_is_idempotent(database_url: str) -> None:
    init_db(database_url)
    init_db(database_url)
    with get_connection(database_url) as conn:
        rows = conn.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'public' ORDER BY table_name"
        ).fetchall()
    tables = {r[0] for r in rows}
    assert {"documents", "chunks", "providers"} <= tables


@pytest.mark.integration
def test_lexical_vector_uses_language_config(database_url: str) -> None:
    init_db(database_url)
    with get_connection(database_url) as conn:
        conn.execute(
            "INSERT INTO documents (doc_id, title, source_file, language, collected_at) "
            "VALUES ('t_doc', 'Test', 'test.md', 'fr', now())"
        )
        conn.execute(
            "INSERT INTO chunks (chunk_id, doc_id, chunk_index, section, content, language) "
            "VALUES ('t_doc#0', 't_doc', 0, 'Lavage', 'Laver les pulls à la main', 'fr')"
        )
        hit = conn.execute(
            "SELECT count(*) FROM chunks WHERE tsv @@ plainto_tsquery('french', 'pull lavé')"
        ).fetchone()
        conn.rollback()
    assert hit is not None
    assert hit[0] == 1
