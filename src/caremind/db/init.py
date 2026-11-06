"""Create the database schema: `python -m caremind.db.init`."""

from pathlib import Path

import psycopg

from caremind.config import get_settings

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def render_schema(embedding_dim: int) -> str:
    """Return the schema SQL with the embedding dimension substituted."""
    return SCHEMA_PATH.read_text(encoding="utf-8").format(embedding_dim=embedding_dim)


def init_db(database_url: str | None = None, embedding_dim: int | None = None) -> None:
    settings = get_settings()
    sql = render_schema(embedding_dim or settings.embedding_dim)
    # Plain connection: the vector type cannot be registered before the extension exists.
    with psycopg.connect(database_url or settings.database_url) as conn:
        conn.execute(sql.encode())


if __name__ == "__main__":
    init_db()
    print("Schema initialized.")
