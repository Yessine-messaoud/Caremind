"""Create the database schema: `python -m caremind.db.init [--reset]`."""

import argparse
from pathlib import Path

import psycopg

from caremind.config import get_settings

SCHEMA_PATH = Path(__file__).with_name("schema.sql")
DROP_SQL = "DROP TABLE IF EXISTS chunks, documents, providers CASCADE;"


def render_schema(embedding_dim: int) -> str:
    """Return the schema SQL with the embedding dimension substituted."""
    return SCHEMA_PATH.read_text(encoding="utf-8").format(embedding_dim=embedding_dim)


def init_db(
    database_url: str | None = None, embedding_dim: int | None = None, reset: bool = False
) -> None:
    """Create tables if missing. `reset=True` drops them first (needed after changing
    the embedding dimension)."""
    settings = get_settings()
    sql = render_schema(embedding_dim or settings.embedding_dim)
    # Plain connection: the vector type cannot be registered before the extension exists.
    with psycopg.connect(database_url or settings.database_url) as conn:
        if reset:
            conn.execute(DROP_SQL)
        conn.execute(sql.encode())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reset", action="store_true", help="drop all tables first")
    args = parser.parse_args()
    init_db(reset=args.reset)
    print("Schema initialized." + (" (tables were reset)" if args.reset else ""))


if __name__ == "__main__":
    main()
