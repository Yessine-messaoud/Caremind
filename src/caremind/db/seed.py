"""Load the fictional providers seed."""

from pathlib import Path

import psycopg


def seed_providers(database_url: str, seed_path: Path) -> int:
    """Replace the providers table content with the seed file. Returns the row count."""
    with psycopg.connect(database_url) as conn:
        conn.execute(seed_path.read_text(encoding="utf-8").encode())
        row = conn.execute("SELECT count(*) FROM providers").fetchone()
    return int(row[0]) if row else 0
