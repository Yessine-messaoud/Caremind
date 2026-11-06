"""PostgreSQL connection helpers."""

from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
from pgvector.psycopg import register_vector

from caremind.config import get_settings


@contextmanager
def get_connection(database_url: str | None = None) -> Iterator[psycopg.Connection]:
    """Open a connection with the pgvector type registered.

    The `vector` extension must already exist (see `caremind.db.init`).
    """
    url = database_url or get_settings().database_url
    with psycopg.connect(url) as conn:
        register_vector(conn)
        yield conn
