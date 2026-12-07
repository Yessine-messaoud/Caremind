"""Load the providers table: real businesses from OpenStreetMap or the fictional seed."""

import json
from pathlib import Path
from typing import Any

import psycopg

OSM_COLUMNS = (
    "name",
    "service_type",
    "city",
    "address",
    "latitude",
    "longitude",
    "website",
    "opening_hours",
    "price_min_eur",
    "price_max_eur",
    "lead_time_days",
    "materials",
    "materials_inferred",
    "is_fictional",
    "source",
    "source_id",
)


def seed_providers(database_url: str, seed_path: Path) -> int:
    """Replace the providers table content with the seed file. Returns the row count."""
    with psycopg.connect(database_url) as conn:
        conn.execute(seed_path.read_text(encoding="utf-8").encode())
        row = conn.execute("SELECT count(*) FROM providers").fetchone()
    return int(row[0]) if row else 0


def osm_row(record: dict[str, Any]) -> tuple[Any, ...]:
    """One line of scripts/collect_providers_osm.py output, as a providers row."""
    values = {
        **record,
        "latitude": record.get("lat"),
        "longitude": record.get("lon"),
        "source_id": record.get("osm_id"),
        "source": record.get("source", "OpenStreetMap"),
        "is_fictional": bool(record.get("is_fictional", False)),
        "materials_inferred": bool(record.get("materials_inferred", True)),
    }
    return tuple(values.get(column) for column in OSM_COLUMNS)


def seed_osm_providers(database_url: str, jsonl_path: Path) -> int:
    """Replace the providers table with real businesses from OpenStreetMap (ODbL)."""
    if not jsonl_path.exists():
        raise FileNotFoundError(
            f"{jsonl_path} not found: run scripts/collect_providers_osm.py first"
        )
    with jsonl_path.open(encoding="utf-8") as f:
        rows = [osm_row(json.loads(line)) for line in f if line.strip()]
    placeholders = ", ".join(["%s"] * len(OSM_COLUMNS))
    insert = f"INSERT INTO providers ({', '.join(OSM_COLUMNS)}) VALUES ({placeholders})"
    with psycopg.connect(database_url) as conn:
        conn.execute("TRUNCATE providers RESTART IDENTITY")
        with conn.cursor() as cur:
            cur.executemany(insert, rows)
        row = conn.execute("SELECT count(*) FROM providers").fetchone()
    return int(row[0]) if row else 0
