"""Collect real aftercare service providers from OpenStreetMap (replaces the fictional seed).

Run it on a machine with internet access, from the repo root:

    uv run python scripts/collect_providers_osm.py
    uv run python scripts/collect_providers_osm.py --cities Lille,Nantes   # only these cities

For each city it asks the public Overpass API for dry cleaners, tailors / dressmakers,
shoe repairers and leather craftsmen, then writes data/providers/osm_providers.jsonl.

Data © OpenStreetMap contributors, licensed under the Open Database License (ODbL 1.0):
any use must credit "© OpenStreetMap contributors" and a shared derived database stays ODbL.

What OpenStreetMap does NOT give: prices and lead times. They are left empty (null), never
invented. `materials` is inferred from the service type and flagged `materials_inferred: true`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "providers" / "osm_providers.jsonl"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
USER_AGENT = "CareMindCollector/0.1 (portfolio research project)"
DEFAULT_CITIES = ("Paris", "Lyon", "Marseille", "Toulouse", "Bordeaux", "Lille", "Nantes")

# OSM tag -> CareMind service type (the four types of the providers table).
TAG_RULES: tuple[tuple[str, str, str], ...] = (
    ("shop", "dry_cleaning", "dry_cleaning"),
    ("craft", "tailor", "alterations"),
    ("shop", "tailor", "alterations"),
    ("craft", "dressmaker", "alterations"),
    ("craft", "shoemaker", "cobbler"),
    ("shop", "shoe_repair", "cobbler"),
    ("craft", "leather", "repair"),
)

# Materials each service usually handles. Inferred, not stated by OSM.
SERVICE_MATERIALS: dict[str, tuple[str, ...]] = {
    "dry_cleaning": (
        "wool",
        "merino",
        "cashmere",
        "silk",
        "cotton",
        "linen",
        "viscose",
        "polyester",
        "nylon",
    ),
    "alterations": (
        "cotton",
        "linen",
        "denim",
        "wool",
        "polyester",
        "viscose",
        "elastane",
        "nylon",
        "silk",
    ),
    "cobbler": ("leather", "suede"),
    "repair": ("leather", "suede"),
}


def build_query(city: str, timeout: int = 90) -> str:
    """Overpass QL query for one city (administrative boundary, admin_level 8 = commune)."""
    selectors = "\n".join(f'  nwr["{key}"="{value}"](area.city);' for key, value, _ in TAG_RULES)
    return (
        f"[out:json][timeout:{timeout}];\n"
        f'area["name"="{city}"]["boundary"="administrative"]["admin_level"="8"]->.city;\n'
        f"(\n{selectors}\n);\n"
        "out center tags;"
    )


def service_type(tags: dict[str, str]) -> str | None:
    for key, value, service in TAG_RULES:
        if tags.get(key) == value:
            return service
    return None


def format_address(tags: dict[str, str]) -> str | None:
    street = " ".join(p for p in (tags.get("addr:housenumber"), tags.get("addr:street")) if p)
    city = " ".join(p for p in (tags.get("addr:postcode"), tags.get("addr:city")) if p)
    address = ", ".join(p for p in (street, city) if p)
    return address or None


def element_to_provider(
    element: dict[str, Any], city: str, collected_at: str
) -> dict[str, Any] | None:
    """Map one Overpass element to a provider row; None when unnamed or of no known type."""
    tags: dict[str, str] = element.get("tags", {})
    name = (tags.get("name") or "").strip()
    service = service_type(tags)
    if not name or service is None:
        return None
    lat = element.get("lat", element.get("center", {}).get("lat"))
    lon = element.get("lon", element.get("center", {}).get("lon"))
    return {
        "name": name,
        "service_type": service,
        "city": city,
        "address": format_address(tags),
        "lat": lat,
        "lon": lon,
        "website": tags.get("website") or tags.get("contact:website"),
        "opening_hours": tags.get("opening_hours"),
        "price_min_eur": None,
        "price_max_eur": None,
        "lead_time_days": None,
        "materials": list(SERVICE_MATERIALS[service]),
        "materials_inferred": True,
        "is_fictional": False,
        "osm_id": f"{element['type']}/{element['id']}",
        "source": "OpenStreetMap",
        "license": "ODbL-1.0",
        "attribution": "© OpenStreetMap contributors",
        "collected_at": collected_at,
    }


def fetch_city(
    city: str, timeout: int = 120, retries: int = 3, backoff: float = 15.0
) -> list[dict[str, Any]]:
    """Query Overpass for one city, retrying on overload (429, 5xx) and timeouts."""
    data = urllib.parse.urlencode({"data": build_query(city)}).encode()
    for attempt in range(retries + 1):
        req = urllib.request.Request(OVERPASS_URL, data=data, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return list(json.load(resp).get("elements", []))
        except urllib.error.HTTPError as err:
            if err.code not in (429, 502, 503, 504) or attempt == retries:
                raise
        except (TimeoutError, urllib.error.URLError):
            if attempt == retries:
                raise
        wait = backoff * (2**attempt)
        print(f"[retry] {city}: Overpass busy, new attempt in {wait:.0f} s")
        time.sleep(wait)
    raise RuntimeError("unreachable")


def merge_rows(
    existing: list[dict[str, Any]], fresh: list[dict[str, Any]], cities: set[str]
) -> list[dict[str, Any]]:
    """Replace the rows of the queried cities that succeeded, keep every other city."""
    return [r for r in existing if r["city"] not in cities] + fresh


def dedupe(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str, str]] = set()
    unique = []
    for row in rows:
        key = (row["name"].lower(), row["service_type"], (row["address"] or "").lower())
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return unique


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--cities", default=",".join(DEFAULT_CITIES))
    parser.add_argument("--delay", type=float, default=5.0, help="seconds between Overpass queries")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--replace",
        action="store_true",
        help="overwrite the file instead of updating the queried cities",
    )
    args = parser.parse_args(argv)

    collected_at = datetime.now(UTC).date().isoformat()
    rows: list[dict[str, Any]] = []
    done: set[str] = set()
    for i, city in enumerate(c.strip() for c in args.cities.split(",") if c.strip()):
        if i:
            time.sleep(args.delay)
        try:
            elements = fetch_city(city)
        except Exception as exc:  # keep the other cities
            print(f"[error] {city}: {type(exc).__name__}: {exc}")
            continue
        city_rows = dedupe(
            [r for e in elements if (r := element_to_provider(e, city, collected_at))]
        )
        counts = {s: sum(r["service_type"] == s for r in city_rows) for s in SERVICE_MATERIALS}
        print(f"[ok] {city}: {len(city_rows)} providers {counts}")
        rows.extend(city_rows)
        done.add(city)

    if args.out.exists() and not args.replace:
        with args.out.open(encoding="utf-8") as f:
            existing = [json.loads(line) for line in f if line.strip()]
        rows = merge_rows(existing, rows, done)
    by_city: dict[str, int] = {}
    for row in rows:
        by_city[row["city"]] = by_city.get(row["city"], 0) + 1
    print("providers per city:", by_city)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(rows)} providers written to {args.out}")
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
