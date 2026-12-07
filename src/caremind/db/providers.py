"""Provider lookups: real businesses (OpenStreetMap) or the fictional demo seed."""

from decimal import Decimal
from typing import Literal

import psycopg
from psycopg.rows import dict_row
from pydantic import BaseModel, Field

ServiceType = Literal["dry_cleaning", "alterations", "cobbler", "repair"]
SERVICE_TYPES: tuple[ServiceType, ...] = ("dry_cleaning", "alterations", "cobbler", "repair")


class Provider(BaseModel):
    name: str
    service_type: ServiceType
    city: str
    price_min_eur: Decimal | None = None
    price_max_eur: Decimal | None = None
    lead_time_days: int | None = None
    materials: list[str] = Field(default_factory=list)
    is_fictional: bool = True
    address: str | None = None
    website: str | None = None
    opening_hours: str | None = None
    source: str = "fictional"

    @property
    def has_price(self) -> bool:
        return self.price_min_eur is not None and self.price_max_eur is not None


FIND_PROVIDERS_SQL = """
SELECT name, service_type, city, price_min_eur, price_max_eur, lead_time_days, materials,
       is_fictional, address, website, opening_hours, source
FROM providers
WHERE service_type = %(service_type)s
  AND lower(city) = lower(%(city)s)
  AND (%(material)s::text IS NULL OR %(material)s::text = ANY(materials))
ORDER BY price_min_eur NULLS LAST, lead_time_days NULLS LAST, (address IS NULL), name
LIMIT %(limit)s
"""


LIST_CITIES_SQL = "SELECT DISTINCT city FROM providers ORDER BY city"


def list_cities(database_url: str) -> list[str]:
    with psycopg.connect(database_url) as conn:
        return [row[0] for row in conn.execute(LIST_CITIES_SQL).fetchall()]


def find_providers(
    database_url: str,
    service_type: ServiceType,
    city: str,
    material: str | None = None,
    limit: int = 3,
) -> list[Provider]:
    params = {
        "service_type": service_type,
        "city": city.strip(),
        "material": material,
        "limit": limit,
    }
    with psycopg.connect(database_url, row_factory=dict_row) as conn:
        rows = conn.execute(FIND_PROVIDERS_SQL, params).fetchall()
    return [Provider.model_validate(r) for r in rows]
