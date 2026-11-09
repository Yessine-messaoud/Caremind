"""Agent data models: routing decision (providers live in `caremind.db.providers`)."""

from typing import Literal

from pydantic import BaseModel

from caremind.db.providers import SERVICE_TYPES, Provider, ServiceType

__all__ = ["ROUTES", "SERVICE_TYPES", "Provider", "Route", "RouteDecision", "ServiceType"]

Route = Literal["care", "repair", "label", "off_topic"]
ROUTES: tuple[Route, ...] = ("care", "repair", "label", "off_topic")


class RouteDecision(BaseModel):
    """What the router decided, and the arguments it extracted for the tools."""

    route: Route
    material: str | None = None
    garment_type: str | None = None
    service_type: ServiceType | None = None
    city: str | None = None
    source: Literal["llm", "keywords"] = "llm"
