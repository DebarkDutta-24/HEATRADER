"""
Worldwide location search (geocoding).

Uses the Open-Meteo Geocoding API (https://open-meteo.com/en/docs/geocoding-api)
- free, keyless, no rate-limit registration needed, global coverage (backed by
GeoNames). This is a REAL, live public API - not a demo/fabricated lookup.

>>> NETWORK NOTE <<<
This code was written and unit-tested (via mocked HTTP responses - see
tests/test_real_data_integration.py) against Open-Meteo's documented API
contract. The sandboxed environment this project was built in can only reach
package registries (PyPI/npm/GitHub), not general internet APIs, so the
actual live HTTP calls could not be executed during development. Run this
module on a machine with normal internet access to exercise it end-to-end;
network/timeout errors are caught and surfaced clearly rather than silently
swallowed (see LocationSearchError).
"""
from __future__ import annotations

from dataclasses import dataclass

import requests

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
REQUEST_TIMEOUT_S = 10


class LocationSearchError(Exception):
    """Raised when the live geocoding API cannot be reached or returns no data."""


@dataclass
class LocationResult:
    name: str
    country: str
    admin1: str | None
    latitude: float
    longitude: float
    elevation_m: float | None
    population: int | None
    timezone: str | None

    @property
    def display_name(self) -> str:
        parts = [self.name]
        if self.admin1 and self.admin1 != self.name:
            parts.append(self.admin1)
        if self.country:
            parts.append(self.country)
        return ", ".join(parts)


def search_location(query: str, max_results: int = 8) -> list[LocationResult]:
    """Search for a city/place worldwide by name. Returns a ranked list of
    candidate matches (there may be multiple places with the same name in
    different countries - the caller should let the user disambiguate).

    Raises LocationSearchError on network failure or an empty/invalid query,
    so callers can distinguish "no live data available" from "no matches".
    """
    query = (query or "").strip()
    if len(query) < 2:
        raise LocationSearchError("Query too short - enter at least 2 characters.")

    try:
        resp = requests.get(
            GEOCODING_URL,
            params={"name": query, "count": max_results, "language": "en", "format": "json"},
            timeout=REQUEST_TIMEOUT_S,
        )
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as e:
        raise LocationSearchError(f"Could not reach the geocoding service: {e}") from e
    except ValueError as e:
        raise LocationSearchError(f"Geocoding service returned an unexpected response: {e}") from e

    results = data.get("results") or []
    out = []
    for r in results:
        out.append(LocationResult(
            name=r.get("name", "Unknown"),
            country=r.get("country", ""),
            admin1=r.get("admin1"),
            latitude=float(r["latitude"]),
            longitude=float(r["longitude"]),
            elevation_m=r.get("elevation"),
            population=r.get("population"),
            timezone=r.get("timezone"),
        ))
    return out


def reverse_lookup_label(lat: float, lon: float) -> str:
    """Best-effort human-readable label for arbitrary lat/lon (e.g. a map
    click) without a full reverse-geocoding call - just formats coordinates.
    A true reverse-geocode (via Nominatim) can be layered in by the caller if
    a nicer place name is desired; kept out of the hot path here to avoid an
    extra live call for every map click."""
    lat_dir = "N" if lat >= 0 else "S"
    lon_dir = "E" if lon >= 0 else "W"
    return f"{abs(lat):.4f}°{lat_dir}, {abs(lon):.4f}°{lon_dir}"
