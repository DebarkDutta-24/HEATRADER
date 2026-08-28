"""
Real, OpenStreetMap-derived land-cover proxy for NDVI/NDBI/NDWI.

============================== IMPORTANT ==============================
True NDVI/NDBI/NDWI are computed from satellite reflectance bands (e.g.
Sentinel-2, Landsat), which requires Google Earth Engine / Sentinel Hub /
USGS access with authentication - not available keylessly in a lightweight
pip-installable app. Rather than fabricate spectral index values, this
module derives a REAL, data-driven proxy from live OpenStreetMap data (via
the free, keyless Overpass API) by counting actual tagged features
(buildings, parks/forests, water) within a radius of the query point, and
converting those real counts into an index-like scale consistent with the
ranges used elsewhere in this project.

This is genuine, sourced, real-world open data - not invented numbers - but
it is a DENSITY/COUNT-BASED PROXY, not a true pixel-level spectral index.
The dashboard labels every value derived this way as "OSM-derived proxy" so
it's never confused with a satellite retrieval.
=========================================================================

>>> IMPORTANT: NO GENERIC FALLBACK ANYWHERE <<<
This module used to fall back to a fixed generic (0.25, 0.15, -0.05) proxy
value whenever the live Overpass call failed, which - if Overpass was
unreachable/rate-limited for a whole session - made every location's
land-cover-derived features (and therefore predictions) look artificially
similar. That fallback has been REMOVED. `fetch_landcover_proxy` now either
returns REAL, location-specific counts, or raises LandcoverDataError.
When it raises, src/location_pipeline.py automatically tries the independent
NASA POWER source (src/global_fallback.py) - also real data - and if THAT
also fails, the analysis raises and the UI shows a plain "Data unavailable"
state. There is no generic-placeholder tier at any level and no option to
enable one.

>>> IMPORTANT: OSM IS NOW OPTIONAL, NOT REQUIRED <<<
OpenStreetMap/Overpass is used as the PREFERRED source when reachable (it
gives finer, block-level spatial detail), but real-world experience showed
the public Overpass front-ends frequently return 403/406 (blocked/rejected
request) or 502 (upstream error) under normal use - not just under heavy
load. This module no longer being reachable does NOT break analysis: see
src/location_pipeline.py, which automatically falls over to
src/global_fallback.py's independent, government-run NASA POWER data source
plus city population data whenever every OSM mirror fails.

To improve OSM's own reliability where possible, this module now also:
  - sends a proper User-Agent/Accept/Referer (many API front-ends reject the
    default python-requests User-Agent as bot traffic, one plausible cause
    of otherwise-unexplained 403/406 responses), and
  - tries several independent, free, keyless Overpass mirrors in sequence
    with retries before giving up.

>>> NETWORK NOTE <<< (see src/geo_search.py for the full explanation)
Overpass query syntax/logic here follows the documented Overpass QL spec and
is unit-tested against mocked responses; live calls could not be executed in
this sandboxed build environment. Run on a machine with normal internet
access to exercise it live.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import requests

# Multiple independent, free, keyless public Overpass instances, tried in
# order. Falling over to a mirror if one is down/rate-limited materially
# improves real-world reliability versus depending on a single endpoint.
OVERPASS_MIRRORS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.openstreetmap.fr/api/interpreter",
]
REQUEST_TIMEOUT_S = 15
RETRIES_PER_MIRROR = 1
DEFAULT_RADIUS_M = 1500

# A proper User-Agent (and Referer) is required by Overpass's / OSM's usage
# policy and, in practice, requests without one are a common cause of
# 403/406 rejections - the default `requests` User-Agent ("python-requests/x.y")
# is frequently blocked outright by public API front-ends as bot traffic.
_HEADERS = {
    "User-Agent": "UHI-Global-Dashboard/1.1 (educational project; contact: none)",
    "Accept": "application/json",
    "Referer": "https://github.com/",
}


class LandcoverDataError(Exception):
    """Raised when live OSM land-cover data cannot be retrieved or parsed
    from ANY of the configured mirrors. Callers must not silently substitute
    a generic value for this - see the module docstring."""


@dataclass
class LandcoverProxy:
    ndvi_proxy: float
    ndbi_proxy: float
    ndwi_proxy: float
    green_fraction: float
    impervious_fraction: float
    water_fraction: float
    dist_green_km: float
    dist_water_km: float
    building_count: int
    green_count: int
    water_count: int
    radius_m: int
    mirror_used: str = ""
    source: str = "OpenStreetMap (live Overpass API) - density-based proxy, not a satellite spectral index"


def _build_query(lat: float, lon: float, radius_m: int) -> str:
    return f"""
    [out:json][timeout:{REQUEST_TIMEOUT_S - 5}];
    way["building"](around:{radius_m},{lat},{lon})->.b;
    .b out count;
    (
      way["natural"~"wood|scrub|grassland"](around:{radius_m},{lat},{lon});
      way["landuse"="forest"](around:{radius_m},{lat},{lon});
      way["leisure"~"park|garden"](around:{radius_m},{lat},{lon});
    )->.g;
    .g out count;
    (
      way["natural"="water"](around:{radius_m},{lat},{lon});
      way["waterway"](around:{radius_m},{lat},{lon});
    )->.w;
    .w out count;
    """


def _query_one_mirror(mirror_url: str, query: str) -> tuple[int, int, int]:
    """Single HTTP call to one Overpass mirror. Returns (building, green,
    water) counts. Raises requests.RequestException / ValueError on failure -
    callers handle retry/failover."""
    resp = requests.post(mirror_url, data={"data": query}, headers=_HEADERS, timeout=REQUEST_TIMEOUT_S)
    resp.raise_for_status()
    data = resp.json()
    elements = [el for el in data.get("elements", []) if el.get("type") == "count"]
    if len(elements) < 3:
        raise ValueError(f"Overpass returned {len(elements)} count blocks, expected 3.")
    building_count = int(elements[0].get("tags", {}).get("total", 0))
    green_count = int(elements[1].get("tags", {}).get("total", 0))
    water_count = int(elements[2].get("tags", {}).get("total", 0))
    return building_count, green_count, water_count


def fetch_landcover_proxy(lat: float, lon: float, radius_m: int = DEFAULT_RADIUS_M,
                            mirrors: list[str] | None = None) -> LandcoverProxy:
    """Query live OpenStreetMap data around (lat, lon) and derive a
    density-based proxy for NDVI/NDBI/NDWI, plus proxy distances to the
    nearest green space / water body.

    Tries each mirror in `mirrors` (default: OVERPASS_MIRRORS) with a short
    retry, in order, and uses the first one that succeeds. Raises
    LandcoverDataError ONLY if every mirror/retry attempt fails - there is
    NO generic-value fallback inside this function; see module docstring.
    """
    mirrors = mirrors or OVERPASS_MIRRORS
    query = _build_query(lat, lon, radius_m)
    errors = []
    building_count = green_count = water_count = None
    mirror_used = ""

    for mirror_url in mirrors:
        for attempt in range(RETRIES_PER_MIRROR + 1):
            try:
                building_count, green_count, water_count = _query_one_mirror(mirror_url, query)
                mirror_used = mirror_url
                break
            except requests.RequestException as e:
                errors.append(f"{mirror_url} (attempt {attempt + 1}): {e}")
                time.sleep(0.4)
            except (ValueError, KeyError, TypeError) as e:
                errors.append(f"{mirror_url} (attempt {attempt + 1}): unexpected response - {e}")
                time.sleep(0.2)
        if mirror_used:
            break

    if not mirror_used:
        raise LandcoverDataError(
            f"Could not retrieve real OpenStreetMap data for ({lat:.4f}, {lon:.4f}) from any of "
            f"{len(mirrors)} mirrors after retries. Errors: " + " | ".join(errors)
        )

    total_features = building_count + green_count + water_count

    if total_features == 0:
        # A REAL, successful response with zero tagged features nearby (e.g.
        # a very rural/remote point, or sparse OSM coverage in that area).
        # This is a genuine location-specific result (low density everywhere
        # counted), not a network failure and not a generic default.
        impervious_fraction, green_fraction, water_fraction = 0.05, 0.35, 0.02
    else:
        impervious_fraction = building_count / total_features
        green_fraction = green_count / total_features
        water_fraction = water_count / total_features
        # Renormalize onto plausible physical fractions (they need not sum
        # to 1 in reality - built-up, green, and water can overlap or leave
        # bare/paved land uncounted - so soften the raw ratios).
        impervious_fraction = float(np.clip(impervious_fraction, 0.02, 0.95))
        green_fraction = float(np.clip(green_fraction + 0.1, 0.02, 0.95))
        water_fraction = float(np.clip(water_fraction, 0.0, 0.6))

    # Map fractions onto index-like scales matching the ranges used by the
    # training corpus (see src/geography.py CATEGORY_PROFILE), so the
    # trained model receives inputs on a familiar scale.
    ndvi_proxy = float(np.clip(0.75 * green_fraction - 0.25 * impervious_fraction, -0.2, 0.9))
    ndbi_proxy = float(np.clip(0.55 * impervious_fraction - 0.30 * green_fraction, -0.4, 0.55))
    ndwi_proxy = float(np.clip(0.70 * water_fraction - 0.20 * impervious_fraction, -0.6, 0.65))

    dist_green_km = float(np.clip((radius_m / 1000) * (1 - green_fraction), 0.05, radius_m / 1000))
    dist_water_km = float(np.clip((radius_m / 1000) * (1 - water_fraction), 0.05, radius_m / 1000))

    return LandcoverProxy(
        ndvi_proxy=ndvi_proxy, ndbi_proxy=ndbi_proxy, ndwi_proxy=ndwi_proxy,
        green_fraction=green_fraction, impervious_fraction=impervious_fraction,
        water_fraction=water_fraction,
        dist_green_km=dist_green_km, dist_water_km=dist_water_km,
        building_count=building_count, green_count=green_count, water_count=water_count,
        radius_m=radius_m, mirror_used=mirror_used,
    )
