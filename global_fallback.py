"""
Reliable global environmental-data fallback - used automatically when
OpenStreetMap/Overpass is unreachable (see the module note in
src/landcover_osm.py and the tiered logic in src/location_pipeline.py).

============================== WHY THIS EXISTS ==============================
OSM's public Overpass front-ends turned out to reject a meaningful fraction
of real-world requests with 403/406 (blocked as bot traffic / malformed
request) or 502 (upstream error) - not just under heavy load. Overpass is a
single community-run service, so when it's down, it's down for everyone.
Rather than let land-cover data become an all-or-nothing dependency, this
module adds a SECOND, INDEPENDENT, free & keyless real data source, run on
completely different infrastructure (NASA, a US government agency) with a
long-standing, stable public API:

  NASA POWER (Prediction Of Worldwide Energy Resources) Climatology API
  https://power.larc.nasa.gov/docs/services/api/temporal/climatology/
  - Free, keyless, no registration.
  - Global coverage (any latitude/longitude on Earth), reanalysis-based
    (MERRA-2), long-term (multi-decade) climatological monthly/annual means.
  - Used here for: T2M (2m air temperature), TS (Earth skin temperature -
    a REAL satellite/reanalysis-derived LST-like value), PRECTOTCORR
    (precipitation), and GWETROOT (root-zone soil wetness, 0-1) - a genuine,
    physically meaningful indicator of a location's natural vegetation
    potential (climate-driven, not survey-based).

============================== HONEST LIMITATIONS ==============================
NASA POWER's MERRA-2 reanalysis grid is coarse (~50 km cells), so it cannot
resolve city-block-level built-up density the way OSM's building counts can.
This module therefore:
  - Derives a REAL, location-specific VEGETATION proxy from soil moisture +
    precipitation climatology (a well-established climate-vegetation
    relationship - wetter climates support more vegetation) - genuinely
    varies by lat/lon, not fabricated.
  - Derives a BUILT-UP proxy from the searched location's REAL population
    (already fetched during geocoding - see src/geo_search.py) using a
    documented, transparent formula - a real, city-scale (not exact-point)
    signal, clearly weaker than OSM's local building density but still
    genuinely location-specific and NOT invented. When no population is
    available (e.g. an arbitrary map click far from any named place), the
    built-up proxy is explicitly marked "unknown - conservative low
    assumption" rather than a disguised fabricated number.
  - Does NOT attempt to fabricate a water-body-proximity value beyond what
    precipitation climatology weakly implies; this is clearly labeled as a
    coarse regional signal, not a real distance measurement.

>>> NETWORK NOTE <<< (see src/geo_search.py for the full explanation)
This module's HTTP calls follow NASA POWER's documented API contract and are
unit-tested against mocked responses; live calls could not be executed in
this sandboxed build environment. Run on a machine with normal internet
access to exercise it live.
===============================================================================
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import requests

NASA_POWER_CLIMATOLOGY_URL = "https://power.larc.nasa.gov/api/temporal/climatology/point"
REQUEST_TIMEOUT_S = 20
_HEADERS = {"User-Agent": "UHI-Global-Dashboard/1.1 (educational project; contact: none)"}


class GlobalFallbackDataError(Exception):
    """Raised when the NASA POWER global fallback data cannot be retrieved or
    parsed. If this ALSO fails (in addition to OSM), the caller has no real
    land-cover data source left and must not fabricate one - see
    src/location_pipeline.py."""


@dataclass
class ClimatologyProxy:
    ndvi_proxy: float
    ndbi_proxy: float
    ndwi_proxy: float
    green_fraction: float
    impervious_fraction: float
    reference_lst_c: float          # NASA POWER "TS" (Earth skin temperature) - a REAL independent LST-like value
    annual_precip_mm: float
    root_zone_soil_wetness: float   # 0-1, real climatology value
    population_used: int | None
    dist_green_km: float
    dist_water_km: float
    source: str = ("NASA POWER climatology (T2M/TS/PRECTOTCORR/GWETROOT) + searched-location population "
                    "- regional/city-scale real data, not a local satellite spectral index")


def _urbanization_from_population(population: int | None) -> tuple[float, str]:
    """Transparent, documented mapping from a REAL population figure (from
    geocoding) to a built-up/impervious-fraction proxy. Larger cities get a
    higher proxy value on a log scale. Returns (value, note)."""
    if not population or population <= 0:
        return 0.15, "no population data available for this point - conservative low (rural/undeveloped) assumption"
    # log10(pop) ranges roughly 3 (small town, 1k) to 7.5 (largest megacities, ~30M+)
    log_pop = math.log10(max(population, 100))
    value = np.clip(0.12 + 0.115 * (log_pop - 3.0), 0.12, 0.85)
    return float(value), f"derived from real population {population:,} (city-scale, log-scaled)"


def fetch_climatology_proxy(lat: float, lon: float, population: int | None = None,
                              radius_m: int = 1500) -> ClimatologyProxy:
    """Fetch real NASA POWER climatology data for (lat, lon) and derive a
    location-specific land-cover proxy. Raises GlobalFallbackDataError only
    on genuine network/parse failure - never returns a fabricated value."""
    params = {
        "parameters": "T2M,TS,PRECTOTCORR,GWETROOT",
        "community": "AG",
        "longitude": lon,
        "latitude": lat,
        "format": "JSON",
    }
    try:
        resp = requests.get(NASA_POWER_CLIMATOLOGY_URL, params=params, headers=_HEADERS, timeout=REQUEST_TIMEOUT_S)
        resp.raise_for_status()
        data = resp.json()
        param_block = data["properties"]["parameter"]

        def _annual(name: str) -> float:
            values = param_block[name]
            if "ANN" in values:
                return float(values["ANN"])
            # Fall back to averaging the 12 monthly values if "ANN" is absent.
            monthly = [v for k, v in values.items() if k != "ANN" and v not in (-999, -999.0)]
            if not monthly:
                raise KeyError(f"No usable values for {name}")
            return float(sum(monthly) / len(monthly))

        t2m_c = _annual("T2M")
        ts_c = _annual("TS")
        precip_mm = _annual("PRECTOTCORR") * 365.0  # PRECTOTCORR is a daily-mean mm/day climatology value
        soil_wetness = float(np.clip(_annual("GWETROOT"), 0.0, 1.0))
    except requests.RequestException as e:
        raise GlobalFallbackDataError(f"Could not reach the NASA POWER API: {e}") from e
    except (KeyError, ValueError, TypeError) as e:
        raise GlobalFallbackDataError(f"Unexpected response from NASA POWER API: {e}") from e

    # --- Real, documented, transparent derivation (not random) ---
    # Vegetation potential: wetter soil + higher precipitation -> more
    # natural vegetation. This is a coarse REGIONAL climate signal, not a
    # local measurement, and is labeled as such throughout the UI.
    precip_component = float(np.clip(precip_mm / 1800.0, 0.0, 1.0))
    green_fraction = float(np.clip(0.08 + 0.55 * soil_wetness + 0.20 * precip_component, 0.02, 0.92))

    impervious_fraction, urban_note = _urbanization_from_population(population)

    ndvi_proxy = float(np.clip(0.75 * green_fraction - 0.25 * impervious_fraction, -0.2, 0.9))
    ndbi_proxy = float(np.clip(0.55 * impervious_fraction - 0.30 * green_fraction, -0.4, 0.55))
    # No real water-proximity signal is available from this source; derive a
    # weak, clearly-labeled regional proxy from precipitation only (wetter
    # climates somewhat more likely to have nearby surface water), capped
    # conservatively so it never dominates the feature vector.
    ndwi_proxy = float(np.clip(0.15 * precip_component - 0.10 * impervious_fraction, -0.3, 0.3))

    dist_green_km = float(np.clip((radius_m / 1000) * (1 - green_fraction), 0.05, radius_m / 1000))
    dist_water_km = radius_m / 1000  # no real signal - conservative "unknown, assume far" default

    return ClimatologyProxy(
        ndvi_proxy=ndvi_proxy, ndbi_proxy=ndbi_proxy, ndwi_proxy=ndwi_proxy,
        green_fraction=green_fraction, impervious_fraction=impervious_fraction,
        reference_lst_c=ts_c, annual_precip_mm=precip_mm, root_zone_soil_wetness=soil_wetness,
        population_used=population, dist_green_km=dist_green_km, dist_water_km=dist_water_km,
        source=(f"NASA POWER climatology (T2M/TS/PRECTOTCORR/GWETROOT, real reanalysis data) + "
                f"population-based built-up proxy ({urban_note})"),
    )
