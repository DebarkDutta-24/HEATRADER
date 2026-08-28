"""
Reference geography for Kolkata used to structure the synthetic-but-realistic
demo dataset (see data_generation.py for the important data-provenance note).

Coordinates below are approximate landmark locations (public knowledge, WGS84)
used only to shape spatial patterns (e.g. "cooler near the Maidan park and the
Hooghly river", "hotter in the dense central business district"). They are NOT
claimed to be survey-grade.
"""

# Bounding box roughly covering Kolkata Municipal Corporation + Howrah edge +
# Salt Lake / New Town, ~22 km (N-S) x 20 km (E-W).
BBOX = {
    "lat_min": 22.440,
    "lat_max": 22.660,
    "lon_min": 88.240,
    "lon_max": 88.480,
}

CITY_CENTER = (22.5726, 88.3639)  # BBD Bagh / Dalhousie - historic CBD

# (name, lat, lon, category)
# category in {"cbd", "park_green", "water", "wetland", "planned_urban",
#              "industrial", "residential_dense", "residential_mixed", "airport_open"}
LANDMARKS = [
    ("BBD Bagh (CBD)",            22.5726, 88.3639, "cbd"),
    ("Park Street / Esplanade",   22.5645, 88.3529, "cbd"),
    ("Maidan (urban park)",       22.5490, 88.3400, "park_green"),
    ("Alipore (green, low-rise)", 22.5350, 88.3300, "park_green"),
    ("Salt Lake (Bidhannagar)",   22.5800, 88.4200, "planned_urban"),
    ("New Town",                  22.6100, 88.4650, "planned_urban"),
    ("Howrah",                    22.5958, 88.2636, "residential_dense"),
    ("Behala",                    22.4989, 88.3145, "industrial"),
    ("Garden Reach",              22.5400, 88.2900, "industrial"),
    ("Tollygunge",                22.4989, 88.3426, "residential_mixed"),
    ("Jadavpur",                  22.4990, 88.3712, "residential_mixed"),
    ("Dum Dum / Airport",         22.6520, 88.4467, "airport_open"),
    ("North Kolkata (old town)",  22.6050, 88.3650, "residential_dense"),
    ("Eastern Kolkata Wetlands",  22.5150, 88.4400, "wetland"),
    ("Rajarhat",                  22.6150, 88.4600, "planned_urban"),
]

# Approximate path of the Hooghly river through the city (lat, lon), used to
# compute distance-to-river as a cooling proxy.
RIVER_PATH = [
    (22.660, 88.310),
    (22.630, 88.315),
    (22.600, 88.320),
    (22.575, 88.330),
    (22.550, 88.335),
    (22.520, 88.320),
    (22.490, 88.300),
    (22.460, 88.285),
    (22.440, 88.270),
]

SEASONS = {
    # Standard (Northern Hemisphere) meteorological seasons: DJF/MAM/JJA/SON.
    # These bounds describe the TRAINING CORPUS climatology only (used to
    # generate the synthetic dataset the base ML model is fit on) - they are
    # not applied directly to any real searched location. Real per-location
    # weather (see src/real_weather.py) always comes from a live API call.
    "winter": {"months": [12, 1, 2], "temp_mean_c": 20.5, "temp_range": 8.0, "humidity": 55, "rain_mm": 15},
    "spring": {"months": [3, 4, 5], "temp_mean_c": 28.0, "temp_range": 7.0, "humidity": 62, "rain_mm": 70},
    "summer": {"months": [6, 7, 8], "temp_mean_c": 30.5, "temp_range": 5.0, "humidity": 80, "rain_mm": 280},
    "autumn": {"months": [9, 10, 11], "temp_mean_c": 26.5, "temp_range": 6.0, "humidity": 72, "rain_mm": 90},
}


def month_to_season(month: int, latitude: float = 22.5) -> str:
    """Map a calendar month to one of the 4 standard meteorological seasons,
    flipping Northern/Southern hemisphere assignment based on latitude sign so
    this generalizes to any real-world location (not just Kolkata)."""
    northern_map = {12: "winter", 1: "winter", 2: "winter",
                     3: "spring", 4: "spring", 5: "spring",
                     6: "summer", 7: "summer", 8: "summer",
                     9: "autumn", 10: "autumn", 11: "autumn"}
    flip = {"winter": "summer", "summer": "winter", "spring": "autumn", "autumn": "spring"}
    season = northern_map[int(month)]
    if latitude is not None and latitude < 0:
        season = flip[season]
    return season

CATEGORY_PROFILE = {
    # (ndvi_base, ndbi_base, ndwi_base, lst_offset_c)
    # Values are illustrative midpoints consistent with published UHI literature
    # (NDBI positively, NDVI negatively correlated with LST) - not measured.
    "cbd":               dict(ndvi=0.12, ndbi=0.32, ndwi=-0.25, lst_offset=4.5),
    "residential_dense":  dict(ndvi=0.18, ndbi=0.26, ndwi=-0.20, lst_offset=3.2),
    "residential_mixed":  dict(ndvi=0.30, ndbi=0.15, ndwi=-0.15, lst_offset=1.5),
    "planned_urban":      dict(ndvi=0.28, ndbi=0.18, ndwi=-0.10, lst_offset=1.2),
    "industrial":         dict(ndvi=0.10, ndbi=0.30, ndwi=-0.22, lst_offset=4.0),
    "park_green":         dict(ndvi=0.62, ndbi=-0.05, ndwi=-0.05, lst_offset=-2.5),
    "water":              dict(ndvi=-0.05, ndbi=-0.30, ndwi=0.45, lst_offset=-4.0),
    "wetland":             dict(ndvi=0.45, ndbi=-0.20, ndwi=0.30, lst_offset=-3.5),
    "airport_open":        dict(ndvi=0.20, ndbi=0.05, ndwi=-0.10, lst_offset=0.5),
}
