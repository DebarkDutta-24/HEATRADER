"""
HeatRadar - Urban Heat Island Prediction & Risk Assessment (Worldwide)
Streamlit Dashboard

Workflow: 🌍 Search Location -> 📊 Analyze -> 🔍 Explain -> 🧪 Simulate -> 💡 Recommend
Plus: 🏙️ Compare Cities

Run with:  streamlit run app.py
"""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import folium
import matplotlib.pyplot as plt
from streamlit_folium import st_folium

from src import feature_engineering as fe
from src import models as mdl
from src import eda
from src import mapping
from src import explainability as expl
from src import forecasting as fc
from src import simulation as sim
from src import geography as geo
from src import geo_search
from src import real_weather as rw
from src import landcover_osm as lco
from src import location_pipeline as lp
from src import vulnerability_score as vscore
from src.pipeline import build_all, MODELS_DIR, DATA_RAW

APP_NAME = "HeatRadar"

st.set_page_config(
    page_title=f"{APP_NAME} - Urban Heat Island Risk Assessment",
    page_icon="\U0001F321\uFE0F",
    layout="wide",
)

# ============================================================================
# Cached engine loading (trains the universal model ONCE per session on the
# synthetic Kolkata-geography-anchored training corpus - see the Methodology
# tab / README for the full data-provenance explanation). This is the same
# ML pipeline as before; only the feature schema is now location-agnostic.
# ============================================================================

@st.cache_resource(show_spinner="Loading the analysis engine (data \u2192 features \u2192 models)... first run only.")
def load_pipeline():
    return build_all(force_regenerate_data=False)


pipeline_out = load_pipeline()
spatial_raw = pipeline_out["spatial_raw"]
model_df = pipeline_out["model_df"]
feature_cols = pipeline_out["feature_cols"]
reg_results = pipeline_out["reg_results"]
clf_results = pipeline_out["clf_results"]
meta = pipeline_out["meta"]
ref_stats = pipeline_out["ref_stats"]

reg_bundle = joblib.load(MODELS_DIR / "best_regressor.joblib")
clf_bundle = joblib.load(MODELS_DIR / "best_classifier.joblib")


@st.cache_resource(show_spinner=False)
def get_shap_model():
    """A Random Forest fit for SHAP explanations specifically (tree models
    give fast, exact SHAP values via TreeExplainer) - kept separate from
    `reg_bundle` so explanations stay available even if the best overall
    regressor isn't tree-based."""
    model = mdl.REGRESSION_MODELS["Random Forest"]
    model.fit(model_df[feature_cols], model_df["LST_c"])
    return model


# ============================================================================
# Cached wrappers around the live-data modules (see src/geo_search.py,
# src/real_weather.py, src/landcover_osm.py, src/location_pipeline.py for the
# full data-provenance / network-limitation notes).
#
# NOTE: there is no "allow fallback" parameter anymore - HeatRadar's data
# policy is strict: OSM (preferred) -> NASA POWER (automatic real fallback)
# -> if both fail, a clear "Data unavailable" state, never a fabricated
# placeholder. See src/location_pipeline.py's module docstring.
# ============================================================================

@st.cache_data(ttl=1800, show_spinner=False)
def cached_search(query: str):
    return geo_search.search_location(query)


@st.cache_data(ttl=900, show_spinner=False)
def cached_assemble(lat: float, lon: float, label: str, radius_m: int, population: int | None = None):
    return lp.assemble_location_row(lat, lon, label, ref_stats, radius_m=radius_m, population=population)


@st.cache_data(ttl=900, show_spinner=False)
def cached_grid(lat: float, lon: float, radius_km: float, n: int, population: int | None = None):
    return lp.build_local_heat_grid(reg_bundle, clf_bundle, lat, lon, ref_stats, radius_km=radius_km, n=n,
                                      population=population)


@st.cache_data(ttl=1800, show_spinner=False)
def cached_historical(lat: float, lon: float, years_back: int):
    return lp.fetch_real_forecast_series(lat, lon, years_back=years_back)


# ============================================================================
# Session state
# ============================================================================

for key, default in [("location", None), ("bundle", None), ("local_grid", None),
                       ("lst_pred", None), ("risk_pred", None), ("risk_proba", None),
                       ("analysis_error", None), ("compared_locations", None), ("uhv_score", None)]:
    if key not in st.session_state:
        st.session_state[key] = default
if st.session_state.compared_locations is None:
    st.session_state.compared_locations = {}


def set_location(lat, lon, label, country="", source="", population=None):
    st.session_state.location = {"lat": lat, "lon": lon, "label": label, "country": country,
                                   "source": source, "population": population}
    st.session_state.bundle = None
    st.session_state.local_grid = None
    st.session_state.lst_pred = None
    st.session_state.risk_pred = None
    st.session_state.risk_proba = None
    st.session_state.analysis_error = None
    st.session_state.uhv_score = None


RISK_COLORS = {"Low": "#2c7fb8", "Moderate": "#c9a227", "High": "#fd8d3c", "Severe": "#e31a1c"}
RISK_EMOJI = {"Low": "\U0001F7E6", "Moderate": "\U0001F7E8", "High": "\U0001F7E7", "Severe": "\U0001F7E5"}


def risk_badge(risk: str):
    color = RISK_COLORS.get(risk, "#999999")
    emoji = RISK_EMOJI.get(risk, "\u2b1c")
    st.markdown(
        f"<div style='background-color:{color}22;border:2px solid {color};border-radius:10px;"
        f"padding:14px;text-align:center;'>"
        f"<span style='font-size:28px'>{emoji}</span><br>"
        f"<span style='font-size:22px;font-weight:700;color:{color}'>{risk} Heat Risk</span>"
        f"</div>", unsafe_allow_html=True,
    )


# ============================================================================
# Sidebar
# ============================================================================

st.sidebar.title(f"\U0001F321\uFE0F {APP_NAME}")
st.sidebar.caption("Urban Heat Island Prediction & Risk Assessment \u2014 Search \u2192 Analyze \u2192 Explain \u2192 Simulate \u2192 Recommend")

if st.session_state.location:
    loc = st.session_state.location
    st.sidebar.success(f"\U0001F4CD **{loc['label']}**\n\n{loc['lat']:.4f}, {loc['lon']:.4f}")
    if st.sidebar.button("\u274c Clear location"):
        st.session_state.location = None
        st.session_state.bundle = None
        st.session_state.local_grid = None
        st.rerun()
else:
    st.sidebar.info("No location selected yet - start in \U0001F30D **Search Location**.")

st.sidebar.markdown("---")
st.sidebar.markdown("### Data sources & what's real")
st.sidebar.markdown(
    "**Inputs (real, live, per-location):**\n"
    "- \U0001F7E2 Geocoding & weather ([Open-Meteo](https://open-meteo.com)) \u2014 measured/reanalysis\n"
    "- \U0001F7E2 Land-cover feature counts ([OpenStreetMap](https://www.openstreetmap.org))\n"
    "- \U0001F7E2 Automatic real fallback if OSM fails: [NASA POWER](https://power.larc.nasa.gov) "
    "climatology + real population (coarser ~50 km resolution)\n\n"
    "**Derived (computed from the real inputs above):**\n"
    "- \U0001F7E1 NDVI/NDBI/NDWI are *proxies* estimated via a disclosed formula \u2014 **not** satellite "
    "spectral bands\n\n"
    "**\U0001F535 Model estimates (synthetic-corpus-trained):**\n"
    "- The ML model is trained **entirely on a synthetic, physically-grounded corpus** \u2014 not on real "
    "satellite observations. Its outputs are **estimates, not measurements**: LST, heat-risk class, "
    "vulnerability score, hotspot flags, and all What-If scenario results.\n"
    "- The long-term temperature chart's forward line is a **statistical forecast** (Holt-Winters "
    "extrapolation of observed data), not a measured future value.\n\n"
    "**Strict policy:** if no real input data is available for a location, HeatRadar shows "
    "*\u201cData unavailable\u201d* \u2014 it never fabricates or reuses another location's values."
)
st.sidebar.caption(
    "This build environment has restricted network access, so live API calls could not be "
    "executed during development - see README for details. Run locally with normal internet "
    "access to use live search/analysis."
)

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Engine regressor:** {meta['best_regressor']} (RMSE {meta['best_regressor_rmse']} \u00b0C)")
st.sidebar.markdown(f"**Engine classifier:** {meta['best_classifier']} (Acc {meta['best_classifier_accuracy']:.1%})")
st.sidebar.caption("\u26a0\ufe0f These metrics are measured on the **synthetic training corpus only**. They "
                    "describe how well the model fits its own training data - they are NOT validated accuracy "
                    "against real-world satellite observations.")

# ============================================================================
# Main workflow tabs
# ============================================================================

st.title(f"\U0001F321\uFE0F {APP_NAME}")
st.caption("Search any location worldwide, then analyze, explain, simulate, and get mitigation recommendations for urban heat risk.")
st.info(
    "\u2139\ufe0f **How to read HeatRadar's numbers.** Weather and land-cover inputs are fetched **live and "
    "real** for the exact location you pick, where such data is available (and where it isn't, the app "
    "says so rather than substituting anything). The heat estimates and scores built on top of them come "
    "from a **machine-learning model trained entirely on a synthetic, physically-grounded corpus \u2014 not "
    "on real satellite observations** (documented in the \U0001F4DA Methodology tab). They are model "
    "estimates, *not* satellite-measured Land Surface Temperature. Every figure in the app is labeled "
    "with which category it belongs to.",
    icon="\u2139\uFE0F",
)

step_cols = st.columns(5)
steps = ["\U0001F30D Search", "\U0001F4CA Analyze", "\U0001F50D Explain", "\U0001F9EA Simulate", "\U0001F4A1 Recommend"]
active_step = 0
if st.session_state.location:
    active_step = 1
if st.session_state.bundle:
    active_step = 2
for i, (col, label) in enumerate(zip(step_cols, steps)):
    weight = "700" if i <= active_step else "400"
    opacity = "1.0" if i <= active_step else "0.4"
    col.markdown(f"<div style='text-align:center;font-weight:{weight};opacity:{opacity}'>{label}</div>", unsafe_allow_html=True)

tabs = st.tabs(steps + ["\U0001F3D9\uFE0F Compare Cities", "\U0001F4DA Methodology & Training Data"])

# ---------------------------------------------------------------------------
# TAB 1: Search Location
# ---------------------------------------------------------------------------
with tabs[0]:
    st.header("\U0001F30D Search a location worldwide")
    st.caption("Powered by the free, keyless Open-Meteo Geocoding API (global coverage via GeoNames).")

    for key, default in [("search_results", None), ("search_query_used", ""), ("search_error", None)]:
        if key not in st.session_state:
            st.session_state[key] = default

    query = st.text_input("City / place name", placeholder="e.g. Phoenix, Lagos, Jakarta, Madrid...",
                            key="search_query_input")
    search_clicked = st.button("Search", type="primary")

    # >>> BUGFIX <<< Search results (and their "Select" buttons) are stored in
    # st.session_state instead of only being rendered inside `if
    # search_clicked:`. Streamlit reruns the ENTIRE script on every
    # interaction, including a click on a result's "Select" button - and on
    # THAT rerun, search_clicked is False again (only True on the run where
    # the Search button itself was pressed). With the old code, the Select
    # buttons lived inside `if search_clicked:`, so they disappeared before
    # their own click could be processed, and nothing was ever selected.
    # Persisting results in session_state means they (and their still-live
    # button widgets) keep rendering across reruns until explicitly cleared.
    if search_clicked:
        if not query or len(query.strip()) < 2:
            st.session_state.search_results = None
            st.session_state.search_error = "Enter at least 2 characters to search."
        else:
            try:
                st.session_state.search_results = cached_search(query.strip())
                st.session_state.search_query_used = query.strip()
                st.session_state.search_error = None
            except geo_search.LocationSearchError as e:
                st.session_state.search_results = None
                st.session_state.search_error = str(e)

    if st.session_state.search_error:
        st.error(f"\u26a0\ufe0f {st.session_state.search_error}\n\nThis usually means no internet access is "
                 f"reachable from where this app is running - check your network connection, or pick a point "
                 f"directly on the map below.")

    if st.session_state.search_results is not None:
        results = st.session_state.search_results
        if len(results) == 0:
            st.warning(f"No matches found for '{st.session_state.search_query_used}'. Try a different spelling, "
                        f"or pick a point directly on the map below.")
        else:
            st.write(f"**{len(results)} match(es) for '{st.session_state.search_query_used}':**")
            for i, r in enumerate(results):
                c1, c2 = st.columns([4, 1])
                pop_txt = f" \u00b7 pop. {r.population:,}" if r.population else ""
                c1.markdown(f"**{r.display_name}**{pop_txt}  \n`{r.latitude:.4f}, {r.longitude:.4f}`")
                if c2.button("Select", key=f"sel_{i}_{r.latitude}_{r.longitude}"):
                    set_location(r.latitude, r.longitude, r.display_name, r.country,
                                  "Open-Meteo Geocoding (live)", population=r.population)
                    st.session_state.search_results = None
                    st.rerun()

    if st.session_state.location:
        loc = st.session_state.location
        st.success(f"\u2705 Selected: **{loc['label']}** (`{loc['lat']:.4f}, {loc['lon']:.4f}`) "
                    f"\u00b7 source: {loc['source']}\n\nGo to \U0001F4CA **Analyze** to continue - it will use "
                    f"this location automatically.")

    st.markdown("---")
    st.subheader("...or click directly on the map")
    marker = None
    if st.session_state.location:
        marker = (st.session_state.location["lat"], st.session_state.location["lon"])
    world_map = mapping.build_world_search_map(
        marker=marker, marker_label=st.session_state.location["label"] if st.session_state.location else "",
        zoom=3 if marker else 2,
    )
    map_data = st_folium(world_map, width=1100, height=480, key="world_map")

    if map_data and map_data.get("last_clicked"):
        clat = map_data["last_clicked"]["lat"]
        clon = map_data["last_clicked"]["lng"]
        st.info(f"Clicked point: {geo_search.reverse_lookup_label(clat, clon)}")
        if st.button("\U0001F4CC Use this point"):
            set_location(clat, clon, geo_search.reverse_lookup_label(clat, clon), source="Map click")
            st.rerun()

# ---------------------------------------------------------------------------
# TAB 2: Analyze
# ---------------------------------------------------------------------------
with tabs[1]:
    st.header("\U0001F4CA Analyze Heat Risk")
    if not st.session_state.location:
        st.info("Select a location in the \U0001F30D **Search Location** tab first.")
    else:
        loc = st.session_state.location
        st.subheader(loc["label"])
        st.caption(f"Latitude/Longitude: `{loc['lat']:.5f}, {loc['lon']:.5f}` \u00b7 Selected via: {loc['source']}")

        c1, c2 = st.columns([2, 2])
        radius_m = c1.slider("Analysis radius (meters)", 500, 3000, 1500, step=250, key="radius_slider",
                              help="Radius used for the live OpenStreetMap land-cover query around this point.")
        reanalyze_clicked = c2.button("\U0001F504 Re-analyze this location (fetch fresh live data)")

        # >>> BUGFIX <<< Analysis now runs AUTOMATICALLY as soon as a new
        # location has no bundle yet ("Analyze tab must automatically use
        # that selected location"), rather than requiring an extra manual
        # button press. "Re-analyze" forces a fresh live fetch, bypassing the
        # cache, for cases like changing the radius or retrying after a
        # transient API failure.
        needs_run = (st.session_state.bundle is None and st.session_state.analysis_error is None) or reanalyze_clicked
        if needs_run:
            with st.spinner(f"Fetching LIVE weather + land-cover data for {loc['label']} "
                             f"({loc['lat']:.4f}, {loc['lon']:.4f})..."):
                try:
                    if reanalyze_clicked:
                        cached_assemble.clear()
                    bundle = cached_assemble(loc["lat"], loc["lon"], loc["label"], radius_m, loc.get("population"))
                    st.session_state.bundle = bundle
                    st.session_state.lst_pred = lp.predict_lst(reg_bundle, bundle)
                    risk, proba = lp.predict_heat_risk(clf_bundle, bundle)
                    st.session_state.risk_pred = risk
                    st.session_state.risk_proba = proba
                    st.session_state.analysis_error = None
                except lp.LocationAnalysisError as e:
                    st.session_state.bundle = None
                    st.session_state.analysis_error = str(e)

        if st.session_state.analysis_error:
            st.error(f"\u274c **Data unavailable for {loc['label']}**")
            st.markdown(f"```\n{st.session_state.analysis_error}\n```")
            st.caption("HeatRadar's policy: if genuine real-time data cannot be retrieved from any real "
                        "source, no score or prediction is shown - nothing is fabricated or borrowed from "
                        "another location. Click **Re-analyze** to retry.")

        bundle = st.session_state.bundle
        if bundle:
            # Hard-to-miss status banners (never a silently-identical result).
            if bundle.landcover_status == "live_global_fallback":
                st.info("\U0001F30E **Using the NASA POWER global data fallback** for land-cover features "
                         "(OpenStreetMap was unavailable for this location - see the warning below). This is "
                         "still REAL, location-specific data (satellite/reanalysis climate data + this "
                         "location's population), just coarser regional resolution than OSM's local building "
                         "detail. See the debug panel below for the exact retrieved values.")
            elif bundle.landcover_status == "sparse_real_zero":
                st.info("\u2139\ufe0f OpenStreetMap returned zero tagged building/green/water features within "
                         "the search radius for this exact point. This is a genuine, real result (sparse OSM "
                         "coverage in this area) - not a failure and not a fabricated value.")
            elif bundle.landcover_status == "live_osm":
                st.caption("\u2705 Using live OpenStreetMap land-cover data (preferred, finest spatial detail).")
            for w in bundle.warnings:
                st.warning(w)

            st.markdown("#### Current conditions (\U0001F7E2 real live observations)")
            cc1, cc2, cc3, cc4 = st.columns(4)
            cc1.metric("Air temperature", f"{bundle.raw_inputs['air_temp_c']:.1f} \u00b0C")
            cc2.metric("Humidity", f"{bundle.raw_inputs['humidity_pct']:.0f} %")
            cc3.metric("Wind speed", f"{bundle.raw_inputs['wind_speed_ms']:.1f} m/s")
            cc4.metric("Elevation", f"{bundle.raw_inputs['elevation_m']:.0f} m")
            st.caption(f"Source: {bundle.weather_source} \u00b7 Season bucket used by the model: **{bundle.season}**")

            st.markdown("#### Land-cover indices (\U0001F7E1 derived proxies, not satellite bands)")
            st.caption("Estimated from the real feature counts / climatology below via a disclosed formula "
                        "(see src/landcover_osm.py and src/global_fallback.py). These are NOT Sentinel/Landsat "
                        "spectral index measurements.")
            lc1, lc2, lc3 = st.columns(3)
            lc1.metric("NDVI proxy", f"{bundle.raw_inputs['NDVI']:.2f}")
            lc2.metric("NDBI proxy", f"{bundle.raw_inputs['NDBI']:.2f}")
            lc3.metric("NDWI proxy", f"{bundle.raw_inputs['NDWI']:.2f}")
            if bundle.osm_counts:
                lc4, lc5, lc6 = st.columns(3)
                lc4.metric("Buildings found", bundle.osm_counts.get("building_count", "n/a"))
                lc5.metric("Green features found", bundle.osm_counts.get("green_count", "n/a"))
                lc6.metric("Water features found", bundle.osm_counts.get("water_count", "n/a"))
            st.caption(f"Source: {bundle.landcover_source}")

            st.markdown("---")
            st.markdown("#### \U0001F321\uFE0F Urban Heat Vulnerability Score (0\u2013100)")
            st.caption("\u26a0\ufe0f **Model-derived index, not a measurement.** Two of its four components come "
                        "from the synthetic-corpus-trained model (estimated LST, risk probabilities); the other "
                        "two come from real-input-derived land-cover proxies.")
            uhv = vscore.compute_vulnerability_score(
                st.session_state.lst_pred, st.session_state.risk_proba,
                float(bundle.row.get("impervious_fraction", 0.0)), float(bundle.row.get("green_fraction", 0.0)))
            uv1, uv2 = st.columns([1, 2])
            with uv1:
                score_color = {"Low": "#2c7fb8", "Moderate": "#c9a227", "High": "#fd8d3c", "Severe": "#e31a1c"}[uhv.category]
                st.markdown(
                    f"<div style='text-align:center;border:3px solid {score_color};border-radius:14px;padding:18px;'>"
                    f"<span style='font-size:44px;font-weight:800;color:{score_color}'>{uhv.score:.0f}</span>"
                    f"<span style='font-size:20px;color:{score_color}'>/100</span><br>"
                    f"<span style='font-size:18px;font-weight:600;color:{score_color}'>{uhv.category} Vulnerability</span>"
                    f"</div>", unsafe_allow_html=True)
            with uv2:
                comp_df = pd.DataFrame([{"Component": k, "Value (0-100)": v["value"], "Weight": v["weight"]}
                                          for k, v in uhv.components.items()])
                st.dataframe(comp_df, use_container_width=True, hide_index=True)
                st.caption("Transparent weighted composite of this location's model-estimated LST, model "
                            "heat-risk probabilities, and real-input-derived land-cover proxies - see "
                            "src/vulnerability_score.py for the exact disclosed formula. The formula's weights "
                            "are fixed constants, not learned or randomly tuned.")
            st.session_state.uhv_score = uhv

            st.markdown("---")
            st.markdown("#### Predicted heat conditions")
            st.caption("\u26a0\ufe0f **Model estimate, not a satellite measurement.** The values below are produced "
                        "by a machine-learning model trained on a *synthetic, physically-grounded* corpus "
                        "(see the \U0001F4DA Methodology tab), applied to this location's real live inputs. "
                        "They are NOT satellite-retrieved Land Surface Temperature readings.")
            p1, p2 = st.columns([1, 1])
            with p1:
                st.metric("Model-estimated LST (\u00b0C)", f"{st.session_state.lst_pred:.1f} \u00b0C",
                           delta=f"{st.session_state.lst_pred - bundle.raw_inputs['air_temp_c']:+.1f} \u00b0C vs. measured air temp")
                st.caption("Model output \u00b7 not measured. Compare against the measured air temperature above, "
                            "which IS a real live observation.")
                if st.session_state.risk_proba:
                    proba_df = pd.DataFrame({"Risk category": list(st.session_state.risk_proba.keys()),
                                               "Probability": list(st.session_state.risk_proba.values())})
                    st.bar_chart(proba_df.set_index("Risk category"))
            with p2:
                risk_badge(st.session_state.risk_pred)

            st.markdown("---")
            st.markdown("#### Interactive local heat-risk map")
            st.caption("Each grid cell's land-cover **inputs** are independently queried live (real data), then "
                        "scored by the synthetic-corpus-trained model. So the spatial variation reflects real "
                        "differences in the underlying inputs, but the plotted heat values themselves are "
                        "**model estimates, not measured temperatures**.")
            gcol1, gcol2 = st.columns([1, 1])
            grid_n = gcol1.select_slider("Grid density", options=[3, 5], value=3)
            gen_grid = gcol2.button("\U0001F5FA\uFE0F Generate local heat-risk map")
            if gen_grid:
                with st.spinner(f"Querying {grid_n * grid_n} live points around this location..."):
                    try:
                        st.session_state.local_grid = cached_grid(loc["lat"], loc["lon"], radius_m / 1000,
                                                                    grid_n, loc.get("population"))
                    except lp.LocationAnalysisError as e:
                        st.error(f"\u26a0\ufe0f {e}")
            if st.session_state.local_grid is not None:
                grid_df = st.session_state.local_grid
                n_failed = int((~grid_df["live_landcover"]).sum()) if "live_landcover" in grid_df.columns else 0
                if "landcover_tier" in grid_df.columns:
                    tier_counts = grid_df["landcover_tier"].value_counts().to_dict()
                    tier_labels = {"live_osm": "OSM (live)", "live_global_fallback": "NASA POWER (fallback)",
                                    "sparse_real_zero": "OSM (real, sparse)", "unavailable": "unavailable"}
                    tier_summary = " \u00b7 ".join(f"{tier_labels.get(k, k)}: {v}" for k, v in tier_counts.items())
                    st.caption(f"Data source per grid point \u2014 {tier_summary}")
                if n_failed:
                    st.warning(f"\u26a0\ufe0f {n_failed} of {len(grid_df)} grid points could not get real data "
                                f"from either source and are shown as gray 'data unavailable' markers "
                                f"(excluded from the heat layer, not filled with a fake value).")
                grid_map = mapping.build_local_grid_map(grid_df, loc["lat"], loc["lon"], radius_m=radius_m)
                st_folium(grid_map, width=1100, height=520, key="local_grid_map")
                st.dataframe(grid_df[["lat", "lon", "LST_c", "heat_risk", "NDVI", "NDBI", "landcover_tier"]]
                             .round(3).rename(columns={"LST_c": "Model-est. LST (\u00b0C)",
                                                        "heat_risk": "Risk (model)",
                                                        "NDVI": "NDVI (proxy)", "NDBI": "NDBI (proxy)",
                                                        "landcover_tier": "Input data source"}),
                             use_container_width=True)

                st.markdown("##### \U0001F525 Detected urban heat hotspots")
                valid_grid = grid_df[grid_df["LST_c"].notna()]
                hotspots = valid_grid[valid_grid["heat_risk"].isin(["High", "Severe"])].sort_values(
                    "LST_c", ascending=False)
                if len(hotspots) == 0:
                    st.success("No High/Severe heat-risk points identified in this grid, based on the model's "
                                "classification of each point's real queried inputs.")
                else:
                    st.warning(f"**{len(hotspots)} of {len(valid_grid)}** queried points are classified High/Severe "
                                f"heat risk (hotspots) by the model, from each point's own real queried inputs.")
                    st.dataframe(
                        hotspots[["lat", "lon", "LST_c", "heat_risk", "NDVI", "NDBI"]].round(3)
                        .rename(columns={"LST_c": "Model-estimated LST (\u00b0C)", "heat_risk": "Risk (model)"}),
                        use_container_width=True, hide_index=True,
                    )
                    st.caption("Hotspot classification is a model output, not a measured thermal survey.")

            st.markdown("---")
            cmp1, cmp2 = st.columns([3, 1])
            cmp1.caption("Add this location's current analysis to the Compare Cities tab to benchmark it "
                          "against other searched locations.")
            if cmp2.button("\U0001F3D9\uFE0F Add to comparison"):
                uhv = st.session_state.get("uhv_score")
                st.session_state.compared_locations[bundle.label] = {
                    "label": bundle.label, "lat": bundle.lat, "lon": bundle.lon,
                    "lst_c": st.session_state.lst_pred, "risk": st.session_state.risk_pred,
                    "uhv_score": uhv.score if uhv else None,
                    "impervious_fraction": float(bundle.row.get("impervious_fraction", np.nan)),
                    "green_fraction": float(bundle.row.get("green_fraction", np.nan)),
                    "air_temp_c": bundle.raw_inputs["air_temp_c"],
                    "landcover_status": bundle.landcover_status,
                }
                st.success(f"Added {bundle.label} to comparison ({len(st.session_state.compared_locations)} total).")

            st.markdown("---")
            with st.expander("\U0001F4C8 Current & historical real temperature trend for this location"):
                st.caption("\U0001F7E2 **This section is the one place showing purely real measured data.** Both "
                            "charts plot real observed **air temperature** (ERA5 reanalysis via Open-Meteo) - no "
                            "synthetic values and no model involvement. Note this is air temperature, not LST, "
                            "and the forward projection is a statistical extrapolation of the real series, not a "
                            "measurement.")
                years_back = st.slider("Years of history to fetch for the long-term trend", 2, 10, 5)
                if st.button("Fetch real temperature trend"):
                    with st.spinner("Fetching historical weather (ERA5 reanalysis via Open-Meteo)..."):
                        try:
                            daily = rw.fetch_historical_daily(loc["lat"], loc["lon"], years_back=years_back)
                            recent = daily[daily["date"] >= (daily["date"].max() - pd.Timedelta(days=90))]
                            fig_r, ax_r = plt.subplots(figsize=(10, 3.5))
                            ax_r.plot(recent["date"], recent["temp_mean_c"], color="#31a354")
                            ax_r.fill_between(recent["date"], recent["temp_min_c"], recent["temp_max_c"],
                                                color="#31a354", alpha=0.15)
                            ax_r.set_ylabel("\u00b0C")
                            ax_r.set_title(f"Current trend - last 90 days of real observed daily temperature ({loc['label']})")
                            st.pyplot(fig_r)

                            monthly = rw.monthly_aggregate(daily)
                            if len(monthly) < 24:
                                st.warning(f"Only {len(monthly)} months of real data retrieved - need at least "
                                            f"24 months for a seasonal long-term forecast model to fit reliably.")
                            else:
                                combined, hw_fit = fc.forecast_series(monthly, "temp_mean_c", periods=12)
                                trend = fc.summarize_trend(combined)
                                tc1, tc2 = st.columns(2)
                                tc1.metric("Implied warming rate", f"{trend['implied_c_per_decade']} \u00b0C / decade",
                                            help="Linear trend fitted to the observed history. A statistical "
                                                  "summary of past data, not a climate projection.")
                                tc2.metric("Observed months used", len(monthly))
                                fig, ax = plt.subplots(figsize=(10, 4.5))
                                hist = combined[combined["kind"] == "history"]
                                forecast = combined[combined["kind"] == "forecast"]
                                ax.plot(hist["date"], hist["value"],
                                         label="Observed (real ERA5 reanalysis)", color="#3182bd")
                                ax.plot(forecast["date"], forecast["value"],
                                         label="Statistical forecast (Holt-Winters model)", color="#e6550d",
                                         linestyle="--")
                                ax.fill_between(forecast["date"], forecast["lower"], forecast["upper"],
                                                 color="#e6550d", alpha=0.2, label="~90% forecast interval")
                                ax.legend()
                                ax.set_ylabel("\u00b0C")
                                ax.set_title(f"Observed history + statistical forecast - {loc['label']}")
                                st.pyplot(fig)
                                st.caption(
                                    "\U0001F7E2 **Blue (solid) = real observed data** \u2014 ERA5 reanalysis air "
                                    "temperature via the Open-Meteo Historical Weather API.\n\n"
                                    "\U0001F535 **Orange (dashed) = statistical forecast** \u2014 a Holt-Winters "
                                    "extrapolation of that observed series. These are **modelled future values, "
                                    "not satellite-measured or observed data**, and carry no certainty about "
                                    "future climate. The shaded band is the model's own ~90% interval, which "
                                    "reflects only statistical fit uncertainty \u2014 not scenario, policy, or "
                                    "climate-model uncertainty.\n\n"
                                    "Note this series is **air temperature**, not LST, and is independent of "
                                    "HeatRadar's UHI model.")
                        except rw.WeatherDataError as e:
                            st.error(f"\u26a0\ufe0f {e}")

            st.markdown("---")
            with st.expander("\U0001F52C Data source & debug details (verify this analysis is location-specific)",
                              expanded=False):
                st.markdown("Use this panel to confirm every number below is specific to **this** location and "
                             "was not carried over from a previous search.")
                st.markdown(f"**Selected location:** {bundle.label}")
                st.markdown(f"**Latitude / Longitude:** `{bundle.lat:.6f}, {bundle.lon:.6f}`")
                st.markdown(f"**Season bucket used by model:** `{bundle.season}`")

                st.markdown("**Weather retrieved (live):**")
                st.json({k: round(v, 3) if isinstance(v, float) else v for k, v in bundle.raw_inputs.items()
                          if k in ["air_temp_c", "humidity_pct", "wind_speed_ms", "elevation_m", "rainfall_mm"]})
                st.caption(f"Source: {bundle.weather_source} \u00b7 status: `{bundle.weather_status}`")

                st.markdown("**Land-cover data source tier used:** "
                             f"`{bundle.landcover_status}` (live_osm = OpenStreetMap succeeded \u00b7 "
                             f"live_global_fallback = NASA POWER fallback used \u00b7 "
                             f"sparse_real_zero = OSM succeeded but found nothing nearby)")
                if bundle.osm_counts:
                    st.markdown("**OSM feature counts retrieved (live):**")
                    st.json(bundle.osm_counts)
                if bundle.climatology_debug:
                    st.markdown("**NASA POWER climatology values retrieved (live, fallback tier):**")
                    st.json(bundle.climatology_debug)
                    st.caption("`reference_lst_c_nasa_power` is an independent real satellite/reanalysis-"
                                "derived skin-temperature climatology value - compare it to this location's "
                                "own model-estimated LST above as a rough cross-check.")
                if not bundle.osm_counts and not bundle.climatology_debug:
                    st.markdown("**Land-cover source:** no source-level detail recorded for this tier.")
                st.caption(f"Source: {bundle.landcover_source} \u00b7 status: `{bundle.landcover_status}`")

                st.markdown("**Final engineered feature vector fed to the model:**")
                feat_table = bundle.row[feature_cols].astype(float).round(4).to_frame("value")
                st.dataframe(feat_table, use_container_width=True)

                st.markdown("**Prediction generated for this location:**")
                st.json({
                    "predicted_LST_c": round(st.session_state.lst_pred, 3),
                    "heat_risk": st.session_state.risk_pred,
                    "risk_probabilities": {k: round(v, 4) for k, v in (st.session_state.risk_proba or {}).items()},
                })

# ---------------------------------------------------------------------------
# TAB 3: Explain
# ---------------------------------------------------------------------------
with tabs[2]:
    st.header("\U0001F50D Explain: what's driving this location's heat risk?")
    if not st.session_state.bundle:
        st.info("Run \U0001F4CA **Analyze** for a location first.")
    else:
        bundle = st.session_state.bundle
        st.caption("\u26a0\ufe0f SHAP explains how the **synthetic-corpus-trained model** weighs this location's "
                    "real inputs. It describes the model's reasoning, not a measured physical attribution.")
        if bundle.landcover_status == "live_global_fallback":
            st.caption("\U0001F30E This explanation uses NASA POWER fallback land-cover data (OSM was "
                        "unavailable) - real and location-specific, but coarser resolution than OSM.")
        shap_model = get_shap_model()
        row_X = bundle.row[feature_cols].to_frame().T.astype(float)
        with st.spinner("Computing SHAP explanation..."):
            explainer, shap_values, X_sample = expl.compute_shap_values(shap_model, row_X, max_samples=1)
            local_df = expl.local_explanation_table(shap_values, feature_cols, row_index=0, top_n=10)

        c1, c2 = st.columns([1, 1])
        with c1:
            st.pyplot(expl.plot_local_explanation(local_df, title=f"Why {st.session_state.lst_pred:.1f}\u00b0C for {bundle.label}?"))
        with c2:
            st.markdown("#### Top contributing factors")
            for _, r in local_df.head(6).iterrows():
                direction = "\U0001F53A warms" if r["shap_value"] > 0 else "\U0001F53B cools"
                st.markdown(f"- **{r['feature']}**: {direction} the prediction by **{abs(r['shap_value']):.2f} \u00b0C**")
            st.caption("SHAP values show each feature's contribution to THIS location's prediction relative to the "
                        "model's average output across the training corpus - not a claim about absolute causation.")

        if st.session_state.get("uhv_score"):
            st.markdown("---")
            st.markdown("#### How this connects to the Urban Heat Vulnerability Score")
            uhv = st.session_state.uhv_score
            st.write(f"The factors above drive the **model-estimated LST** ({st.session_state.lst_pred:.1f}\u00b0C), "
                     f"which is the single largest weighted component (45%) of this location's "
                     f"**{uhv.score:.0f}/100 Vulnerability Score**. The remaining components - heat-risk "
                     f"probability (30%), impervious fraction (15%), and green-cover deficit (10%) - are shown "
                     f"in the Analyze tab's score breakdown table.")

# ---------------------------------------------------------------------------
# TAB 4: Simulate
# ---------------------------------------------------------------------------
with tabs[3]:
    st.header("\U0001F9EA What-If Mitigation Simulator")
    if not st.session_state.bundle:
        st.info("Run \U0001F4CA **Analyze** for a location first.")
    else:
        bundle = st.session_state.bundle
        if bundle.landcover_status == "live_global_fallback":
            st.caption("\U0001F30E This simulation starts from NASA POWER fallback land-cover data (OSM was "
                        "unavailable) - real and location-specific, but coarser resolution than OSM.")
        st.caption("Adjust hypothetical mitigation interventions and see the estimated impact on LST and the "
                    "Urban Heat Vulnerability Score for this location. \u26a0\ufe0f All figures here are outputs of "
                    "the synthetic-corpus-trained model \u2014 directional planning estimates, not validated "
                    "predictions of real-world cooling.")

        s1, s2, s3 = st.columns(3)
        delta_ndvi = s1.slider("\U0001F333 Green cover (\u0394 NDVI)", -0.3, 0.4, 0.15, 0.01, key="sim_ndvi",
                                 help="Trees, parks, green roofs. Maps to the real NDVI-derived feature.")
        delta_ndwi = s2.slider("\U0001F4A7 Water bodies (\u0394 NDWI)", -0.2, 0.3, 0.0, 0.01, key="sim_ndwi",
                                 help="Ponds, retention basins, blue infrastructure. Maps to the real NDWI-"
                                      "derived feature.")
        delta_ndbi = s3.slider("\u2600\uFE0F Cool roofs / reflective & permeable surfaces (\u0394 NDBI)",
                                 -0.3, 0.3, -0.05, 0.01, key="sim_ndbi",
                                 help="Documented approximation: the trained model represents built-environment "
                                      "thermal impact via NDBI/impervious_fraction (there is no separate albedo "
                                      "feature). Increasing surface reflectivity/permeability is modeled as an "
                                      "effective reduction along this same built-up axis - see README.")

        result = sim.run_scenario(reg_bundle["model"], reg_bundle["scaler"], reg_bundle["features"],
                                    bundle.row, delta_ndvi, delta_ndbi, delta_ndwi, ref_stats)
        r1, r2, r3 = st.columns(3)
        r1.metric("Baseline model-estimated LST", f"{result['baseline_lst_c']} \u00b0C")
        r2.metric("Scenario model-estimated LST", f"{result['scenario_lst_c']} \u00b0C", delta=f"{result['delta_c']} \u00b0C")
        r3.metric("Scenario NDVI / NDBI / NDWI (proxies)",
                   f"{result['new_ndvi']} / {result['new_ndbi']} / {result['new_ndwi']}")
        st.caption("\u26a0\ufe0f **Model-based scenario estimates.** Both figures are outputs of the "
                    "synthetic-corpus-trained model, so the \u0394 between them is a *modelled* response to "
                    "changed proxy inputs \u2014 not an observed or empirically validated cooling effect.")

        # Vulnerability score before/after (reuses the same predicted-risk
        # probabilities as a reasonable approximation for the scenario, since
        # re-running the classifier on the scenario row is also legitimate
        # and cheap - do that for full consistency).
        scen_row = result["scenario_row"]
        scen_bundle_stub = lp.LocationDataBundle(
            lat=bundle.lat, lon=bundle.lon, label=bundle.label, season=bundle.season,
            weather_source=bundle.weather_source, landcover_source=bundle.landcover_source, row=scen_row)
        scen_risk, scen_proba = lp.predict_heat_risk(clf_bundle, scen_bundle_stub)
        baseline_uhv = st.session_state.get("uhv_score")
        scenario_uhv = vscore.compute_vulnerability_score(
            result["scenario_lst_c"], scen_proba,
            float(scen_row.get("impervious_fraction", 0.0)), float(scen_row.get("green_fraction", 0.0)))

        v1, v2 = st.columns(2)
        if baseline_uhv:
            v1.metric("Baseline Vulnerability Score (model)", f"{baseline_uhv.score:.0f}/100", help=baseline_uhv.category)
        v2.metric("Scenario Vulnerability Score (model)", f"{scenario_uhv.score:.0f}/100",
                   delta=f"{scenario_uhv.score - (baseline_uhv.score if baseline_uhv else scenario_uhv.score):+.1f}",
                   delta_color="inverse", help=scenario_uhv.category)

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(["Baseline", "Scenario"], [result["baseline_lst_c"], result["scenario_lst_c"]],
               color=["#999999", "#2ca25f" if result["delta_c"] <= 0 else "#e34a33"])
        ax.set_ylabel("Model-estimated LST (\u00b0C)")
        ax.set_title("Baseline vs. scenario (model estimates)")
        st.pyplot(fig)
        st.caption(
            "**What this simulation is:** it shifts the real-data-derived NDVI/NDBI/NDWI proxy inputs by "
            "the amounts you selected, then re-runs the synthetic-corpus-trained model. Every number above "
            "is therefore a **model-based scenario estimate**, not a measured or empirically validated "
            "outcome.\n\n"
            "**Specific caveat for cool roofs / reflective & permeable surfaces:** the model has no albedo "
            "or permeability feature. That intervention is represented *indirectly* as a reduction in the "
            "NDBI (built-up) proxy \u2014 a documented modelling approximation, not a physical radiative-"
            "transfer calculation. Its estimated effect is the least directly grounded of the three "
            "interventions and should be treated as illustrative only.\n\n"
            "This simulation also does not model construction cost, feasibility, maintenance, or timeline.")

# ---------------------------------------------------------------------------
# TAB 5: Recommend
# ---------------------------------------------------------------------------
with tabs[4]:
    st.header("\U0001F4A1 Recommendations")
    if not st.session_state.bundle:
        st.info("Run \U0001F4CA **Analyze** (and optionally \U0001F50D **Explain**) for a location first.")
    else:
        bundle = st.session_state.bundle
        st.caption("\u26a0\ufe0f These recommendations are derived from this location's real live inputs combined "
                    "with the synthetic-corpus-trained model's outputs. Treat them as directional planning "
                    "guidance, not validated engineering advice \u2014 verify against real satellite retrievals "
                    "and local survey data before any operational decision.")
        if bundle.landcover_status == "live_global_fallback":
            st.caption("\U0001F30E These recommendations use NASA POWER fallback land-cover data (OSM was "
                        "unavailable) - real and location-specific, but coarser resolution than OSM.")
        risk = st.session_state.risk_pred
        impervious = bundle.row.get("impervious_fraction", np.nan)
        green = bundle.row.get("green_fraction", np.nan)
        dist_water = bundle.raw_inputs.get("dist_river_km", np.nan)
        uhv = st.session_state.get("uhv_score")

        header = f"### For {bundle.label} ({risk} heat risk"
        header += f", Vulnerability Score {uhv.score:.0f}/100)" if uhv else ")"
        st.markdown(header)
        recs = []
        if impervious > 0.6:
            recs.append(("\U0001F3D9\uFE0F High built-up density",
                          f"This location's OSM-derived impervious fraction is **{impervious:.2f}** (high). "
                          f"Cool/reflective roofing and pavement, and shaded walkways, would directly target the "
                          f"model's top built-up-related driver of heat here."))
        if green < 0.25:
            recs.append(("\U0001F333 Low green cover",
                          f"Green-space fraction is estimated at only **{green:.2f}**. Street trees, pocket parks, "
                          f"and green roofs are estimated by the model to reduce LST here (see the "
                          f"Simulate tab for an estimate)."))
        if dist_water > 1.5:
            recs.append(("\U0001F4A7 Limited proximity to water/large green space",
                          f"The nearest detected water body / large green space is roughly **{dist_water:.1f} km** "
                          f"away, reducing passive evaporative cooling. Consider blue-green infrastructure "
                          f"(retention ponds, bioswales) if feasible."))
        if risk in ("High", "Severe"):
            recs.append(("\U0001F6A8 Heat-action priority",
                          "This location falls in the model's higher heat-risk categories. Prioritize it for "
                          "cooling-center placement, outdoor-labor heat advisories, and public water points during "
                          "peak heat periods."))
        if not recs:
            recs.append(("\u2705 Relatively favorable conditions",
                          "This location's land-cover and predicted heat profile look comparatively favorable. "
                          "Focus on protecting existing green space and water bodies from future encroachment."))

        for title, text in recs:
            st.markdown(f"**{title}**")
            st.write(text)
            st.markdown("")

        st.markdown("---")
        st.markdown("#### Estimated impact of combined mitigation (model-based scenario)")
        combo = sim.run_scenario(reg_bundle["model"], reg_bundle["scaler"], reg_bundle["features"],
                                   bundle.row, delta_ndvi=0.15, delta_ndbi=-0.1, delta_ndwi=0.05, ref_stats=ref_stats)
        st.write(f"Applying a moderate combined package (+0.15 green cover, \u22120.10 built-up thermal "
                 f"mitigation via cool/reflective/permeable surfaces, +0.05 water-body proxy) to this "
                 f"location's real inputs is estimated by the model to change LST from "
                 f"**{combo['baseline_lst_c']}\u00b0C to {combo['scenario_lst_c']}\u00b0C** "
                 f"({combo['delta_c']:+.2f}\u00b0C). Adjust the exact mix in the \U0001F9EA **Simulate** tab.")
        st.caption("\u26a0\ufe0f Model-based scenario estimate, not an observed or empirically validated cooling "
                    "effect. The cool/reflective/permeable-surface component in particular is represented "
                    "indirectly through the NDBI proxy (the model has no albedo feature) - treat it as "
                    "illustrative.")

        st.markdown("---")
        st.markdown(
            """
**General mitigation menu** (apply the items above most relevant to this location's own numbers):
- **Urban greening**: street trees, green roofs/walls, pocket parks - directly reduces NDVI-related warming.
- **Cool/reflective & permeable surfaces**: high-albedo roofing, permeable pavement in dense built-up areas.
- **Water-sensitive design**: protect/restore urban water bodies and wetlands; add retention features.
- **Ventilation-aware design**: building setbacks and corridors to improve airflow in dense districts.
- **Monitoring & early warning**: use predicted heat-risk categories to prioritize summer heat-action-plan resources.

Validate any of these findings against real satellite LST/NDVI retrievals (see the Methodology tab) before
using them for an operational policy decision.
            """
        )

# ---------------------------------------------------------------------------
# TAB: Compare Cities (multi-city comparison for worldwide locations).
# Populated via the "Add to comparison" button in the Analyze tab - every
# entry is a real, independently-analyzed location (never duplicated/reused).
# ---------------------------------------------------------------------------
with tabs[5]:
    st.header("\U0001F3D9\uFE0F Multi-City Comparison")
    st.caption("Analyze several locations in the \U0001F4CA Analyze tab, click \u201cAdd to comparison\u201d for "
                "each, and compare them side by side here. \u26a0\ufe0f LST, risk and vulnerability columns are "
                "**model estimates** (synthetic-corpus-trained); air temperature is a real measurement. Each "
                "city is analyzed independently from its own live data \u2014 no values are shared between cities.")

    compared = st.session_state.compared_locations
    if not compared:
        st.info("No locations added yet. Go to \U0001F30D **Search Location** \u2192 \U0001F4CA **Analyze** \u2192 "
                 "click \u201c\U0001F3D9\uFE0F Add to comparison\u201d for each city you want to compare.")
    else:
        comp_df = pd.DataFrame(list(compared.values()))
        display_df = comp_df.rename(columns={
            "label": "Location", "lat": "Lat", "lon": "Lon", "lst_c": "Model-est. LST (\u00b0C)",
            "risk": "Heat Risk (model)", "uhv_score": "Vulnerability Score (model)",
            "impervious_fraction": "Impervious Fraction (proxy)",
            "green_fraction": "Green Fraction (proxy)", "air_temp_c": "Air Temp \u00b0C (measured)",
            "landcover_status": "Input Data Source",
        })
        st.dataframe(display_df.round(3), use_container_width=True, hide_index=True)

        cc1, cc2 = st.columns(2)
        with cc1:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            colors = [{"Low": "#2c7fb8", "Moderate": "#c9a227", "High": "#fd8d3c", "Severe": "#e31a1c"}.get(r, "#999")
                      for r in comp_df["risk"]]
            ax.bar(comp_df["label"], comp_df["lst_c"], color=colors)
            ax.set_ylabel("Model-estimated LST (\u00b0C)")
            ax.set_title("Model-estimated LST by location")
            plt.xticks(rotation=25, ha="right")
            st.pyplot(fig)
        with cc2:
            fig2, ax2 = plt.subplots(figsize=(7, 4.5))
            uhv_plot_df = comp_df.dropna(subset=["uhv_score"])
            if len(uhv_plot_df) < len(comp_df):
                st.caption(f"\u26a0\ufe0f {len(comp_df) - len(uhv_plot_df)} location(s) have no Vulnerability "
                            f"Score recorded and are omitted from this chart.")
            ax2.bar(uhv_plot_df["label"], uhv_plot_df["uhv_score"], color="#e05d44")
            ax2.set_ylabel("Vulnerability Score (0-100, model-derived)")
            ax2.set_title("Urban Heat Vulnerability Score by location")
            ax2.set_ylim(0, 100)
            plt.xticks(rotation=25, ha="right")
            st.pyplot(fig2)

        st.markdown("#### Locations on a map")
        cmp_map = mapping.build_world_search_map(zoom=2)
        for _, r in comp_df.iterrows():
            uhv_txt = f"{r['uhv_score']:.0f}" if pd.notna(r["uhv_score"]) else "n/a"
            folium.Marker(
                location=[r["lat"], r["lon"]],
                tooltip=f"{r['label']}: {r['lst_c']:.1f}\u00b0C, {r['risk']} risk, UHV {uhv_txt}",
                icon=folium.Icon(color="red", icon="fire", prefix="fa"),
            ).add_to(cmp_map)
        st_folium(cmp_map, width=1100, height=450, key="compare_map")

        remove_choice = st.selectbox("Remove a location from comparison", ["(none)"] + list(compared.keys()))
        if remove_choice != "(none)" and st.button("\U0001F5D1\uFE0F Remove"):
            del st.session_state.compared_locations[remove_choice]
            st.rerun()
        if st.button("Clear all comparisons"):
            st.session_state.compared_locations = {}
            st.rerun()

# ---------------------------------------------------------------------------
# TAB 6: Methodology & Training Data (the original Kolkata-grounded pipeline,
# preserved in full for transparency/reproducibility and for anyone studying
# how the underlying model was built and validated).
# ---------------------------------------------------------------------------
with tabs[6]:
    st.header("\U0001F4DA Methodology & Training Data")
    st.markdown(
        "The regression/classification models used throughout this app are trained **entirely on a "
        "synthetic-but-physically-grounded training corpus** (spatially anchored to real Kolkata "
        "geography, built on documented NDVI/NDBI/NDWI \u2192 LST relationships from UHI literature). They "
        "were **not** trained on real satellite observations, ground-station measurements, or any real-world "
        "labelled LST dataset - live satellite/Earth-Engine access was not available in this build "
        "environment. This tab shows that training corpus, the model comparison, and the original "
        "single-city exploratory tools - preserved in full so the methodology is transparent and reproducible."
    )

    with st.expander("\u26a0\ufe0f Full data-provenance note", expanded=False):
        st.markdown(
            "- The training corpus's NDVI/NDBI/NDWI/LST grid is generated (not downloaded from a satellite "
            "archive), anchored to real named Kolkata localities, using midpoints and directional relationships "
            "consistent with published UHI literature.\n"
            "- The model trained on this corpus is then applied, unchanged, to REAL per-location inputs "
            "(live weather + OSM land-cover proxy) everywhere else in this app - see src/location_pipeline.py.\n"
            "- Metrics below (R\u00b2, accuracy, etc.) describe performance on this synthetic training corpus, "
            "not a validated real-world accuracy claim."
        )

    meth_tabs = st.tabs(["Training corpus EDA", "Model comparison", "Kolkata reference map", "Recommendations (generic)"])

    with meth_tabs[0]:
        st.dataframe(eda.summary_statistics(spatial_raw), use_container_width=True)
        col1, col2 = st.columns(2)
        with col1:
            st.pyplot(eda.fig_lst_distribution_by_season(spatial_raw))
        with col2:
            st.pyplot(eda.fig_lst_by_landuse(spatial_raw))
        st.pyplot(eda.fig_correlation_heatmap(spatial_raw))

    with meth_tabs[1]:
        st.info("All metrics below are computed on the **synthetic training corpus**, not on real-world "
                 "observations. The high R\u00b2 reflects the generator's largely additive structure - published "
                 "UHI studies using real satellite data typically report R\u00b2 in the 0.7-0.9 range.", icon="\u26a0\uFE0F")
        st.subheader("Regression - predicting LST (\u00b0C) on the training corpus")
        st.dataframe(reg_results, use_container_width=True)
        st.bar_chart(reg_results.set_index("model")["RMSE_C"])
        st.subheader("Classification - predicting heat-risk category")
        st.dataframe(clf_results, use_container_width=True)
        st.bar_chart(clf_results.set_index("model")["F1_macro"])

    with meth_tabs[2]:
        season_choice = st.selectbox("Season", fe.SEASON_ORDER, index=2, key="kolkata_map_season")
        kolkata_model_df, _ = fe.build_model_table(spatial_raw)
        m = mapping.build_heat_risk_map(kolkata_model_df, season_choice)
        st_folium(m, width=1100, height=550, key="kolkata_ref_map")

    with meth_tabs[3]:
        st.markdown(
            """
General, literature-grounded UHI mitigation strategies (see the \U0001F4A1 **Recommend** tab for
recommendations tailored to your searched location's actual data):

1. **Targeted urban greening** in the highest-LST districts identified by the model.
2. **Cool/reflective materials** (roofs, pavements) in dense built-up zones.
3. **Water-sensitive urban design** - protect and restore urban water bodies and wetlands.
4. **Monitoring & early warning** - prioritize heat-action-plan resources using risk classification output.
5. **Validate with real satellite data** before using any of this for an operational policy decision.
            """
        )
