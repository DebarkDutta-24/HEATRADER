# 🌡️ HeatRadar — Urban Heat Island Prediction & Risk Assessment

HeatRadar is a worldwide dashboard for analyzing urban heat risk. Search any
city or coordinate on Earth to fetch **real live environmental inputs** for
that exact point (where such data is available), then get a
**model-estimated** Land Surface Temperature and a 0–100 Urban Heat
Vulnerability Score, understand *why* with explainable AI, detect heat
hotspots, simulate mitigation strategies, compare multiple cities side by
side, and get location-specific recommendations.

> **⚠️ Read this before interpreting any number.** HeatRadar's *inputs* are
> real and live where available (weather, land-cover features, climatology) —
> and where they aren't, the app says so rather than substituting anything.
> Its *heat outputs* — estimated LST, risk class, vulnerability score,
> hotspots, simulations — come from a machine-learning model **trained on a
> synthetic, physically-grounded corpus, not on real satellite observations**.
> They are **model estimates, never satellite-measured Land Surface
> Temperature**. Every figure in the UI is labeled with which category it
> belongs to.

**Workflow:** 🌍 Search Location → 📊 Analyze → 🔍 Explain → 🧪 Simulate → 💡 Recommend
**Plus:** 🏙️ Compare Cities (multi-city benchmarking)

---

## ⚠️ Strict data-integrity policy — read this first

**HeatRadar never fabricates, randomizes, or silently reuses data.** Every
input feeding a map, score, chart, estimate, comparison, trend, hotspot, or
recommendation is genuine data retrieved live for the exact location you
selected, **where such data is available for that location**. If real input
data cannot be retrieved, HeatRadar shows a plain **"❌ Data unavailable"**
message instead of generating, guessing, or substituting a placeholder value.
There is no configuration option to turn this off.

Note the scope of that guarantee precisely: it covers the **inputs**. The
heat **outputs** computed from those inputs (estimated LST, risk class,
vulnerability score, hotspot flags, simulation results) are produced by an ML
model trained on a synthetic-but-physically-grounded corpus — see
[The underlying ML model](#the-underlying-ml-model) below.

### The four data categories, and how to tell them apart

HeatRadar distinguishes **four** kinds of value. Every figure in the UI is
labelled with which one it is:

| # | Category | What it means | Where it appears |
|---|---|---|---|
| 1 | 🟢 **Real observed data** | Actually measured or reanalysis-derived for your exact location, fetched live | Current conditions (temp, humidity, wind, elevation), OSM feature counts, NASA POWER climatology, the observed portion of the trend chart |
| 2 | 🟡 **Derived proxies** | Computed *from* category-1 data via a disclosed formula. Real-data-driven, but **not** direct measurements and **not** satellite spectral bands | NDVI / NDBI / NDWI proxies, impervious & green fractions, distance-to-green/water |
| 3 | 🔵 **Synthetic training data** | The corpus the ML model was trained on. Physically grounded and documented, but **generated, not observed** | Methodology tab only — never mixed into a location's analysis |
| 4 | 🔵 **Model estimates** | Outputs of the category-3-trained model applied to category-1/2 inputs. **Estimates, never measurements** | Estimated LST, heat-risk class, vulnerability score, hotspot flags, all What-If scenario results, and the forecast portion of the trend chart |

**Sources for each real input (category 1):**

| Type | What it is | Source |
|---|---|---|
| 🟢 Real, live, measured/reanalysis | Current & historical weather (temperature, humidity, wind, elevation, precipitation) | [Open-Meteo](https://open-meteo.com) Forecast & Historical Weather APIs |
| 🟢 Real, live geocoding | Worldwide place search → coordinates, country, population | [Open-Meteo Geocoding API](https://open-meteo.com/en/docs/geocoding-api) |
| 🟢 Real, live land-cover (preferred) | Building / vegetation / water feature counts within a radius | [OpenStreetMap Overpass API](https://overpass-api.de) |
| 🟢 Real, live land-cover (automatic fallback) | Satellite/reanalysis surface temperature & soil moisture climatology + real population | [NASA POWER](https://power.larc.nasa.gov) Climatology API |
| 🟡 Real-data-derived proxy | NDVI/NDBI/NDWI *estimated* from the real inputs above via a documented, disclosed formula (not a satellite spectral band) | Derived in `src/landcover_osm.py` / `src/global_fallback.py` |
| 🔵 Synthetic training corpus | Used ONLY to train the underlying ML model (documented, physically-grounded, anchored to real Kolkata geography) | `src/data_generation.py`, shown only in the Methodology tab |
| 🔵 **Model outputs** | **Estimated LST, heat-risk class, vulnerability score, hotspot flags, What-If scenario results, and forecast values** — produced by the synthetic-corpus-trained model (or, for forecasts, a Holt-Winters extrapolation). **Estimates, NOT measurements, NOT satellite LST retrievals.** | `src/models.py`, `src/vulnerability_score.py`, `src/simulation.py`, `src/forecasting.py` |

Every value HeatRadar displays is labeled with which of these categories it
falls into, and the exact data source is shown wherever a number appears
(current-conditions cards, the debug panel, map popups, comparison tables).

**The one section whose historical portion is purely real measured data** is
the "Current & historical real temperature trend" expander in the Analyze tab
— its observed series is real ERA5 air temperature with no UHI-model
involvement. Two caveats even there: it is **air temperature, not LST**, and
its **forward line is a statistical Holt-Winters forecast** (plotted dashed
and labelled as such), which is a modelled future value, not a measured or
satellite-observed one.

### Why not 100% true satellite NDVI/LST everywhere?
True satellite spectral NDVI/NDBI/NDWI/LST require an authenticated Google
Earth Engine / USGS / Sentinel Hub session, which is not available keylessly
in a lightweight, installable app — and this project was built in a sandboxed
environment with no general internet access at all (only Python/OS package
registries), so live satellite pulls could not even be attempted during
development. Rather than fabricate "measured" spectral values, HeatRadar:

1. Fetches **real, live weather** from Open-Meteo — genuinely real, worldwide, no key needed.
2. Fetches **real land-cover data** through a two-tier chain — OSM first
   (finest detail), automatically falling over to NASA POWER + population
   (independent US-government infrastructure) if OSM fails — both real,
   never a third "made-up" tier.
3. Derives an honestly-labeled NDVI/NDBI/NDWI-style **proxy** from those real
   inputs using a disclosed formula, then runs it through the ML model
   described below — whose output is a **model estimate of LST, not a
   measured or satellite-retrieved value**.

### The underlying ML model
The regression/classification models are **trained entirely on a
synthetic-but-physically-grounded corpus** (documented fully in the
Methodology tab and in `src/data_generation.py`). They were **not** trained
on real satellite observations, real ground-station measurements, or any
real-world labelled LST dataset — no such archive was reachable during
development. The corpus encodes the *direction and rough magnitude*
of well-established UHI relationships (LST rises with built-up density,
falls with vegetation/water proximity) — what generalizes to a real searched
location is the **learned relationship** between features and LST, applied
to that location's real inputs, not any Kolkata-specific number. This is a
disclosed limitation, not a hidden one — validate against real satellite
retrievals before using this for any operational decision.

**Because of this, HeatRadar never presents its LST figures as satellite
measurements.** Every place an estimated LST appears in the UI it is labeled
"Model-estimated LST" (or equivalent), with a caption stating it is a model
output rather than a satellite-retrieved reading. The model-fit metrics shown
in the sidebar and Methodology tab (RMSE, R², accuracy) are measured on the
synthetic training corpus only and are explicitly **not** validated accuracy
against real-world observations.

### 🌐 Live network calls could not be executed during development
This build environment can only reach package registries (PyPI/npm/GitHub
etc.), not general internet APIs. All live-data modules
(`src/geo_search.py`, `src/real_weather.py`, `src/landcover_osm.py`,
`src/global_fallback.py`) were written against each API's documented
contract and unit-tested with **mocked HTTP responses** (30+ tests in
`tests/test_real_data_integration.py`, covering successful parsing,
malformed responses, and every network-failure path). **Run HeatRadar on a
machine with normal internet access** to exercise the live calls end to end.

---

## ✨ Features

| Feature | Where | Notes |
|---|---|---|
| 🌍 Global search + interactive map | Search Location tab | Type any place name or click anywhere on the world map; both paths correctly select and store the location |
| 📊 Location-specific analysis | Analyze tab | 🟢 Real weather + 🟢 real land-cover inputs → 🔵 **model-estimated** LST & heat-risk category, verified different for different locations |
| 🗺️ Interactive local heat-risk map | Analyze tab | Each grid cell's *inputs* are independently live-queried (genuine spatial variation, not interpolation); the plotted heat values are 🔵 model estimates |
| 🔥 Urban heat hotspot detection | Analyze tab (local grid section) | 🔵 Model classification of High/Severe-risk grid cells, each from its own real queried inputs — not a measured thermal survey |
| 🔍 Explainable AI (SHAP) | Explain tab | Signed, per-feature contribution chart showing what drives *this* location's model estimate — explains the model's reasoning, not physical causation |
| 🧪 What-if mitigation simulator | Simulate tab | Three intervention axes: green cover (NDVI), water bodies (NDWI), cool-roof/reflective/permeable surfaces (NDBI). 🔵 Directional model estimates, not validated real-world cooling |
| 🏙️ Multi-city comparison | Compare Cities tab | Add any number of analyzed cities; compare 🔵 model-estimated LST/risk/score plus 🟢 measured air temperature. Each city analyzed independently — no shared values |
| 📈 Historical & current trend | Analyze tab (expander) | 🟢 **Observed history:** real ERA5 daily *air temperature* (90-day trend + multi-year series) — the one section with no UHI-model involvement. 🔵 **Forward line is a statistical Holt-Winters forecast**, plotted dashed and labelled as such — a modelled future value, not measured or satellite-observed |
| 🌡️ Urban Heat Vulnerability Score (0–100) | Analyze / Explain / Simulate / Recommend / Compare | 🔵 Model-derived index: transparent weighted composite of model outputs + real-input-derived proxies — formula fully disclosed below |
| 💡 Smart, location-specific recommendations | Recommend tab | Derived from this location's 🟢 real inputs and 🔵 model outputs, with a quantified estimated mitigation impact. Directional guidance, not engineering advice |
| 🔬 Data source & debug panel | Analyze tab | Shows selected location, lat/lon, retrieved weather, OSM/NASA POWER values, which source tier was used, final feature vector, and resulting estimate — so every number is independently verifiable |

### About the mitigation simulator's intervention mapping

**All What-If results are model-based scenario estimates**, not observed or
empirically validated cooling effects. The simulator shifts the real-data-
derived proxy inputs by the amount you choose and re-runs the
synthetic-corpus-trained model; the reported Δ is that model's response.

The model has three land-cover features (NDVI, NDBI, NDWI), and HeatRadar's
intervention types are mapped onto these *existing* features rather than
inventing new ones:

| Intervention | Mapped to | Grounding |
|---|---|---|
| **Green cover** (trees, parks, green roofs) | `Δ NDVI` | Direct — vegetation is what NDVI represents |
| **Water bodies** (ponds, retention basins, blue infrastructure) | `Δ NDWI` | Direct — surface water is what NDWI represents |
| **Cool roofs & reflective/permeable surfaces** | `Δ NDBI` | ⚠️ **Indirect approximation** — see below |

⚠️ **Important caveat on the cool-roof / reflective-surface intervention.**
The model has **no albedo or permeability feature**. Increasing surface
reflectivity or permeability is represented *indirectly* as a reduction in
the NDBI (built-up) proxy. This is a documented modelling approximation, not
a physical radiative-transfer calculation: a cool roof does not actually
reduce built-up density, and the model cannot distinguish "the same building
painted white" from "less building". Of the three interventions, this one's
estimated effect is **the least directly grounded and should be treated as
illustrative only**. This caveat appears in the Simulate tab's slider
tooltip, beneath the scenario results, and in the Recommend tab.

None of the simulator's outputs model construction cost, feasibility,
maintenance, or timeline.

### About the Urban Heat Vulnerability Score
```
Score = 0.45 x norm(model-estimated LST, 15-45C)          <- model output
      + 0.30 x sum(risk-class probability x class midpoint) <- model output
        [Low=12.5, Moderate=37.5, High=62.5, Severe=87.5]
      + 0.15 x impervious_fraction x 100                   <- real-input-derived proxy
      + 0.10 x (1 - green_fraction) x 100                  <- real-input-derived proxy
```
**This is a model-derived index, not a measurement.** Two of its four
components are outputs of the synthetic-corpus-trained model; the other two
are proxies derived from this location's real live inputs. All four are
already-computed values for the specific analyzed location (see
`src/vulnerability_score.py`) — nothing is generated independently of that
location's data. Weights are fixed, disclosed constants — not fitted, not
tuned to produce a particular result, and never randomized. If probability
data isn't available, the risk-component weight is proportionally
redistributed across the remaining three (never silently dropped to a wrong
value).

---

## 🐛 Bugfixes carried forward from earlier iterations

1. **Search box now reliably selects a location.** Streamlit reruns the
   entire script on every interaction; results used to render only inside
   `if search_clicked:`, so clicking a result's "Select" button (a *new*
   rerun where `search_clicked` is `False` again) made the button vanish
   before its own click could be processed. Search results now persist in
   `st.session_state` independently of the Search button's one-shot state.
2. **Different locations now reliably produce different results.** The
   land-cover fetch used to silently substitute a fixed generic value on
   failure, so if OpenStreetMap was down for a session, every location
   looked artificially similar. That fallback is now real (NASA POWER), and
   if even that fails, HeatRadar shows "Data unavailable" — never fabricates.
3. **Overpass 403/406/502 no longer breaks the app.** OSM is now optional
   and preferred, not a hard dependency; a proper User-Agent was added
   (missing headers are a common real cause of 403/406 rejections), and
   requests fail over across 3 independent Overpass mirrors before falling
   back to the fully independent NASA POWER data source.
4. **Data-provenance wording corrected throughout the UI.** The headline
   metric formerly read "Predicted Land Surface Temperature", which could be
   misread as a satellite retrieval; it is now "Model-estimated LST" with an
   explicit caption. Every tab now distinguishes 🟢 real live inputs from
   🟡 derived proxies from 🔵 synthetic-corpus-trained model outputs, the
   sidebar model metrics are flagged as training-corpus-only (not validated
   real-world accuracy), and stale text referencing the long-removed generic
   placeholder fallback was deleted. No features or logic changed — wording
   and labels only.

See `tests/test_real_data_integration.py` for the regression tests proving
each of these, including a test that simulates all four benchmark cities
(Kolkata, Tokyo, Dubai, New York) with Overpass completely unreachable and
verifies they still produce four genuinely distinct, physically sensible
results via the NASA POWER fallback.

---

## Project structure

```
heatradar/
├── app.py                     # Streamlit dashboard (6 tabs: 5-stage workflow + Compare Cities + Methodology)
├── run.sh                     # One-command setup + test + launch (Linux/macOS)
├── run.bat                    # One-command setup + test + launch (Windows)
├── requirements.txt
├── README.md
├── src/
│   ├── geography.py            # Training-corpus geography (Kolkata-anchored) + universal season helper
│   ├── data_generation.py      # Synthetic training-corpus generator (see data-integrity note above)
│   ├── feature_engineering.py  # Universal feature schema (works for any lat/lon on Earth)
│   ├── models.py               # Regression + classification training & comparison
│   ├── explainability.py       # SHAP: global importance + single-location signed explanation
│   ├── forecasting.py          # Holt-Winters forecasting (real or training-corpus series)
│   ├── simulation.py           # Green cover / water bodies / cool-roof-reflective-permeable simulator
│   ├── vulnerability_score.py  # 0-100 Urban Heat Vulnerability Score (transparent composite)
│   ├── eda.py                  # EDA plot functions (Methodology tab)
│   ├── mapping.py              # Folium maps: world search map, local live-grid map, comparison map
│   ├── geo_search.py           # Worldwide geocoding (Open-Meteo Geocoding API)
│   ├── real_weather.py         # Real current + historical weather (Open-Meteo)
│   ├── landcover_osm.py        # Real OSM-derived land-cover proxy (Overpass API, preferred/optional)
│   ├── global_fallback.py      # Real NASA POWER climatology + population fallback (automatic)
│   ├── location_pipeline.py    # Orchestrates real data -> the trained models -> predictions
│   └── pipeline.py             # Training-corpus orchestration (data -> features -> models -> save)
├── tests/                      # 54 pytest tests (all passing)
│   ├── test_data_generation.py
│   ├── test_feature_engineering.py
│   ├── test_models_and_pipeline.py
│   └── test_real_data_integration.py   # Mocked tests for all live-data modules + multi-city checks
├── data/
│   ├── raw/                    # Generated training-corpus CSVs
│   └── processed/              # Model-ready feature table
└── outputs/
    └── models/                 # Saved best regressor/classifier (joblib) + reference stats
```

---

## Dependencies

See `requirements.txt` for exact pinned versions. Core stack:
`pandas`, `numpy`, `scikit-learn`, `xgboost`, `shap`, `statsmodels`,
`matplotlib`, `seaborn`, `requests`, `folium`, `streamlit`,
`streamlit-folium`, `joblib`, `pytest`. Tested with **Python 3.12** (3.10+
should work). No paid or keyed external APIs are used anywhere.

---

## 🪟 Installation & run — Windows (exact commands)

Open **Command Prompt** (or PowerShell) in the extracted `heatradar` folder.

### Option A — one command (recommended)
```bat
run.bat
```
This creates a virtual environment, installs dependencies, runs the test
suite, builds the pipeline artifacts, and launches the dashboard at
`http://localhost:8501`.

### Option B — manual, step by step
```bat
cd heatradar

python -m venv .venv

.venv\Scripts\activate.bat

python -m pip install --upgrade pip
pip install -r requirements.txt

pytest tests\ -v

python -m src.pipeline

streamlit run app.py
```
If `python` isn't recognized, try `py` instead (e.g. `py -m venv .venv`).
To stop the app, press `Ctrl+C` in the terminal. To leave the virtual
environment afterward, run `deactivate`.

---

## 🐧🍎 Installation & run — Linux / macOS

```bash
cd heatradar
chmod +x run.sh
./run.sh
```
or manually:
```bash
cd heatradar
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# externally-managed systems may need: pip install -r requirements.txt --break-system-packages
pytest tests/ -v
python -m src.pipeline
streamlit run app.py
```

**Internet access is required at runtime** for Search/Analyze/Explain/
Simulate/Recommend/Compare (to reach Open-Meteo, OpenStreetMap, and NASA
POWER). The Methodology tab works fully offline. No API keys are needed
anywhere.

---

## Methodology summary (for a project report / paper)

1. **Universal feature schema**: NDVI, NDBI, NDWI, elevation, air
   temperature, humidity, rainfall, wind speed, distance-to-water,
   distance-to-green-space, plus derived composites (built-vegetation gap,
   green/impervious fraction, moisture index, heat index) and
   hemisphere-aware standard-season dummies — every one computable for any
   point on Earth from live data.
2. **Training corpus**: a 55x55 spatial grid x 4 seasons (12,100 rows)
   generated with documented, physically-grounded NDVI/NDBI/NDWI->LST
   relationships anchored to real Kolkata geography (Methodology tab).
   Regression (LST) and classification (4-class heat-risk from per-season
   LST quartiles) models are trained and compared on this corpus.
3. **Real-location inference**: for any searched location, real weather
   (Open-Meteo) and real land-cover data (OSM, automatically falling back to
   NASA POWER + population) are assembled into the same feature schema and
   passed through the trained models — no retraining per location, no data
   reused across locations. The resulting LST figure is a **model estimate**,
   not a satellite retrieval.
4. **Explainability**: SHAP TreeExplainer on a Random Forest, both globally
   (training corpus) and per-location (signed local contribution chart).
   Explains the model's weighting, not measured physical causation.
5. **Vulnerability scoring**: a disclosed, fixed-weight composite of
   model-estimated LST, model risk-class probabilities, and real-input-derived
   land-cover proxies (see the formula above) — a model-derived index.
6. **Forecasting**: Holt-Winters exponential smoothing applied to a
   location's real historical monthly *air temperature* series (24+ months of
   real data required), plus a real 90-day recent-trend chart. This is the
   only part of the app with no model-estimated heat values in it.
7. **What-if simulation**: recomputes NDVI/NDBI/NDWI-dependent engineered
   features under a hypothetical mitigation scenario and re-runs the trained
   regressor and classifier, including the Vulnerability Score impact.
   Directional estimates only — not validated real-world cooling predictions.
8. **Multi-city comparison**: every added city is independently analyzed
   through the identical pipeline above — no shared or reused data between
   cities.

## Suggested next steps if extending this for a real research paper
- Swap the training corpus for real Landsat 8/9 or Sentinel-2 imagery via
  Google Earth Engine (a loader stub is documented in `src/data_generation.py`).
- Replace the OSM/NASA-POWER-derived proxy with true satellite-derived
  NDVI/NDBI/NDWI once satellite access is available, keeping the same schema.
- Validate the model's real-location predictions against ground-truth LST
  from MODIS/Landsat thermal bands for a sample of searched cities.
- Extend `build_local_heat_grid` to a finer, larger grid for publication-
  quality spatial maps (mind Overpass's fair-use rate limits).

---

## Testing

```bash
pytest tests/ -v
```
54 tests covering: training-corpus physics sanity checks, feature
engineering correctness, model training and comparison, the what-if
simulator (including the water-bodies/NDWI axis), forecasting, and 30+
mocked live-data integration tests (geocoding, weather, OSM, NASA POWER
fallback, and end-to-end multi-city differentiation — including a scenario
that simulates Overpass being completely unreachable for all four benchmark
cities simultaneously and verifies HeatRadar still produces four distinct,
physically sensible results via the real NASA POWER fallback).
