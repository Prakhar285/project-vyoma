# Project Vyoma

**Multi-Hazard Orbital Observatory and Early Warning System**

Built for **AICUXORA 2027 (IncuX AI Hackathon)** — Space Technology Track, Problem Statement #4.

---

## Overview

Emergency response teams, district disaster authorities (SDMA/DDMA), and infrastructure operators routinely lose critical lead time during compounding disasters because hazard intelligence is fragmented across disconnected portals. Seismic bulletins, point weather forecasts, thermal hotspot CSVs, and optical damage assessments live in separate tools, and cloud-only dashboards frequently stall when severe weather degrades field internet connectivity.

**Project Vyoma** unifies live global seismic streams, point meteorological forecasts, active satellite thermal hotspots, and pixel-level optical change detection (NDWI/NBR) inside a single lightweight Python and Streamlit console. A Recall-tuned Random Forest classifier fuses satellite and weather signals into explainable risk tiers (`Low`, `Moderate`, `High`, `Critical`) and degrades gracefully to local offline caches whenever network connectivity drops.

---

## Key Capabilities

- **I. Orbital Dispatch (Live Global Telemetry):** Toggleable 3D Orthographic Globe and 2D Natural Earth Atlas plotting 24-hour USGS earthquakes, NASA FIRMS VIIRS thermal hotspots, and live Open-Meteo weather KPIs (precipitation, 10m wind speed, temperature, relative humidity, and nearby Fire Radiative Power within a ~220 km radius) for preset hubs or any custom coordinates on Earth.
- **II. Spectral Optics (Satellite Change Engine):** Vectorized NumPy pre/post spectral analysis for Flood Inundation (`NDWI`) and Wildfire Burn Scars (`NBR`), complete with interactive detection threshold sliders, three side-by-side heatmaps, and instant affected-area metrics (`km^2` and percentage of tile).
- **III. Risk Observatory (ML Inference & What-If Simulator):** Real-time risk scoring driven by Tab I live telemetry, paired with a 6-slider What-If Stress Simulator and one-click scenario presets (`Calm Baseline`, `Extreme Flood`, `Severe Wildfire`) with ranked feature driver attributions.
- **Offline Archive Mode (Fail-Safe Resilience):** Automatic timeout guards, 300-second feed caching (`@st.cache_data`), curated local fallback baselines, and a manual Offline Archive toggle with transparent live/cached provenance badges.

---

## System Architecture

```text
External & Local Sources          Processing & ML Core                Observatory UI
------------------------          --------------------                --------------
USGS 24h Earthquakes  --\
Open-Meteo Weather    ---+---> src/data_ingestion.py ----------------> Tab I: Orbital Dispatch
NASA FIRMS (VIIRS)    --/      (Timeout Guard + ~220 km FRP Filter)    (3D Globe / 2D Atlas)
Offline Cache (.csv)  --'                 |
                                          v
Validation Tiles (.npy) -----> src/spectral_engine.py ---------------> Tab II: Spectral Optics
(100x100x3: G, NIR, SWIR)      (NDWI & NBR Change Maps)                (Pre / Post / Delta)
                                          |
                                          v
models/risk_model.joblib ----> src/risk_model.py --------------------> Tab III: Risk Observatory
(Recall-Tuned RF, 150 trees)   (4 Risk Tiers + Ranked Drivers)         (Live Score + Simulator)
```

| Architecture Layer | Key Modules | Operational Role & Data Contract |
| :--- | :--- | :--- |
| **1. Telemetry & Cache** | `src/data_ingestion.py`, `data/firms_sample.csv` | Queries USGS, Open-Meteo, and NASA FIRMS with timeout guards and automatic failover; computes nearby max FRP (~220 km radius) and returns `(payload, source_badge)`. |
| **2. Spectral Engine** | `src/spectral_engine.py`, `data/tiles/*.npy` | Computes pre/post NDWI (flood) and NBR (wildfire) change maps across 3-band (Green, NIR, SWIR) validation tiles at 10m pixel resolution, outputting delta maps, `km^2`, `%`, and `mean_delta`. |
| **3. ML Risk Pipeline** | `src/train_model.py`, `src/risk_model.py`, `models/risk_model.joblib` | Scores a 6-feature input vector (`rainfall`, `wind`, `temp`, `humidity`, `frp`, `spectral_delta`) into 4 severity tiers with class confidence and ranked feature attributions. |
| **4. Mission Control UI** | `app.py` | Streamlit dashboard with 300s TTL caching, preset hubs and custom lat/lon controls, manual Offline Archive override, and three interactive operational tabs. |

---

## Spectral Math & Model Performance

### Spectral Change Detection (`src/spectral_engine.py`)
Evaluated using vectorized NumPy operations over calibrated `100 x 100 x 3` tiles (`0.0001 km^2` per pixel, directly compatible with Sentinel-2 bands B3, B8, and B12):

- **Flood Inundation (NDWI):** `NDWI = (Green - NIR) / (Green + NIR + 1e-6)`
  - Threshold: `Delta NDWI (Post - Pre) > 0.25`
  - Validation Output: **0.3031 km^2** inundated (**30.31%** of tile)
- **Wildfire Burn Scar (NBR):** `NBR = (NIR - SWIR) / (NIR + SWIR + 1e-6)`
  - Threshold: `Delta NBR (Pre - Post) > 0.27`
  - Validation Output: **0.1963 km^2** burned (**19.63%** of tile)

### Recall-Tuned Random Forest (`src/risk_model.py`)
Trained as a 150-tree ensemble (`max_depth=12`, `class_weight="balanced"`) with Gaussian sensor noise (`sigma = 5.0`) to prioritize catching severe events over raw accuracy.

| Metric | Value |
| :--- | :--- |
| Overall Test Accuracy | **86.8%** |
| Critical Risk Recall | **81.1%** |
| High Risk Recall | **78.5%** |

**Multi-Source Feature Fusion Split (50.3% Satellite / 49.7% Weather):**

| Feature | Signal Source | Importance Share |
| :--- | :--- | :--- |
| `spectral_delta` (Delta NDWI / Delta NBR) | Satellite | 30.3% |
| `frp` (Fire Radiative Power) | Satellite | 20.0% |
| `rainfall` (24h / Live Precipitation) | Weather | 18.9% |
| `wind` (10m Surface Wind Speed) | Weather | 14.9% |
| `humidity` (Relative Humidity) | Weather | 8.1% |
| `temp` (Ambient Temperature) | Weather | 7.9% |

---

## Repository Structure

```text
project-vyoma/
|-- app.py                      # Main 3-tab Streamlit Observatory dashboard
|-- requirements.txt            # Python dependencies
|-- data/
|   |-- firms_sample.csv        # Curated NASA FIRMS fallback hotspot archive
|   `-- tiles/                  # Pre/post 3-band validation imagery tiles (.npy)
|-- models/
|   |-- risk_model.joblib       # Serialized Recall-tuned Random Forest model
|   `-- metrics.json            # Evaluation metrics and feature importances
`-- src/
    |-- __init__.py
    |-- data_ingestion.py       # Live USGS, Open-Meteo, NASA FIRMS + offline fallback
    |-- spectral_engine.py      # Vectorized NDWI / NBR change detection engine
    |-- risk_model.py           # Model loader and real-time risk inference
    `-- train_model.py          # Model training and evaluation pipeline
```

---

## Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/Prakhar285/project-vyoma.git
cd project-vyoma
```

### 2. Create and Activate a Virtual Environment
**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Verify Backend Modules (Optional)
```bash
python src/spectral_engine.py
python src/risk_model.py
python src/data_ingestion.py
```

### 5. Launch the Dashboard
```bash
streamlit run app.py
```

---

## Current Scope & Scale-Up Roadmap

### Prototype Boundaries
- **Live Globally Today:** Open-Meteo weather, USGS 24-hour earthquakes, and NASA FIRMS thermal hotspots ingest real-time global feeds for any coordinates and feed directly into live risk scoring.
- **Validated Optical Tiles:** Tab II evaluates calibrated Sentinel-2-equivalent `.npy` tiles (bands B3, B8, B12) so demonstrations execute instantaneously without 500 MB GeoTIFF downloads.
- **Synthetic Training Baseline:** The Random Forest classifier is trained on physics-grounded multi-hazard simulations with realistic sensor noise rather than multi-decade historical archives.

### Production Roadmap
1. **Live Optical Imagery Integration:** Swap the local `.npy` tile loader for Copernicus Sentinel Hub or Google Earth Engine APIs with automated cloud masking, requiring zero changes to `src/spectral_engine.py`.
2. **Historical ML Calibration:** Retrain the existing scikit-learn pipeline on multi-year historical records (EM-DAT, NOAA, IMD, and VIIRS archives) for region-calibrated risk probabilities.
3. **Automated Alert Dispatch:** Add multi-region watchlist APIs and webhook integrations (SMS, Telegram, and Common Alerting Protocol) for district emergency authorities and infrastructure operators.

---

## Team

- **Prakhar Mouli** — NIT Agartala (Backend Architecture, Spectral Engine, ML Pipeline)
- **Ayush Kr Saw** — BIT Mesra (Observatory Dashboard UI, Live Telemetry Ingestion)
