# Spatiotemporal Threat & Conflict Risk Early-Warning System for India

A modular, leakage-free probabilistic early-warning pipeline, FastAPI inference server, and dark-mode Streamlit Command Center forecasting weekly district-level conflict risk across **589 Indian districts** using **UCDP GED v26.1** (`2015–2025`), **India Admin-2 GeoJSON**, **libpysal Queen Contiguity Spatial Lags**, **NetworkX Corridor Centralities**, **Two-Stage Hurdle XGBoost + Isotonic Calibration**, **MAPIE Conformal Uncertainty**, and **TreeSHAP** explainability.

---

## System Architecture

```mermaid
flowchart TB
    subgraph L1[Layer 1: Data Ingestion & Caching]
        UCDP[UCDP GED v26.1<br/>3,568 India Events >= 2015]
        GEO[India Admin-2 GeoJSON<br/>589 District Polygons]
        GDELT[GDELT DOC 2.0 API<br/>Live Media Tone & Headlines]
    end

    subgraph L2[Layer 2: Spatiotemporal & Spatial Graph Engine]
        PANEL[Balanced District x ISO-Week Grid<br/>337,497 Rows | Strictly Past Lags]
        QUEEN[libpysal Queen Spatial Weights W<br/>Row-Standardized Contiguity]
        GRAPH[NetworkX Conflict Corridor Graph<br/>Betweenness & Weighted PageRank]
    end

    subgraph L3[Layer 3: Hurdle Modeling, Uncertainty & XAI]
        STAGE1[Stage 1: XGBClassifier + Isotonic<br/>Calibrated P-Incident]
        STAGE2[Stage 2: XGBRegressor<br/>Expected Severity & Impact]
        MAPIE[MAPIE v1 Conformal Wrappers<br/>Prediction Sets & 90% Intervals]
        SHAP[TreeSHAP + Counterfactual Engine<br/>Local Drivers & Alert Thresholds]
    end

    subgraph L4[Layer 4: Operational Delivery]
        API[FastAPI Inference Server<br/>/health /api/risk-map /explain /simulate]
        UI[Streamlit Command Center<br/>Geospatial Radar | What-If Lab | Benchmarks]
        PDF[fpdf2 1-Page Executive SITREP PDF]
    end

    UCDP & GEO --> PANEL --> QUEEN & GRAPH
    QUEEN & GRAPH --> STAGE1 & STAGE2
    STAGE1 & STAGE2 --> MAPIE --> SHAP
    SHAP & GDELT --> API & UI --> PDF
```

---

## Repository Layout

```text
├── .github/workflows/weekly_refresh.yml   # Scheduled weekly refresh & pytest CI
├── .streamlit/config.toml                 # Obsidian dark-mode Streamlit theme
├── artifacts/                             # Precomputed models, GeoJSON, metrics, 52w panel
├── dashboard/app.py                       # 3-Tab Dark-Mode Executive Streamlit Command Center
├── src/
│   ├── config.py                          # Centralized paths, risk thresholds, 15-feature schema
│   ├── pipeline.py                        # End-to-end training, validation & artifact CLI
│   ├── ingestion/fetch_data.py            # UCDP GED, India GeoJSON & GDELT DOC 2.0 fetchers
│   ├── features/panel_builder.py          # District x ISO-Week grid & past-only lags
│   ├── features/spatial_graph.py          # libpysal Queen lags, Moran's I & NetworkX centralities
│   ├── models/hurdle_pipeline.py          # Stage 1 XGB + Isotonic, Stage 2 Severity XGB
│   ├── models/uncertainty.py              # MAPIE v1 SplitConformal + empirical bootstrap CIs
│   ├── models/validation.py               # Walk-Forward (2w embargo), Bootstrap p-val, PSI, Decay
│   ├── models/explainability.py           # TreeSHAP attributions & counterfactual thresholds
│   ├── reporting/sitrep_pdf.py            # fpdf2 1-page Executive SITREP PDF generator
│   └── api/main.py                        # FastAPI server
├── tests/test_pipeline_integrity.py       # Pytest verification suite
├── Dockerfile                             # Containerized Streamlit / FastAPI image
└── requirements.txt                       # Pinned dependencies (Streamlit Cloud ready)
```

---

## Walk-Forward Viva Benchmark Table (4 Expanding Folds, 26-Week Windows, 2-Week Embargo)

| Model | PR-AUC | AUROC | Precision@15 | Brier Score |
| :--- | :---: | :---: | :---: | :---: |
| **52-Wk Hist Mean** | 0.3577 | 0.9166 | 0.1391 | 0.0044 |
| **XGBoost (Temporal + Spatial)** | 0.3388 | 0.9602 | 0.1372 | 0.0513 |
| **Hurdle XGBoost (Isotonic Calibrated)** | **0.3357** | **0.9393** | **0.1359** | **0.0044** |
| **Logistic Regression** | 0.3315 | 0.9579 | 0.1385 | 0.0042 |
| **XGBoost (Temporal Only)** | 0.3124 | 0.9480 | 0.1378 | 0.0579 |
| **Persistence Baseline** | 0.2232 | 0.6199 | 0.0545 | 0.0049 |

- **Spatial Autocorrelation (Moran's I)**: `I = 0.3893` (`p = 0.0010`, `z = 18.08`), confirming statistically significant spatial clustering across districts.
- **Paired Bootstrap Significance vs Persistence (1,000 week-clustered resamples)**:
  - **PR-AUC**: `p = 0.001` (`+0.0995` mean gain)
  - **Precision@15**: `p < 0.001` (`+8.18%` mean gain)
- **Isotonic Calibration Impact**: Reduces Walk-Forward Brier score from `0.0513` (raw class-weighted XGBoost) to `0.0044` (~11.6x reduction).
- **Risk Tier Thresholds**: `Low (< 0.15)` | `Moderate (0.15–0.34)` | `Elevated (0.35–0.59)` | `High (>= 0.60)`.

---

## Local Setup & Execution

### 1. Create Environment & Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Rebuild Artifacts from Scratch (Optional — precomputed `./artifacts/` included)
```bash
python -m src.pipeline
```

### 3. Run Integrity & Leakage Test Suite
```bash
pytest -v tests/test_pipeline_integrity.py
```

### 4. Launch Streamlit Command Center
```bash
streamlit run dashboard/app.py --server.port 8501 --server.headless true
```

### 5. Launch FastAPI Server
```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```
Endpoints:
- `GET /health`
- `GET /api/risk-map?week=2025-12-22`
- `GET /api/district/imphal%20east/explain`
- `POST /api/simulate`

### 6. Docker Deployment
```bash
docker build -t sip-early-warning .
docker run -p 8501:8501 sip-early-warning
```
