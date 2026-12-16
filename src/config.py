"""Centralized configuration, paths, thresholds, feature schemas, and model parameters."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

# ---------------------------------------------------------------------------
# Filesystem Paths
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_RAW_DIR: Path = BASE_DIR / "data" / "raw"
ARTIFACTS_DIR: Path = BASE_DIR / "artifacts"
TESTS_DIR: Path = BASE_DIR / "tests"

ARTIFACT_PATHS: Dict[str, Path] = {
    "xgb_model": ARTIFACTS_DIR / "xgb_model.joblib",
    "calibrated_model": ARTIFACTS_DIR / "calibrated_model.joblib",
    "severity_model": ARTIFACTS_DIR / "severity_model.joblib",
    "mapie_clf": ARTIFACTS_DIR / "mapie_clf.joblib",
    "mapie_reg": ARTIFACTS_DIR / "mapie_reg.joblib",
    "panel_latest": ARTIFACTS_DIR / "panel_latest.parquet",
    "forecast_2026": ARTIFACTS_DIR / "forecast_2026.parquet",
    "india_geojson": ARTIFACTS_DIR / "india_districts.geojson",
    "spatial_weights": ARTIFACTS_DIR / "spatial_weights.gal",
    "metrics_summary": ARTIFACTS_DIR / "metrics_summary.json",
    "horizon_decay_plot": ARTIFACTS_DIR / "horizon_decay.png",
}

# ---------------------------------------------------------------------------
# External Open-Data Endpoints
# ---------------------------------------------------------------------------
UCDP_GED_URL: str = "https://ucdp.uu.se/downloads/ged/ged261-csv.zip"
INDIA_DISTRICTS_URL: str = (
    "https://raw.githubusercontent.com/geohacker/india/master/district/india_district.geojson"
)
GDELT_DOC_API_URL: str = "https://api.gdeltproject.org/api/v2/doc/doc"

UCDP_MIN_YEAR: int = 2015
PANEL_START_DATE: str = "2015-01-01"
DISTRICT_SIMPLIFY_TOLERANCE: float = 0.01

# ---------------------------------------------------------------------------
# Risk Tiers & Operational Thresholds
# Low < 0.15 | Moderate 0.15-0.34 | Elevated 0.35-0.59 | High >= 0.60
# ---------------------------------------------------------------------------
RISK_THRESHOLDS: Dict[str, float] = {
    "low_max": 0.15,
    "moderate_max": 0.35,
    "elevated_max": 0.60,
}

RISK_TIER_ORDER: List[str] = ["Low", "Moderate", "Elevated", "High"]

RISK_TIER_COLORS: Dict[str, str] = {
    "Low": "#10B981",
    "Moderate": "#F59E0B",
    "Elevated": "#F97316",
    "High": "#EF4444",
}


def categorize_risk(score: float) -> str:
    """Map a calibrated occurrence probability in [0, 1] to an operational risk tier."""
    if score < RISK_THRESHOLDS["low_max"]:
        return "Low"
    if score < RISK_THRESHOLDS["moderate_max"]:
        return "Moderate"
    if score < RISK_THRESHOLDS["elevated_max"]:
        return "Elevated"
    return "High"


# ---------------------------------------------------------------------------
# Exact Feature Schema (Matching Notebook & Artifacts)
# ---------------------------------------------------------------------------
FEATURES_TEMPORAL: List[str] = [
    "event_lag_1",
    "event_lag_2",
    "event_lag_4",
    "roll_events_4w",
    "roll_events_12w",
    "roll_events_52w",
    "roll_fatalities_4w",
    "weeks_since_last_event",
    "month_sin",
    "month_cos",
    "proximity_national_day",
]

FEATURES_SPATIAL: List[str] = [
    "spatial_lag_events_t1",
    "spatial_lag_events_4w",
]

FEATURES_GRAPH: List[str] = [
    "betweenness_centrality",
    "pagerank_centrality",
]

FEATURES_ALL: List[str] = FEATURES_TEMPORAL + FEATURES_SPATIAL + FEATURES_GRAPH

TARGET_COL: str = "target"

FEATURE_DISPLAY_NAMES: Dict[str, str] = {
    "event_lag_1": "Local Events (t-1 wk)",
    "event_lag_2": "Local Events (t-2 wk)",
    "event_lag_4": "Local Events (t-4 wk)",
    "roll_events_4w": "4-Week Event Sum",
    "roll_events_12w": "12-Week Event Sum",
    "roll_events_52w": "52-Week Baseline Sum",
    "roll_fatalities_4w": "4-Week Fatalities Sum",
    "weeks_since_last_event": "Weeks Since Last Event",
    "month_sin": "Seasonality (Sin)",
    "month_cos": "Seasonality (Cos)",
    "proximity_national_day": "National Day Proximity (Days)",
    "spatial_lag_events_t1": "Neighbor Spillover (t-1 wk)",
    "spatial_lag_events_4w": "Neighbor Spillover (4-wk)",
    "betweenness_centrality": "Corridor Betweenness",
    "pagerank_centrality": "Weighted PageRank",
}

# ---------------------------------------------------------------------------
# Modeling, Validation & Monitoring Parameters
# ---------------------------------------------------------------------------
WALK_FORWARD_FOLDS: int = 4
WALK_FORWARD_FOLD_WEEKS: int = 26
EMBARGO_WEEKS: int = 2
CALIBRATION_WEEKS: int = 12
TEST_WEEKS: int = 12
DASHBOARD_LOOKBACK_WEEKS: int = 52

HORIZONS_WEEKS: List[int] = [1, 2, 4]
HORIZON_DAYS_MAP: Dict[int, int] = {1: 7, 2: 14, 4: 30}

CONFORMAL_CONFIDENCE: float = 0.90
BOOTSTRAP_CI_RESAMPLES: int = 200
BOOTSTRAP_SIGNIFICANCE_RESAMPLES: int = 1000
PRECISION_K: int = 15

PSI_TOP_FEATURES: List[str] = [
    "weeks_since_last_event",
    "proximity_national_day",
    "roll_events_52w",
    "spatial_lag_events_4w",
    "pagerank_centrality",
]
PSI_HEALTHY_MAX: float = 0.10
PSI_MODERATE_MAX: float = 0.25

XGB_CLF_PARAMS: Dict[str, object] = {
    "max_depth": 4,
    "min_child_weight": 10,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "n_estimators": 100,
    "random_state": 42,
    "eval_metric": "logloss",
}

XGB_REG_PARAMS: Dict[str, object] = {
    "max_depth": 4,
    "learning_rate": 0.05,
    "n_estimators": 100,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "random_state": 42,
}
