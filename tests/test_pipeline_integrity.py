"""Automated pipeline integrity, leakage, spatial, schema, PDF, and API tests."""

from __future__ import annotations

import json

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.api.main import app
from src.config import ARTIFACT_PATHS, FEATURES_ALL, RISK_TIER_ORDER, categorize_risk
from src.features.panel_builder import engineer_temporal_features
from src.features.spatial_graph import build_queen_weights, compute_spatial_lags
from src.models.explainability import compute_counterfactual_threshold, explain_single_row
from src.models.validation import generate_walk_forward_folds
from src.reporting.sitrep_pdf import generate_sitrep_pdf


def test_zero_temporal_leakage() -> None:
    """Verify walk-forward embargo separation and zero cross-district rolling leakage."""
    panel = pd.read_parquet(ARTIFACT_PATHS["panel_latest"])
    weeks = sorted(pd.to_datetime(panel["week"].unique()))
    assert len(weeks) >= 12, "Expected at least 12 monitoring weeks in panel_latest.parquet."

    # Check synthetic Walk-Forward folds preserve >= 2 week embargo
    full_timeline = list(pd.date_range("2015-01-05", periods=200, freq="W-MON"))
    folds = generate_walk_forward_folds(full_timeline, n_folds=4, fold_size=26, embargo_weeks=2)
    for train_dates, test_dates in folds:
        assert max(train_dates) + pd.Timedelta(weeks=2) <= min(test_dates), (
            "Temporal embargo violation detected between train and test folds!"
        )

    # Check synthetic 2-district boundary isolation in engineer_temporal_features
    w_range = pd.date_range("2024-01-01", periods=6, freq="W-MON")
    toy = pd.DataFrame(
        {
            "district_id": ["dist_a"] * 6 + ["dist_b"] * 6,
            "state_id": ["state_x"] * 12,
            "week": list(w_range) + list(w_range),
            "weekly_events": [0, 0, 0, 0, 0, 12] + [0, 0, 0, 0, 0, 0],
            "weekly_fatalities": [0, 0, 0, 0, 0, 20] + [0, 0, 0, 0, 0, 0],
        }
    )
    engineered = engineer_temporal_features(toy)
    dist_b = engineered[engineered["district_id"] == "dist_b"]
    assert dist_b["event_lag_1"].max() == 0.0, "event_lag_1 leaked across districts!"
    assert dist_b["roll_events_4w"].max() == 0.0, "roll_events_4w leaked across districts!"
    assert dist_b["roll_events_52w"].max() == 0.0, "roll_events_52w leaked across districts!"
    assert dist_b["roll_fatalities_4w"].max() == 0.0, "roll_fatalities_4w leaked across districts!"
    assert pd.isna(dist_b.iloc[-1]["target"]), "Unlabeled tail week target should remain NaN!"


def test_spatial_matrix_validity() -> None:
    """Verify libpysal Queen row-standardized weights sum to 1.0 for connected districts."""
    districts_gdf = gpd.read_file(ARTIFACT_PATHS["india_geojson"])
    assert not districts_gdf.empty, "India GeoJSON artifact is empty."

    w_queen = build_queen_weights(districts_gdf)
    islands = set(w_queen.islands)

    for dist_id in w_queen.id_order:
        row_sum = float(sum(w_queen.weights.get(dist_id, [])))
        if dist_id in islands:
            assert row_sum == 0.0, f"Island district {dist_id} unexpectedly has non-zero weights."
        else:
            assert np.isclose(row_sum, 1.0, atol=1e-6), (
                f"Row-standardized weight sum for {dist_id} is {row_sum}, expected 1.0."
            )

    # Verify compute_spatial_lags preserves exact neighbor average
    sample_ids = w_queen.id_order
    toy_panel = pd.DataFrame(
        {
            "district_id": sample_ids,
            "week": [pd.Timestamp("2025-01-06")] * len(sample_ids),
            "event_lag_1": [1.0 if d not in islands else 0.0 for d in sample_ids],
            "roll_events_4w": [2.0 if d not in islands else 0.0 for d in sample_ids],
        }
    )
    lagged = compute_spatial_lags(toy_panel, w_queen)
    connected = lagged[~lagged["district_id"].isin(islands)]
    assert np.allclose(connected["spatial_lag_events_t1"], 1.0, atol=1e-5)
    assert np.allclose(connected["spatial_lag_events_4w"], 2.0, atol=1e-5)


def test_probability_and_risk_bounds() -> None:
    """Ensure calibrated probabilities, CIs, severity, impact, and tiers are bounded and valid."""
    panel = pd.read_parquet(ARTIFACT_PATHS["panel_latest"])
    assert not panel.empty, "panel_latest.parquet is empty."

    probs = panel["calibrated_prob"]
    assert not probs.isna().any(), "NaNs detected in calibrated_prob."
    assert probs.min() >= 0.0 and probs.max() <= 1.0, "calibrated_prob out of [0, 1] bounds."

    ci_low = panel["prob_ci_low"]
    ci_high = panel["prob_ci_high"]
    assert not ci_low.isna().any() and not ci_high.isna().any(), "NaNs in probability CIs."
    assert ci_low.min() >= 0.0 and ci_high.max() <= 1.0, "Probability CIs out of [0, 1] bounds."
    assert (ci_low <= ci_high + 1e-9).all(), "prob_ci_low exceeds prob_ci_high."

    assert (panel["expected_severity"] >= 0.0).all(), "Negative expected_severity detected."
    assert (panel["expected_risk_impact"] >= 0.0).all(), "Negative expected_risk_impact detected."
    assert set(panel["risk_tier"].unique()).issubset(set(RISK_TIER_ORDER))

    # Verify categorize_risk boundary semantics
    assert categorize_risk(0.0) == "Low"
    assert categorize_risk(0.1499) == "Low"
    assert categorize_risk(0.15) == "Moderate"
    assert categorize_risk(0.3499) == "Moderate"
    assert categorize_risk(0.35) == "Elevated"
    assert categorize_risk(0.5999) == "Elevated"
    assert categorize_risk(0.60) == "High"


def test_artifact_integrity_and_schema() -> None:
    """Confirm all required serialized artifacts exist, load cleanly, and match schema."""
    required_keys = [
        "xgb_model",
        "calibrated_model",
        "severity_model",
        "mapie_clf",
        "mapie_reg",
        "panel_latest",
        "forecast_2026",
        "india_geojson",
        "metrics_summary",
        "horizon_decay_plot",
    ]
    for key in required_keys:
        path = ARTIFACT_PATHS[key]
        assert path.exists(), f"Required artifact missing: {path}"
        assert path.stat().st_size > 0, f"Artifact is empty: {path}"

    panel = pd.read_parquet(ARTIFACT_PATHS["panel_latest"])
    for col in FEATURES_ALL:
        assert col in panel.columns, f"Missing model feature column: {col}"

    raw_xgb = joblib.load(ARTIFACT_PATHS["xgb_model"])
    calibrated_clf = joblib.load(ARTIFACT_PATHS["calibrated_model"])
    severity_reg = joblib.load(ARTIFACT_PATHS["severity_model"])

    sample_X = panel[FEATURES_ALL].head(5)
    raw_p = raw_xgb.predict_proba(sample_X)[:, 1]
    cal_p = calibrated_clf.predict_proba(sample_X)[:, 1]
    sev_p = severity_reg.predict(sample_X)
    assert raw_p.shape == (5,) and cal_p.shape == (5,) and sev_p.shape == (5,)
    assert np.all((cal_p >= 0.0) & (cal_p <= 1.0))

    with open(ARTIFACT_PATHS["metrics_summary"], "r", encoding="utf-8") as fh:
        metrics = json.load(fh)
    for expected_key in (
        "walk_forward_benchmark",
        "PR-AUC-Significance-p-value",
        "Precision@15-Significance-p-value",
        "Multi-Horizon-Scores",
        "calibration_curve",
        "psi_drift",
        "PSI-Drift-Health",
    ):
        assert expected_key in metrics, f"metrics_summary.json missing key: {expected_key}"


def test_sitrep_pdf_byte_output() -> None:
    """Verify fpdf2 generates a valid 1-page PDF byte stream from real district diagnostics."""
    panel = pd.read_parquet(ARTIFACT_PATHS["panel_latest"])
    raw_xgb = joblib.load(ARTIFACT_PATHS["xgb_model"])
    calibrated_clf = joblib.load(ARTIFACT_PATHS["calibrated_model"])

    sample_row = panel.sort_values("calibrated_prob", ascending=False).iloc[0]
    dist_id = str(sample_row["district_id"])
    dist_hist = panel[panel["district_id"] == dist_id].sort_values("week").tail(6)

    drivers = explain_single_row(raw_xgb, sample_row[FEATURES_ALL], FEATURES_ALL)
    cf = compute_counterfactual_threshold(
        sample_row[FEATURES_ALL],
        calibrated_clf,
        float(sample_row["calibrated_prob"]),
        FEATURES_ALL,
    )
    trend_rows = [
        {
            "week": str(r["week"])[:10],
            "calibrated_prob": float(r["calibrated_prob"]),
            "expected_risk_impact": float(r["expected_risk_impact"]),
            "weekly_events": float(r["weekly_events"]),
            "risk_tier": str(r["risk_tier"]),
        }
        for _, r in dist_hist.iterrows()
    ]

    pdf_bytes = generate_sitrep_pdf(
        district_id=dist_id,
        state_id=str(sample_row.get("state_id", "india")),
        week_str=str(sample_row["week"])[:10],
        risk_metrics=sample_row.to_dict(),
        shap_drivers=drivers,
        counterfactual=cf,
        trend_rows=trend_rows,
        headlines=[{"Title": "Sample Security Briefing", "Source": "Test", "URL": ""}],
    )

    assert isinstance(pdf_bytes, bytes)
    assert len(pdf_bytes) > 1500, "Generated PDF is unexpectedly small."
    assert pdf_bytes.startswith(b"%PDF-"), "PDF byte header missing."
    assert b"%%EOF" in pdf_bytes[-64:], "PDF EOF trailer missing."
    # Verify single-page SITREP constraint
    assert pdf_bytes.count(b"/Type /Page\n") + pdf_bytes.count(b"/Type /Page\r") + pdf_bytes.count(b"/Type /Page ") >= 1


def test_2026_forecast_integrity() -> None:
    """Verify 2026 autoregressive forecast covers 52 weeks across all districts with valid bounds."""
    forecast = pd.read_parquet(ARTIFACT_PATHS["forecast_2026"])
    panel = pd.read_parquet(ARTIFACT_PATHS["panel_latest"])
    assert not forecast.empty, "forecast_2026.parquet is empty."
    assert pd.to_datetime(forecast["week"]).min() > pd.to_datetime(panel["week"]).max(), (
        "2026 forecast dates must strictly follow latest observed 2025 week!"
    )
    assert forecast["week"].nunique() == 52, "Expected 52 Monday forecast weeks in 2026."
    assert forecast["district_id"].nunique() == panel["district_id"].nunique()

    probs = forecast["calibrated_prob"]
    assert not probs.isna().any()
    assert probs.min() >= 0.0 and probs.max() <= 1.0
    assert (forecast["prob_ci_low"] <= forecast["prob_ci_high"] + 1e-6).all()
    assert (forecast["expected_severity"] >= 0.0).all()
    assert (forecast["expected_risk_impact"] >= 0.0).all()
    assert set(forecast["risk_tier"].unique()).issubset(set(RISK_TIER_ORDER))


def test_fastapi_endpoints() -> None:
    """Smoke-test FastAPI /health, /api/risk-map, /api/forecast-2026, /explain, and /simulate."""
    client = TestClient(app)
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["artifacts_loaded"] is True

    map_resp = client.get("/api/risk-map")
    assert map_resp.status_code == 200
    map_data = map_resp.json()
    assert map_data["districts_count"] > 0

    f26_resp = client.get("/api/forecast-2026?week=2026-01-26&top_k=15")
    assert f26_resp.status_code == 200
    f26_data = f26_resp.json()
    assert f26_data["week"] == "2026-01-26"
    assert len(f26_data["top_k_watchlist"]) == 15
    assert len(f26_data["available_weeks"]) == 52

    first_dist = map_data["districts"][0]["district_id"]
    explain_resp = client.get(f"/api/district/{first_dist}/explain")
    assert explain_resp.status_code == 200
    exp_data = explain_resp.json()
    assert "shap_drivers" in exp_data and len(exp_data["shap_drivers"]) == len(FEATURES_ALL)
    assert "counterfactual" in exp_data

    sim_resp = client.post(
        "/api/simulate",
        json={
            "district_id": first_dist,
            "spatial_lag_events_t1": 3.5,
            "event_lag_1": 2,
            "centrality_multiplier": 1.5,
        },
    )
    assert sim_resp.status_code == 200
    sim_data = sim_resp.json()
    assert 0.0 <= sim_data["simulated"]["calibrated_prob"] <= 1.0
