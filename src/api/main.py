"""FastAPI backend exposing risk map, local SHAP/counterfactual explainability, and What-If simulation."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src.config import ARTIFACT_PATHS, FEATURES_ALL, categorize_risk
from src.ingestion.fetch_data import fetch_gdelt_headlines
from src.models.explainability import compute_counterfactual_threshold, explain_single_row

app = FastAPI(
    title="India Spatiotemporal Threat Early-Warning API",
    version="1.0.0",
    description="Calibrated conflict occurrence, severity, conformal uncertainty, and SHAP explainability API.",
)


class SimulationRequest(BaseModel):
    """Input payload for What-If Spatiotemporal Stress-Test Simulation."""

    district_id: str = Field(..., description="Normalized lowercase district identifier")
    week: Optional[str] = Field(None, description="ISO week YYYY-MM-DD (defaults to latest)")
    spatial_lag_events_t1: Optional[float] = Field(None, ge=0.0, le=50.0)
    event_lag_1: Optional[float] = Field(None, ge=0.0, le=100.0)
    centrality_multiplier: float = Field(1.0, ge=0.1, le=10.0)
    roll_events_52w: Optional[float] = Field(None, ge=0.0, le=500.0)


@lru_cache(maxsize=1)
def _load_bundle() -> Dict[str, Any]:
    """Load precomputed panel, models, and benchmark metrics once into memory."""
    required = [
        "panel_latest",
        "forecast_2026",
        "xgb_model",
        "calibrated_model",
        "severity_model",
        "metrics_summary",
    ]
    missing = [str(ARTIFACT_PATHS[k]) for k in required if not ARTIFACT_PATHS[k].exists()]
    if missing:
        raise FileNotFoundError(f"Missing required artifacts: {missing}")

    panel = pd.read_parquet(ARTIFACT_PATHS["panel_latest"])
    panel["week_str"] = pd.to_datetime(panel["week"]).dt.strftime("%Y-%m-%d")

    forecast_2026 = pd.read_parquet(ARTIFACT_PATHS["forecast_2026"])
    forecast_2026["week_str"] = pd.to_datetime(forecast_2026["week"]).dt.strftime("%Y-%m-%d")

    raw_xgb = joblib.load(ARTIFACT_PATHS["xgb_model"])
    calibrated_clf = joblib.load(ARTIFACT_PATHS["calibrated_model"])
    severity_reg = joblib.load(ARTIFACT_PATHS["severity_model"])
    with open(ARTIFACT_PATHS["metrics_summary"], "r", encoding="utf-8") as fh:
        metrics = json.load(fh)

    return {
        "panel": panel,
        "forecast_2026": forecast_2026,
        "raw_xgb": raw_xgb,
        "calibrated_clf": calibrated_clf,
        "severity_reg": severity_reg,
        "metrics": metrics,
    }


def _get_bundle_or_503() -> Dict[str, Any]:
    try:
        return _load_bundle()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _resolve_week(panel: pd.DataFrame, week: Optional[str]) -> str:
    available = sorted(panel["week_str"].unique())
    if not available:
        raise HTTPException(status_code=404, detail="No monitoring weeks present in panel.")
    if week is None:
        return available[-1]
    if week not in available:
        raise HTTPException(
            status_code=404,
            detail=f"Week '{week}' not found. Latest available week: {available[-1]}",
        )
    return week


@app.get("/health")
def health_check() -> Dict[str, Any]:
    """Operational readiness probe."""
    try:
        bundle = _load_bundle()
        panel = bundle["panel"]
        weeks = sorted(panel["week_str"].unique())
        return {
            "status": "ok",
            "artifacts_loaded": True,
            "districts_monitored": int(panel["district_id"].nunique()),
            "weeks_stored": len(weeks),
            "latest_week": weeks[-1] if weeks else None,
            "psi_health": bundle["metrics"].get("psi_drift", {}).get("health_label", "Unknown"),
        }
    except FileNotFoundError as exc:
        return {"status": "degraded", "artifacts_loaded": False, "detail": str(exc)}


@app.get("/api/risk-map")
def get_risk_map(week: Optional[str] = Query(None, description="ISO week YYYY-MM-DD")) -> Dict[str, Any]:
    """Return district-level risk scores, tiers, uncertainty flags, and weekly KPIs."""
    bundle = _get_bundle_or_503()
    panel = bundle["panel"]
    target_week = _resolve_week(panel, week)
    slice_df = panel[panel["week_str"] == target_week].copy()

    cols = [
        "district_id",
        "state_id",
        "week_str",
        "calibrated_prob",
        "prob_ci_low",
        "prob_ci_high",
        "expected_severity",
        "expected_risk_impact",
        "risk_tier",
        "uncertainty_flag",
        "centrality_rank",
        "top_3_shap_drivers",
    ]
    records = slice_df[[c for c in cols if c in slice_df.columns]].to_dict(orient="records")
    tier_counts = slice_df["risk_tier"].value_counts().to_dict()

    return {
        "week": target_week,
        "districts_count": len(records),
        "tier_counts": {
            "High": int(tier_counts.get("High", 0)),
            "Elevated": int(tier_counts.get("Elevated", 0)),
            "Moderate": int(tier_counts.get("Moderate", 0)),
            "Low": int(tier_counts.get("Low", 0)),
        },
        "districts": records,
    }


@app.get("/api/district/{district_id}/explain")
def explain_district(
    district_id: str,
    week: Optional[str] = Query(None),
    include_gdelt: bool = Query(False),
) -> Dict[str, Any]:
    """Return full diagnostic drill-down, TreeSHAP drivers, counterfactual threshold, and 12w trend."""
    bundle = _get_bundle_or_503()
    panel = bundle["panel"]
    norm_dist = district_id.strip().lower()
    dist_df = panel[panel["district_id"] == norm_dist].sort_values("week")
    if dist_df.empty:
        raise HTTPException(status_code=404, detail=f"District '{district_id}' not found.")

    target_week = _resolve_week(panel, week)
    row_match = dist_df[dist_df["week_str"] == target_week]
    row = row_match.iloc[0] if not row_match.empty else dist_df.iloc[-1]

    drivers = explain_single_row(bundle["raw_xgb"], row[FEATURES_ALL], FEATURES_ALL)
    counterfactual = compute_counterfactual_threshold(
        row[FEATURES_ALL],
        bundle["calibrated_clf"],
        float(row["calibrated_prob"]),
        FEATURES_ALL,
    )

    trend_12w = (
        dist_df[dist_df["week_str"] <= target_week]
        .tail(12)[
            ["week_str", "calibrated_prob", "expected_risk_impact", "weekly_events", "risk_tier"]
        ]
        .rename(columns={"week_str": "week"})
        .to_dict(orient="records")
    )

    response: Dict[str, Any] = {
        "district_id": norm_dist,
        "state_id": str(row.get("state_id", "unknown")),
        "week": str(row["week_str"]),
        "calibrated_prob": float(row["calibrated_prob"]),
        "prob_ci_low": float(row["prob_ci_low"]),
        "prob_ci_high": float(row["prob_ci_high"]),
        "expected_severity": float(row["expected_severity"]),
        "expected_risk_impact": float(row["expected_risk_impact"]),
        "risk_tier": str(row["risk_tier"]),
        "uncertainty_flag": str(row["uncertainty_flag"]),
        "centrality_rank": int(row.get("centrality_rank", 0)),
        "shap_drivers": drivers,
        "counterfactual": counterfactual,
        "trend_12w": trend_12w,
    }
    if include_gdelt:
        response["gdelt_headlines"] = fetch_gdelt_headlines(norm_dist, max_records=5)
    return response


@app.get("/api/forecast-2026")
def get_forecast_2026(
    week: Optional[str] = Query(None, description="2026 ISO Monday week YYYY-MM-DD"),
    top_k: int = Query(15, ge=1, le=100),
) -> Dict[str, Any]:
    """Return 2026 autoregressive forward risk forecast and top-K priority watchlist."""
    bundle = _get_bundle_or_503()
    f_df = bundle["forecast_2026"]
    target_week = _resolve_week(f_df, week)
    slice_df = f_df[f_df["week_str"] == target_week].sort_values(
        ["calibrated_prob", "expected_risk_impact"], ascending=False
    )
    cols = [
        "district_id",
        "state_id",
        "week_str",
        "forecast_horizon_weeks",
        "calibrated_prob",
        "prob_ci_low",
        "prob_ci_high",
        "expected_severity",
        "expected_risk_impact",
        "risk_tier",
        "centrality_rank",
        "top_3_shap_drivers",
    ]
    watchlist = slice_df.head(top_k)[[c for c in cols if c in slice_df.columns]].to_dict(orient="records")
    tier_counts = slice_df["risk_tier"].value_counts().to_dict()
    return {
        "week": target_week,
        "districts_count": int(len(slice_df)),
        "tier_counts": {
            "High": int(tier_counts.get("High", 0)),
            "Elevated": int(tier_counts.get("Elevated", 0)),
            "Moderate": int(tier_counts.get("Moderate", 0)),
            "Low": int(tier_counts.get("Low", 0)),
        },
        "top_k_watchlist": watchlist,
        "available_weeks": sorted(f_df["week_str"].unique()),
    }


@app.post("/api/simulate")
def simulate_scenario(payload: SimulationRequest) -> Dict[str, Any]:
    """Run live What-If scenario perturbation for neighbor spillover, local events, and centrality."""
    bundle = _get_bundle_or_503()
    panel = bundle["panel"]
    norm_dist = payload.district_id.strip().lower()
    dist_df = panel[panel["district_id"] == norm_dist].sort_values("week")
    if dist_df.empty:
        raise HTTPException(status_code=404, detail=f"District '{payload.district_id}' not found.")

    target_week = _resolve_week(panel, payload.week)
    row = dist_df[dist_df["week_str"] == target_week].iloc[0]

    baseline_prob = float(row["calibrated_prob"])
    baseline_impact = float(row["expected_risk_impact"])
    baseline_sev = float(row["expected_severity"])

    sim_vec = row[FEATURES_ALL].copy().astype(float)
    if payload.spatial_lag_events_t1 is not None:
        sim_vec["spatial_lag_events_t1"] = float(payload.spatial_lag_events_t1)
    if payload.event_lag_1 is not None:
        sim_vec["event_lag_1"] = float(payload.event_lag_1)
    if payload.roll_events_52w is not None:
        sim_vec["roll_events_52w"] = float(payload.roll_events_52w)
    sim_vec["betweenness_centrality"] *= float(payload.centrality_multiplier)
    sim_vec["pagerank_centrality"] *= float(payload.centrality_multiplier)

    sim_df = pd.DataFrame([sim_vec])[FEATURES_ALL]
    sim_prob = float(np.clip(bundle["calibrated_clf"].predict_proba(sim_df)[0, 1], 0.0, 1.0))
    sim_sev = float(max(0.0, np.expm1(bundle["severity_reg"].predict(sim_df)[0])))
    sim_impact = sim_prob * sim_sev
    sim_tier = categorize_risk(sim_prob)

    return {
        "district_id": norm_dist,
        "week": target_week,
        "baseline": {
            "calibrated_prob": baseline_prob,
            "expected_severity": baseline_sev,
            "expected_risk_impact": baseline_impact,
            "risk_tier": str(row["risk_tier"]),
        },
        "simulated": {
            "calibrated_prob": sim_prob,
            "expected_severity": sim_sev,
            "expected_risk_impact": sim_impact,
            "risk_tier": sim_tier,
        },
        "deltas": {
            "prob_delta": sim_prob - baseline_prob,
            "impact_delta": sim_impact - baseline_impact,
            "severity_delta": sim_sev - baseline_sev,
        },
        "shap_drivers": explain_single_row(bundle["raw_xgb"], sim_vec, FEATURES_ALL)[:6],
    }
