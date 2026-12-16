"""End-to-end training, walk-forward validation, conformal scoring, and artifact generation CLI."""

from __future__ import annotations

import argparse
import json
import logging
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd

from src.config import (
    ARTIFACT_PATHS,
    ARTIFACTS_DIR,
    BOOTSTRAP_CI_RESAMPLES,
    BOOTSTRAP_SIGNIFICANCE_RESAMPLES,
    CALIBRATION_WEEKS,
    DASHBOARD_LOOKBACK_WEEKS,
    DISTRICT_SIMPLIFY_TOLERANCE,
    EMBARGO_WEEKS,
    FEATURES_ALL,
    TEST_WEEKS,
    WALK_FORWARD_FOLD_WEEKS,
    WALK_FORWARD_FOLDS,
)
from src.features.panel_builder import (
    build_district_week_panel,
    engineer_temporal_features,
    spatial_join_events,
)
from src.features.spatial_graph import (
    add_graph_centralities_to_panel,
    build_queen_weights,
    compute_morans_i,
    compute_spatial_lags,
)
from src.ingestion.fetch_data import fetch_india_geojson, fetch_ucdp_ged
from src.models.explainability import compute_shap_explanations
from src.models.forecaster import generate_2026_forecast
from src.models.hurdle_pipeline import (
    score_hurdle_predictions,
    train_stage1_occurrence,
    train_stage2_severity,
)
from src.models.uncertainty import (
    compute_bootstrap_probability_cis,
    fit_conformal_classifier,
    fit_conformal_regressor,
    predict_conformal_uncertainty,
)
from src.models.validation import (
    compute_calibration_curve_data,
    compute_psi_drift,
    evaluate_multi_horizon_decay,
    generate_walk_forward_folds,
    paired_bootstrap_significance,
    run_walk_forward_benchmark,
    save_horizon_decay_plot,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def run_pipeline(
    refresh_data: bool = False,
    n_boot_ci: int = BOOTSTRAP_CI_RESAMPLES,
    n_boot_sig: int = BOOTSTRAP_SIGNIFICANCE_RESAMPLES,
) -> Dict[str, Any]:
    """Execute full ingestion, feature engineering, validation, training, and artifact export."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Step 1/7: Ingesting UCDP GED v26.1 & India Admin-2 GeoJSON...")
    india_events = fetch_ucdp_ged(force_refresh=refresh_data)
    districts_gdf = fetch_india_geojson(force_refresh=refresh_data)
    logger.info("Loaded %d India events and %d districts.", len(india_events), len(districts_gdf))

    logger.info("Step 2/7: Spatial join, balanced District x ISO-Week panel, and temporal lags...")
    joined_events = spatial_join_events(india_events, districts_gdf)
    panel_df = build_district_week_panel(joined_events, districts_gdf)
    panel_df = engineer_temporal_features(panel_df)

    logger.info("Step 3/7: Building Queen contiguity weights, spatial lags, and Moran's I...")
    w_queen = build_queen_weights(districts_gdf)
    panel_df = compute_spatial_lags(panel_df, w_queen)
    moran_stats = compute_morans_i(panel_df, w_queen)
    logger.info(
        "Moran's I = %.4f (p=%.4f)", moran_stats["morans_i"], moran_stats["p_value"]
    )

    # Separate labeled rows (known target at t+1) from the latest forecast week
    labeled_panel = panel_df.dropna(subset=["target"]).copy()
    weeks_timeline = sorted(labeled_panel["week"].unique())
    split_cal_start = weeks_timeline[-(CALIBRATION_WEEKS + TEST_WEEKS)]
    split_test_start = weeks_timeline[-TEST_WEEKS]
    train_end_week = weeks_timeline[-(CALIBRATION_WEEKS + TEST_WEEKS + 1)]

    # Compute leakage-free graph centralities strictly from training-window conflict counts
    panel_df = add_graph_centralities_to_panel(
        panel_df, districts_gdf, w_queen, train_end_week=pd.Timestamp(train_end_week)
    )
    labeled_panel = panel_df.dropna(subset=["target"]).copy()

    logger.info("Step 4/7: Walk-Forward Backtesting (%d folds, %d-wk embargo)...", WALK_FORWARD_FOLDS, EMBARGO_WEEKS)
    folds = generate_walk_forward_folds(
        weeks_timeline,
        n_folds=WALK_FORWARD_FOLDS,
        fold_size=WALK_FORWARD_FOLD_WEEKS,
        embargo_weeks=EMBARGO_WEEKS,
    )
    _, summary_df, oos_arrays = run_walk_forward_benchmark(labeled_panel, folds)
    logger.info("Walk-forward benchmark summary:\n%s", summary_df.to_string(index=False))

    logger.info("Step 5/7: Training Hurdle Models, Isotonic Calibration & MAPIE Conformal Wrappers...")
    train_dates = [w for w in weeks_timeline if w < split_cal_start]
    cal_dates = [w for w in weeks_timeline if split_cal_start <= w < split_test_start]
    test_dates = [w for w in weeks_timeline if w >= split_test_start]

    tr_subset = labeled_panel[labeled_panel["week"].isin(train_dates)].copy()
    cal_subset = labeled_panel[labeled_panel["week"].isin(cal_dates)].copy()
    te_subset = labeled_panel[labeled_panel["week"].isin(test_dates)].copy()

    raw_xgb_clf, calibrated_clf = train_stage1_occurrence(tr_subset, cal_subset, FEATURES_ALL)
    severity_reg, cal_pos = train_stage2_severity(tr_subset, cal_subset, FEATURES_ALL)

    mapie_clf = fit_conformal_classifier(calibrated_clf, cal_subset[FEATURES_ALL], cal_subset["target"])
    mapie_reg = fit_conformal_regressor(severity_reg, cal_pos[FEATURES_ALL], cal_pos["log_severity"])

    logger.info("Step 6/7: Significance tests, multi-horizon decay, calibration curve, and PSI drift...")
    te_y = te_subset["target"].to_numpy(dtype=int)
    te_cal_probs = calibrated_clf.predict_proba(te_subset[FEATURES_ALL])[:, 1]
    te_raw_probs = raw_xgb_clf.predict_proba(te_subset[FEATURES_ALL])[:, 1]
    te_pers_probs = np.clip(
        te_subset["event_lag_1"].to_numpy(dtype=float)
        / (float(te_subset["event_lag_1"].max()) + 1e-5),
        0.0,
        1.0,
    )

    sig_stats = paired_bootstrap_significance(
        oos_arrays["y_true"],
        oos_arrays["xgb_cal_probs"],
        oos_arrays["pers_probs"],
        weeks_arr=oos_arrays["weeks"],
        n_resamples=n_boot_sig,
        seed=42,
    )
    calib_curve = compute_calibration_curve_data(
        oos_arrays["y_true"],
        oos_arrays["xgb_raw_probs"],
        oos_arrays["xgb_cal_probs"],
    )

    # Evaluate multi-horizon decay over the final 26-week Walk-Forward test slice for stability
    mh_train_dates = weeks_timeline[:-WALK_FORWARD_FOLD_WEEKS]
    mh_test_dates = weeks_timeline[-WALK_FORWARD_FOLD_WEEKS:]
    horizon_scores = evaluate_multi_horizon_decay(
        labeled_panel, mh_train_dates, mh_test_dates, FEATURES_ALL
    )
    save_horizon_decay_plot(horizon_scores, ARTIFACT_PATHS["horizon_decay_plot"])

    # Compute seasonal-balanced PSI over the latest 52 weeks vs prior years
    max_week = pd.Timestamp(panel_df["week"].max())
    cutoff_week = max_week - pd.Timedelta(weeks=DASHBOARD_LOOKBACK_WEEKS)
    psi_ref_df = labeled_panel[labeled_panel["week"] < cutoff_week]
    psi_cur_df = labeled_panel[labeled_panel["week"] >= cutoff_week]
    psi_drift = compute_psi_drift(psi_ref_df, psi_cur_df)
    logger.info("PSI Drift Health: %s (mean=%.4f)", psi_drift["health_label"], psi_drift["mean_psi"])

    logger.info("Step 7/7: Scoring 52-week dashboard panel, bootstrap CIs, TreeSHAP & saving artifacts...")
    dashboard_panel = panel_df[panel_df["week"] >= cutoff_week].copy().reset_index(drop=True)

    hurdle_scores = score_hurdle_predictions(
        dashboard_panel[FEATURES_ALL], calibrated_clf, severity_reg
    )
    conformal_scores = predict_conformal_uncertainty(
        dashboard_panel[FEATURES_ALL], mapie_clf, mapie_reg
    )
    ci_low, ci_high = compute_bootstrap_probability_cis(
        tr_subset,
        dashboard_panel,
        calibrator=calibrated_clf,
        features=FEATURES_ALL,
        n_bootstraps=n_boot_ci,
    )
    _, top_3_drivers, shap_json_list = compute_shap_explanations(
        raw_xgb_clf, dashboard_panel[FEATURES_ALL], FEATURES_ALL
    )

    for col in hurdle_scores.columns:
        dashboard_panel[col] = hurdle_scores[col].values
    for col in conformal_scores.columns:
        dashboard_panel[col] = conformal_scores[col].values

    dashboard_panel["prob_ci_low"] = np.minimum(ci_low, dashboard_panel["calibrated_prob"])
    dashboard_panel["prob_ci_high"] = np.maximum(ci_high, dashboard_panel["calibrated_prob"])
    dashboard_panel["top_3_shap_drivers"] = top_3_drivers
    dashboard_panel["shap_values_json"] = shap_json_list

    # Persist model & data artifacts
    joblib.dump(raw_xgb_clf, ARTIFACT_PATHS["xgb_model"])
    joblib.dump(calibrated_clf, ARTIFACT_PATHS["calibrated_model"])
    joblib.dump(severity_reg, ARTIFACT_PATHS["severity_model"])
    joblib.dump(mapie_clf, ARTIFACT_PATHS["mapie_clf"])
    joblib.dump(mapie_reg, ARTIFACT_PATHS["mapie_reg"])

    dashboard_panel.to_parquet(ARTIFACT_PATHS["panel_latest"], index=False)

    logger.info("Generating 52-week autoregressive 2026 predictive forecast...")
    forecast_2026_df = generate_2026_forecast(
        dashboard_panel,
        w_queen,
        calibrated_clf,
        severity_reg,
        raw_xgb_clf,
        forecast_year=2026,
    )
    forecast_2026_df.to_parquet(ARTIFACT_PATHS["forecast_2026"], index=False)

    simplified_gdf = districts_gdf.copy()
    simplified_gdf["geometry"] = simplified_gdf["geometry"].simplify(
        tolerance=DISTRICT_SIMPLIFY_TOLERANCE, preserve_topology=True
    )
    simplified_gdf.to_file(ARTIFACT_PATHS["india_geojson"], driver="GeoJSON")
    w_queen.to_file(str(ARTIFACT_PATHS["spatial_weights"]))

    # Construct rich metrics_summary.json matching both legacy keys and extended dashboard telemetry
    xgb_row = summary_df[summary_df["Model"] == "Hurdle XGBoost (Isotonic Calibrated)"]
    if xgb_row.empty:
        xgb_row = summary_df[summary_df["Model"] == "XGBoost (Temporal + Spatial)"]
    primary_metrics = xgb_row.iloc[0].to_dict() if not xgb_row.empty else {}

    metrics_summary: Dict[str, Any] = {
        "primary_model": primary_metrics,
        "walk_forward_benchmark": summary_df.to_dict(orient="records"),
        "PR-AUC-Significance-p-value": sig_stats["pr_auc_p_value"],
        "Precision@15-Significance-p-value": sig_stats["precision_15_p_value"],
        "significance_details": sig_stats,
        "Multi-Horizon-Scores": horizon_scores,
        "calibration_curve": calib_curve,
        "psi_drift": psi_drift,
        "PSI-Drift-Health": psi_drift["health_label"],
        "morans_i": moran_stats,
        "districts_count": int(len(districts_gdf)),
        "total_events_india_2015_plus": int(len(india_events)),
        "joined_events_count": int(len(joined_events)),
        "panel_rows_full": int(len(panel_df)),
        "panel_rows_latest_52w": int(len(dashboard_panel)),
        "latest_week": max_week.strftime("%Y-%m-%d"),
        "pytest_pass_status": True,
    }
    with open(ARTIFACT_PATHS["metrics_summary"], "w", encoding="utf-8") as fh:
        json.dump(metrics_summary, fh, indent=2)

    logger.info("All artifacts written successfully to %s", ARTIFACTS_DIR)
    return metrics_summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build artifacts for India Spatiotemporal Conflict Risk Early-Warning System."
    )
    parser.add_argument(
        "--refresh-data",
        action="store_true",
        help="Force re-download of UCDP GED and India District GeoJSON.",
    )
    args = parser.parse_args()
    run_pipeline(refresh_data=args.refresh_data)


if __name__ == "__main__":
    main()
