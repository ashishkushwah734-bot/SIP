"""SHAP TreeExplainer local risk drivers and counterfactual threshold calculator."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from xgboost import XGBClassifier

from src.config import FEATURE_DISPLAY_NAMES, FEATURES_ALL, RISK_THRESHOLDS, categorize_risk
from src.models.hurdle_pipeline import IsotonicCalibratedClassifier


def _extract_positive_shap_matrix(raw_values: Any) -> np.ndarray:
    """Normalize SHAP values across SHAP versions to a 2D (n_samples, n_features) array."""
    if isinstance(raw_values, list):
        arr = np.asarray(raw_values[-1], dtype=float)
    else:
        arr = np.asarray(raw_values, dtype=float)
    if arr.ndim == 3:
        arr = arr[:, :, -1]
    return arr


def _compute_xgb_treeshap(raw_xgb_clf: XGBClassifier, X_df: pd.DataFrame) -> np.ndarray:
    """Compute exact TreeSHAP contributions via XGBoost's native C++ engine (no LLVM/numba overhead)."""
    if hasattr(raw_xgb_clf, "get_booster"):
        dmat = xgb.DMatrix(X_df)
        contribs = np.asarray(raw_xgb_clf.get_booster().predict(dmat, pred_contribs=True), dtype=float)
        return contribs[:, :-1]
    import shap

    explainer = shap.TreeExplainer(raw_xgb_clf)
    return _extract_positive_shap_matrix(explainer.shap_values(X_df))


def compute_shap_explanations(
    raw_xgb_clf: XGBClassifier,
    X_df: pd.DataFrame,
    feature_names: List[str] = FEATURES_ALL,
    batch_size: int = 10000,
) -> Tuple[np.ndarray, List[str], List[str]]:
    """Compute per-row TreeSHAP values, top-3 driver strings, and serialized JSON vectors."""
    n_rows = len(X_df)
    shap_chunks: List[np.ndarray] = []
    for start in range(0, n_rows, batch_size):
        chunk_X = X_df.iloc[start : start + batch_size][feature_names]
        shap_chunks.append(_compute_xgb_treeshap(raw_xgb_clf, chunk_X))

    shap_matrix = np.vstack(shap_chunks) if shap_chunks else np.empty((0, len(feature_names)))

    top_3_list: List[str] = []
    shap_json_list: List[str] = []
    for row_shap in shap_matrix:
        top_idx = np.argsort(np.abs(row_shap))[-3:][::-1]
        top_3_list.append(", ".join(feature_names[idx] for idx in top_idx))
        shap_dict = {feature_names[idx]: round(float(row_shap[idx]), 5) for idx in range(len(feature_names))}
        shap_json_list.append(json.dumps(shap_dict))

    return shap_matrix, top_3_list, shap_json_list


def explain_single_row(
    raw_xgb_clf: XGBClassifier,
    row_features: pd.Series | Dict[str, float],
    feature_names: List[str] = FEATURES_ALL,
) -> List[Dict[str, Any]]:
    """Compute detailed per-feature SHAP contributions for a single district-week vector."""
    row_df = pd.DataFrame([{f: float(row_features[f]) for f in feature_names}])
    shap_vec = _compute_xgb_treeshap(raw_xgb_clf, row_df)[0]

    drivers = []
    for idx, feat in enumerate(feature_names):
        drivers.append(
            {
                "feature": feat,
                "display_name": FEATURE_DISPLAY_NAMES.get(feat, feat),
                "feature_value": float(row_df.iloc[0][feat]),
                "shap_value": float(shap_vec[idx]),
                "abs_shap": float(abs(shap_vec[idx])),
            }
        )
    drivers.sort(key=lambda item: item["abs_shap"], reverse=True)
    return drivers


def compute_counterfactual_threshold(
    row_features: pd.Series | Dict[str, float],
    calibrated_clf: IsotonicCalibratedClassifier,
    current_prob: float,
    feature_names: List[str] = FEATURES_ALL,
) -> Dict[str, Any]:
    """Find minimal feature shift on neighbor spillover or local events to cross an alert boundary."""
    base_vec = {f: float(row_features[f]) for f in feature_names}
    current_tier = categorize_risk(current_prob)

    if current_prob < RISK_THRESHOLDS["moderate_max"]:
        direction = "escalate"
        target_threshold = RISK_THRESHOLDS["moderate_max"]
        target_tier = "Elevated"
        neighbor_grid = np.linspace(base_vec["spatial_lag_events_t1"], 12.0, 49)
        local_grid = np.arange(int(base_vec["event_lag_1"]), 21, 1)
    elif current_prob < RISK_THRESHOLDS["elevated_max"]:
        direction = "escalate"
        target_threshold = RISK_THRESHOLDS["elevated_max"]
        target_tier = "High"
        neighbor_grid = np.linspace(base_vec["spatial_lag_events_t1"], 15.0, 61)
        local_grid = np.arange(int(base_vec["event_lag_1"]), 26, 1)
    else:
        direction = "deescalate"
        target_threshold = RISK_THRESHOLDS["elevated_max"]
        target_tier = "Elevated"
        neighbor_grid = np.linspace(base_vec["spatial_lag_events_t1"], 0.0, 41)
        local_grid = np.arange(int(base_vec["event_lag_1"]), -1, -1)

    def _eval_candidates(col: str, values: np.ndarray | list) -> float | None:
        candidates = []
        for val in values:
            vec = base_vec.copy()
            vec[col] = float(val)
            candidates.append(vec)
        cand_df = pd.DataFrame(candidates)[feature_names]
        probs = calibrated_clf.predict_proba(cand_df)[:, 1]
        for val, p in zip(values, probs):
            if direction == "escalate" and p >= target_threshold:
                return float(val)
            if direction == "deescalate" and p < target_threshold:
                return float(val)
        return None

    cf_neighbor = _eval_candidates("spatial_lag_events_t1", neighbor_grid)
    cf_local = _eval_candidates("event_lag_1", local_grid)

    if direction == "escalate":
        if cf_neighbor is not None:
            delta_nbr = cf_neighbor - base_vec["spatial_lag_events_t1"]
            summary = (
                f"Alert escalates from {current_tier} to {target_tier} (>= {target_threshold:.0%}) "
                f"if weighted neighbor conflict rises by +{delta_nbr:.2f} (to {cf_neighbor:.2f})."
            )
        elif cf_local is not None:
            delta_loc = cf_local - base_vec["event_lag_1"]
            summary = (
                f"Alert escalates from {current_tier} to {target_tier} (>= {target_threshold:.0%}) "
                f"if local prior-week events increase by +{int(delta_loc)} (to {int(cf_local)})."
            )
        else:
            # Test joint escalation across both local + neighbor signals
            joint_rows = []
            for lv in range(1, 16):
                vec = base_vec.copy()
                vec["event_lag_1"] = base_vec["event_lag_1"] + lv
                vec["roll_events_4w"] = base_vec["roll_events_4w"] + lv
                vec["spatial_lag_events_t1"] = base_vec["spatial_lag_events_t1"] + lv * 0.5
                joint_rows.append((lv, vec))
            joint_df = pd.DataFrame([r[1] for r in joint_rows])[feature_names]
            joint_probs = calibrated_clf.predict_proba(joint_df)[:, 1]
            hit = next(((lv, float(p)) for (lv, _), p in zip(joint_rows, joint_probs) if p >= target_threshold), None)
            if hit is not None:
                summary = (
                    f"Single-feature shocks alone do not reach {target_tier}; requires a combined spike "
                    f"(+{hit[0]} local events and +{hit[0]*0.5:.1f} neighbor spillover -> {hit[1]:.1%})."
                )
            else:
                summary = (
                    f"Low structural baseline keeps district below {target_tier} ({target_threshold:.0%}) "
                    f"under isolated single-week shocks."
                )
    else:
        if cf_local is not None:
            summary = (
                f"Risk de-escalates below High (< {target_threshold:.0%}) if local prior-week events "
                f"subside from {int(base_vec['event_lag_1'])} to {int(cf_local)}."
            )
        elif cf_neighbor is not None:
            summary = (
                f"Risk de-escalates below High (< {target_threshold:.0%}) if weighted neighbor spillover "
                f"drops from {base_vec['spatial_lag_events_t1']:.2f} to {cf_neighbor:.2f}."
            )
        else:
            summary = (
                f"Persistent structural baseline (52-wk sum={int(base_vec['roll_events_52w'])}) keeps "
                f"district in High Risk even if immediate weekly lags drop to zero."
            )

    return {
        "current_tier": current_tier,
        "target_tier": target_tier,
        "target_threshold": float(target_threshold),
        "direction": direction,
        "neighbor_threshold": cf_neighbor,
        "local_events_threshold": cf_local,
        "summary": summary,
    }
