"""Leakage-free Walk-Forward validation, significance testing, multi-horizon decay, and PSI drift."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, brier_score_loss, precision_recall_curve, roc_auc_score
from xgboost import XGBClassifier

from src.config import (
    EMBARGO_WEEKS,
    FEATURES_ALL,
    FEATURES_TEMPORAL,
    HORIZON_DAYS_MAP,
    HORIZONS_WEEKS,
    PRECISION_K,
    PSI_HEALTHY_MAX,
    PSI_MODERATE_MAX,
    PSI_TOP_FEATURES,
    WALK_FORWARD_FOLD_WEEKS,
    WALK_FORWARD_FOLDS,
    XGB_CLF_PARAMS,
)
from src.models.hurdle_pipeline import IsotonicCalibratedClassifier


def generate_walk_forward_folds(
    weeks_timeline: List[pd.Timestamp],
    n_folds: int = WALK_FORWARD_FOLDS,
    fold_size: int = WALK_FORWARD_FOLD_WEEKS,
    embargo_weeks: int = EMBARGO_WEEKS,
) -> List[Tuple[List[pd.Timestamp], List[pd.Timestamp]]]:
    """Generate chronologically expanding Walk-Forward folds with a strict embargo buffer."""
    total_weeks = len(weeks_timeline)
    folds: List[Tuple[List[pd.Timestamp], List[pd.Timestamp]]] = []
    for i in range(n_folds):
        end_train_idx = total_weeks - ((n_folds - i) * fold_size) - embargo_weeks
        start_test_idx = end_train_idx + embargo_weeks
        end_test_idx = start_test_idx + fold_size
        if end_train_idx <= 0 or end_test_idx > total_weeks:
            raise ValueError(
                f"Timeline length ({total_weeks}) too short for {n_folds} folds of {fold_size} weeks."
            )
        train_dates = weeks_timeline[:end_train_idx]
        test_dates = weeks_timeline[start_test_idx:end_test_idx]
        folds.append((train_dates, test_dates))
    return folds


def compute_pr_auc_and_pk(
    probs: np.ndarray,
    y_true: np.ndarray,
    k: int = PRECISION_K,
) -> Tuple[float, float]:
    """Compute PR-AUC and Top-K Precision on pooled predictions."""
    prec, rec, _ = precision_recall_curve(y_true, probs)
    prauc = float(auc(rec, prec))
    if len(y_true) == 0:
        return prauc, 0.0
    top_idx = np.argsort(probs)[-k:]
    pk = float(np.mean(y_true[top_idx]))
    return prauc, pk


def evaluate_fold_predictions(
    probs: np.ndarray,
    test_df: pd.DataFrame,
    model_name: str,
    fold_idx: int,
    target_col: str = "target",
    k: int = PRECISION_K,
) -> Dict[str, Any]:
    """Compute PR-AUC, AUROC, weekly-averaged Precision@K, and Brier score for one fold."""
    y = test_df[target_col].to_numpy(dtype=int)
    p = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    prec, rec, _ = precision_recall_curve(y, p)
    prauc = float(auc(rec, prec))
    auc_roc = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else 0.5
    brier = float(brier_score_loss(y, p))

    prec_at_k_weekly: List[float] = []
    weeks_arr = test_df["week"].to_numpy()
    for w in np.unique(weeks_arr):
        mask = weeks_arr == w
        w_y = y[mask]
        w_p = p[mask]
        if len(w_y) > 0:
            top_indices = np.argsort(w_p)[-k:]
            prec_at_k_weekly.append(float(np.mean(w_y[top_indices])))
    pk = float(np.mean(prec_at_k_weekly)) if prec_at_k_weekly else 0.0

    return {
        "Model": model_name,
        "Fold": int(fold_idx),
        "PR-AUC": prauc,
        "AUROC": auc_roc,
        "Precision@15": pk,
        "Brier": brier,
    }


def run_walk_forward_benchmark(
    labeled_panel: pd.DataFrame,
    folds: List[Tuple[List[pd.Timestamp], List[pd.Timestamp]]],
    features_all: List[str] = FEATURES_ALL,
    features_temporal: List[str] = FEATURES_TEMPORAL,
    target_col: str = "target",
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, np.ndarray]]:
    """Run leakage-free Walk-Forward benchmarking across baselines and ML models."""
    results: List[Dict[str, Any]] = []
    oos_y_list: List[np.ndarray] = []
    oos_weeks_list: List[np.ndarray] = []
    oos_pers_list: List[np.ndarray] = []
    oos_xgb_raw_list: List[np.ndarray] = []
    oos_xgb_cal_list: List[np.ndarray] = []

    for f_idx, (train_w, test_w) in enumerate(folds):
        train_sub = labeled_panel[labeled_panel["week"].isin(train_w)].copy()
        test_sub = labeled_panel[labeled_panel["week"].isin(test_w)].copy()

        X_tr = train_sub[features_all]
        y_tr = train_sub[target_col].astype(int)
        X_te = test_sub[features_all]

        # 1. Persistence baseline (t-1 normalized)
        pers_preds = np.clip(
            test_sub["event_lag_1"].to_numpy(dtype=float)
            / (float(test_sub["event_lag_1"].max()) + 1e-5),
            0.0,
            1.0,
        )

        # 2. 52-Week Historical Mean baseline
        hist_mean_preds = np.clip(
            test_sub["roll_events_52w"].to_numpy(dtype=float) / 52.0, 0.0, 1.0
        )

        # 3. Logistic Regression linear baseline
        lr = LogisticRegression(max_iter=1000)
        lr.fit(X_tr, y_tr)
        lr_preds = lr.predict_proba(X_te)[:, 1]

        neg_to_pos = float(len(y_tr) - y_tr.sum()) / (float(y_tr.sum()) + 1e-5)

        # 4. XGBoost (Temporal Only)
        xgb_temp = XGBClassifier(scale_pos_weight=neg_to_pos, **XGB_CLF_PARAMS)
        xgb_temp.fit(train_sub[features_temporal], y_tr)
        xgb_temp_preds = xgb_temp.predict_proba(test_sub[features_temporal])[:, 1]

        # 5. XGBoost (Temporal + Spatial + Graph, Raw)
        xgb_full = XGBClassifier(scale_pos_weight=neg_to_pos, **XGB_CLF_PARAMS)
        xgb_full.fit(X_tr, y_tr)
        xgb_full_preds = xgb_full.predict_proba(X_te)[:, 1]

        # 6. XGBoost (Temporal + Spatial + Graph, Isotonic Calibrated using tail of train_w)
        inner_cal_weeks = train_w[-12:]
        inner_tr_weeks = train_w[:-12]
        if len(inner_tr_weeks) >= 12:
            in_tr = train_sub[train_sub["week"].isin(inner_tr_weeks)]
            in_cal = train_sub[train_sub["week"].isin(inner_cal_weeks)]
            y_in_tr = in_tr[target_col].astype(int)
            in_ratio = float(len(y_in_tr) - y_in_tr.sum()) / (float(y_in_tr.sum()) + 1e-5)
            xgb_inner = XGBClassifier(scale_pos_weight=in_ratio, **XGB_CLF_PARAMS)
            xgb_inner.fit(in_tr[features_all], y_in_tr)
            iso_cal = IsotonicCalibratedClassifier(xgb_inner).calibrate(
                in_cal[features_all], in_cal[target_col].astype(int)
            )
            xgb_cal_preds = iso_cal.predict_proba(X_te)[:, 1]
        else:
            xgb_cal_preds = xgb_full_preds

        oos_y_list.append(test_sub[target_col].to_numpy(dtype=int))
        oos_weeks_list.append(test_sub["week"].to_numpy())
        oos_pers_list.append(pers_preds)
        oos_xgb_raw_list.append(xgb_full_preds)
        oos_xgb_cal_list.append(xgb_cal_preds)

        results.extend(
            [
                evaluate_fold_predictions(pers_preds, test_sub, "Persistence", f_idx, target_col),
                evaluate_fold_predictions(
                    hist_mean_preds, test_sub, "52-Wk Hist Mean", f_idx, target_col
                ),
                evaluate_fold_predictions(
                    lr_preds, test_sub, "Logistic Regression", f_idx, target_col
                ),
                evaluate_fold_predictions(
                    xgb_temp_preds, test_sub, "XGBoost (Temporal Only)", f_idx, target_col
                ),
                evaluate_fold_predictions(
                    xgb_full_preds, test_sub, "XGBoost (Temporal + Spatial)", f_idx, target_col
                ),
                evaluate_fold_predictions(
                    xgb_cal_preds,
                    test_sub,
                    "Hurdle XGBoost (Isotonic Calibrated)",
                    f_idx,
                    target_col,
                ),
            ]
        )

    fold_df = pd.DataFrame(results)
    summary_df = (
        fold_df.groupby("Model")[["PR-AUC", "AUROC", "Precision@15", "Brier"]]
        .mean()
        .reset_index()
        .sort_values("PR-AUC", ascending=False)
        .reset_index(drop=True)
    )
    oos_arrays = {
        "y_true": np.concatenate(oos_y_list),
        "weeks": np.concatenate(oos_weeks_list),
        "pers_probs": np.concatenate(oos_pers_list),
        "xgb_raw_probs": np.concatenate(oos_xgb_raw_list),
        "xgb_cal_probs": np.concatenate(oos_xgb_cal_list),
    }
    return fold_df, summary_df, oos_arrays


def paired_bootstrap_significance(
    y_true: np.ndarray,
    model_probs: np.ndarray,
    baseline_probs: np.ndarray,
    weeks_arr: np.ndarray | None = None,
    n_resamples: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap hypothesis test comparing model vs baseline on PR-AUC and Precision@15."""
    rng = np.random.default_rng(seed)
    delta_praucs: List[float] = []
    delta_p15s: List[float] = []

    if weeks_arr is not None:
        unique_weeks = np.unique(weeks_arr)
        week_slices = []
        for w in unique_weeks:
            mask = weeks_arr == w
            w_y = y_true[mask]
            w_m = model_probs[mask]
            w_b = baseline_probs[mask]
            m_p15 = float(np.mean(w_y[np.argsort(w_m)[-PRECISION_K:]]))
            b_p15 = float(np.mean(w_y[np.argsort(w_b)[-PRECISION_K:]]))
            week_slices.append((w_y, w_m, w_b, m_p15, b_p15))

        n_weeks = len(week_slices)
        for _ in range(n_resamples):
            w_idx = rng.integers(0, n_weeks, size=n_weeks)
            y_b = np.concatenate([week_slices[i][0] for i in w_idx])
            if y_b.sum() == 0:
                continue
            m_b = np.concatenate([week_slices[i][1] for i in w_idx])
            b_b = np.concatenate([week_slices[i][2] for i in w_idx])
            m_prec, m_rec, _ = precision_recall_curve(y_b, m_b)
            b_prec, b_rec, _ = precision_recall_curve(y_b, b_b)
            m_pr = float(auc(m_rec, m_prec))
            b_pr = float(auc(b_rec, b_prec))
            m_p15_mean = float(np.mean([week_slices[i][3] for i in w_idx]))
            b_p15_mean = float(np.mean([week_slices[i][4] for i in w_idx]))
            delta_praucs.append(m_pr - b_pr)
            delta_p15s.append(m_p15_mean - b_p15_mean)
    else:
        n = len(y_true)
        for _ in range(n_resamples):
            idx = rng.integers(0, n, size=n)
            y_b = y_true[idx]
            if y_b.sum() == 0:
                continue
            m_pr, m_p15 = compute_pr_auc_and_pk(model_probs[idx], y_b, k=PRECISION_K)
            b_pr, b_p15 = compute_pr_auc_and_pk(baseline_probs[idx], y_b, k=PRECISION_K)
            delta_praucs.append(m_pr - b_pr)
            delta_p15s.append(m_p15 - b_p15)

    d_pr = np.asarray(delta_praucs, dtype=float)
    d_p15 = np.asarray(delta_p15s, dtype=float)
    return {
        "pr_auc_p_value": float(np.mean(d_pr <= 0)) if len(d_pr) else 1.0,
        "precision_15_p_value": float(np.mean(d_p15 <= 0)) if len(d_p15) else 1.0,
        "pr_auc_mean_delta": float(np.mean(d_pr)) if len(d_pr) else 0.0,
        "precision_15_mean_delta": float(np.mean(d_p15)) if len(d_p15) else 0.0,
    }


def evaluate_multi_horizon_decay(
    panel_df: pd.DataFrame,
    train_dates: List[pd.Timestamp],
    test_dates: List[pd.Timestamp],
    features: List[str] = FEATURES_ALL,
) -> Dict[str, Dict[str, float]]:
    """Measure forecast decay across 7d (1w), 14d (2w), and 30d (4w) horizons."""
    horizon_scores: Dict[str, Dict[str, float]] = {}
    for h in HORIZONS_WEEKS:
        col = f"target_{h}w"
        h_tr = panel_df[panel_df["week"].isin(train_dates)].dropna(subset=[col])
        h_te = panel_df[panel_df["week"].isin(test_dates)].dropna(subset=[col])
        y_tr = h_tr[col].astype(int)
        neg_to_pos = float(len(y_tr) - y_tr.sum()) / (float(y_tr.sum()) + 1e-5)

        h_clf = XGBClassifier(scale_pos_weight=neg_to_pos, **XGB_CLF_PARAMS)
        h_clf.fit(h_tr[features], y_tr)
        h_preds = h_clf.predict_proba(h_te[features])[:, 1]
        y_te = h_te[col].to_numpy(dtype=int)

        prec, rec, _ = precision_recall_curve(y_te, h_preds)
        prauc = float(auc(rec, prec))
        auroc = float(roc_auc_score(y_te, h_preds)) if len(np.unique(y_te)) > 1 else 0.5

        # Weekly-averaged Precision@15
        p15_list = []
        weeks_arr = h_te["week"].to_numpy()
        for w in np.unique(weeks_arr):
            mask = weeks_arr == w
            w_y, w_p = y_te[mask], h_preds[mask]
            if len(w_y) > 0:
                p15_list.append(float(np.mean(w_y[np.argsort(w_p)[-PRECISION_K:]])))

        horizon_scores[str(h)] = {
            "horizon_weeks": int(h),
            "horizon_days": int(HORIZON_DAYS_MAP[h]),
            "PR-AUC": prauc,
            "AUROC": auroc,
            "Precision@15": float(np.mean(p15_list)) if p15_list else 0.0,
        }
    return horizon_scores


def compute_calibration_curve_data(
    y_true: np.ndarray,
    raw_probs: np.ndarray,
    cal_probs: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Compute binned calibration reliability curve arrays and Brier scores."""
    fop_raw, mpv_raw = calibration_curve(y_true, np.clip(raw_probs, 0.0, 1.0), n_bins=n_bins)
    fop_cal, mpv_cal = calibration_curve(y_true, np.clip(cal_probs, 0.0, 1.0), n_bins=n_bins)
    return {
        "raw_mean_predicted": [float(v) for v in mpv_raw],
        "raw_fraction_positives": [float(v) for v in fop_raw],
        "calibrated_mean_predicted": [float(v) for v in mpv_cal],
        "calibrated_fraction_positives": [float(v) for v in fop_cal],
        "raw_brier": float(brier_score_loss(y_true, np.clip(raw_probs, 0.0, 1.0))),
        "calibrated_brier": float(brier_score_loss(y_true, np.clip(cal_probs, 0.0, 1.0))),
    }


def calculate_psi(expected: pd.Series | np.ndarray, actual: pd.Series | np.ndarray, num_bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between reference and recent distributions."""
    exp_arr = np.asarray(expected, dtype=float)
    act_arr = np.asarray(actual, dtype=float)
    exp_bins, bin_edges = np.histogram(exp_arr, bins=num_bins)
    act_bins, _ = np.histogram(act_arr, bins=bin_edges)
    exp_ratio = (exp_bins + 1e-4) / float(np.sum(exp_bins + 1e-4))
    act_ratio = (act_bins + 1e-4) / float(np.sum(act_bins + 1e-4))
    return float(np.sum((act_ratio - exp_ratio) * np.log(act_ratio / exp_ratio)))


def compute_psi_drift(
    train_df: pd.DataFrame,
    recent_df: pd.DataFrame,
    features: List[str] = PSI_TOP_FEATURES,
) -> Dict[str, Any]:
    """Evaluate feature drift across top predictors and assign operational health status."""
    per_feature = {col: calculate_psi(train_df[col], recent_df[col]) for col in features}
    mean_psi = float(np.mean(list(per_feature.values()))) if per_feature else 0.0
    if mean_psi < PSI_HEALTHY_MAX:
        health = "Healthy (PSI < 0.10)"
        tier = "Healthy"
    elif mean_psi <= PSI_MODERATE_MAX:
        health = "Moderate Shift (0.10-0.25)"
        tier = "Moderate Shift"
    else:
        health = "Drift Alert (> 0.25)"
        tier = "Drift Alert"

    return {
        "per_feature_psi": per_feature,
        "mean_psi": mean_psi,
        "health_label": health,
        "health_tier": tier,
    }


def save_horizon_decay_plot(horizon_scores: Dict[str, Dict[str, float]], out_path: Path) -> Path:
    """Render and persist Multi-Horizon Forecasting Evaluation Decay Curve PNG."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(horizon_scores.values(), key=lambda item: item["horizon_days"])
    days = [item["horizon_days"] for item in ordered]
    pr_aucs = [item["PR-AUC"] for item in ordered]
    p15s = [item["Precision@15"] for item in ordered]

    fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor="#0B0F17")
    ax.set_facecolor("#111827")
    ax.plot(days, pr_aucs, "o-", linewidth=2.2, color="#38BDF8", label="PR-AUC")
    ax.plot(days, p15s, "s-", linewidth=2.2, color="#F97316", label="Precision@15")
    ax.set_xlabel("Forecast Horizon (Days)", color="#E2E8F0")
    ax.set_ylabel("Score Metric", color="#E2E8F0")
    ax.set_title("Multi-Horizon Forecasting Evaluation Decay Curve", color="#F8FAFC")
    ax.tick_params(colors="#CBD5E1")
    ax.grid(True, linestyle="--", alpha=0.25, color="#64748B")
    ax.legend(facecolor="#0F172A", edgecolor="#334155", labelcolor="#F8FAFC")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path
