"""Two-Stage Hurdle Risk Model (Stage 1 Occurrence + Isotonic Calibration + Stage 2 Severity)."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.isotonic import IsotonicRegression
from xgboost import XGBClassifier, XGBRegressor

from src.config import (
    FEATURES_ALL,
    XGB_CLF_PARAMS,
    XGB_REG_PARAMS,
    categorize_risk,
)


class IsotonicCalibratedClassifier(BaseEstimator, ClassifierMixin):
    """Version-agnostic wrapper applying Isotonic Regression over a prefit binary classifier."""

    def __init__(self, estimator: XGBClassifier) -> None:
        self.estimator = estimator
        self.calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self.classes_ = np.array([0, 1])

    def calibrate(self, X_cal: pd.DataFrame | np.ndarray, y_cal: pd.Series | np.ndarray) -> "IsotonicCalibratedClassifier":
        """Fit isotonic mapping from raw estimator positive probabilities to empirical outcomes."""
        raw_probs = np.asarray(self.estimator.predict_proba(X_cal)[:, 1], dtype=float)
        y_arr = np.asarray(y_cal, dtype=float)
        self.calibrator.fit(raw_probs, y_arr)
        return self

    def fit(self, X_cal: pd.DataFrame | np.ndarray, y_cal: pd.Series | np.ndarray) -> "IsotonicCalibratedClassifier":
        """Alias for calibrate() to satisfy scikit-learn estimator conventions."""
        return self.calibrate(X_cal, y_cal)

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return calibrated [P(0), P(1)] probabilities clipped strictly to [0.0, 1.0]."""
        raw_probs = np.asarray(self.estimator.predict_proba(X)[:, 1], dtype=float)
        cal_probs = np.clip(self.calibrator.predict(raw_probs), 0.0, 1.0)
        return np.column_stack([1.0 - cal_probs, cal_probs])

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict binary class labels using 0.50 calibrated probability cutoff."""
        probs = self.predict_proba(X)[:, 1]
        return (probs >= 0.5).astype(int)


def train_stage1_occurrence(
    tr_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    features: List[str] = FEATURES_ALL,
    target_col: str = "target",
) -> Tuple[XGBClassifier, IsotonicCalibratedClassifier]:
    """Train imbalanced Stage 1 XGBClassifier and calibrate probabilities via Isotonic Regression."""
    y_tr = tr_df[target_col].astype(int)
    pos_count = float(y_tr.sum())
    neg_count = float(len(y_tr) - pos_count)
    neg_to_pos_ratio = neg_count / (pos_count + 1e-5)

    raw_clf = XGBClassifier(scale_pos_weight=neg_to_pos_ratio, **XGB_CLF_PARAMS)
    raw_clf.fit(tr_df[features], y_tr)

    calibrated_clf = IsotonicCalibratedClassifier(estimator=raw_clf)
    calibrated_clf.calibrate(cal_df[features], cal_df[target_col].astype(int))
    return raw_clf, calibrated_clf


def train_stage2_severity(
    tr_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    features: List[str] = FEATURES_ALL,
) -> Tuple[XGBRegressor, pd.DataFrame]:
    """Train Stage 2 log-severity XGBRegressor on positive conflict district-weeks."""
    tr_pos = tr_df[tr_df["weekly_events"] >= 1].copy()
    if len(tr_pos) < 10:
        tr_pos = tr_df.copy()
    tr_pos["log_severity"] = np.log1p(np.maximum(0.0, tr_pos["weekly_fatalities"].astype(float)))

    cal_pos = cal_df[cal_df["weekly_events"] >= 1].copy()
    if len(cal_pos) < 10:
        cal_pos = cal_df.copy()
    cal_pos["log_severity"] = np.log1p(np.maximum(0.0, cal_pos["weekly_fatalities"].astype(float)))

    xgb_reg = XGBRegressor(**XGB_REG_PARAMS)
    xgb_reg.fit(tr_pos[features], tr_pos["log_severity"])
    return xgb_reg, cal_pos


def score_hurdle_predictions(
    X_df: pd.DataFrame,
    calibrated_clf: IsotonicCalibratedClassifier,
    severity_reg: XGBRegressor,
) -> pd.DataFrame:
    """Compute calibrated occurrence probability, expected severity, expected risk impact, and tier."""
    cal_probs = np.clip(calibrated_clf.predict_proba(X_df)[:, 1], 0.0, 1.0)
    pred_log_sev = severity_reg.predict(X_df)
    expected_sev = np.maximum(0.0, np.expm1(pred_log_sev))
    expected_impact = cal_probs * expected_sev

    return pd.DataFrame(
        {
            "calibrated_prob": cal_probs,
            "predicted_risk": cal_probs,
            "expected_severity": expected_sev,
            "expected_risk_impact": expected_impact,
            "risk_tier": [categorize_risk(float(p)) for p in cal_probs],
        },
        index=X_df.index,
    )
