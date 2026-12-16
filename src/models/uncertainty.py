"""Conformal uncertainty quantification (MAPIE v1) and empirical bootstrap probability CIs."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
from mapie.classification import SplitConformalClassifier
from mapie.regression import SplitConformalRegressor
from sklearn.utils import resample
from xgboost import XGBClassifier, XGBRegressor

from src.config import BOOTSTRAP_CI_RESAMPLES, CONFORMAL_CONFIDENCE, FEATURES_ALL, XGB_CLF_PARAMS
from src.models.hurdle_pipeline import IsotonicCalibratedClassifier


def fit_conformal_classifier(
    estimator: XGBClassifier | IsotonicCalibratedClassifier,
    X_cal: pd.DataFrame,
    y_cal: pd.Series,
    confidence_level: float = CONFORMAL_CONFIDENCE,
) -> SplitConformalClassifier:
    """Conformalize a prefit binary classifier using MAPIE v1 SplitConformalClassifier."""
    mapie_clf = SplitConformalClassifier(
        estimator=estimator,
        confidence_level=confidence_level,
        prefit=True,
    )
    mapie_clf.conformalize(X_cal, y_cal.astype(int))
    return mapie_clf


def fit_conformal_regressor(
    estimator: XGBRegressor,
    X_cal: pd.DataFrame,
    y_cal_log_sev: pd.Series,
    confidence_level: float = CONFORMAL_CONFIDENCE,
) -> SplitConformalRegressor:
    """Conformalize a prefit severity regressor using MAPIE v1 SplitConformalRegressor."""
    mapie_reg = SplitConformalRegressor(
        estimator=estimator,
        confidence_level=confidence_level,
        prefit=True,
    )
    mapie_reg.conformalize(X_cal, y_cal_log_sev.astype(float))
    return mapie_reg


def predict_conformal_uncertainty(
    X_df: pd.DataFrame,
    mapie_clf: SplitConformalClassifier,
    mapie_reg: SplitConformalRegressor,
) -> pd.DataFrame:
    """Compute MAPIE prediction-set ambiguity flags and conformal severity bounds."""
    _, set_preds = mapie_clf.predict_set(X_df)
    # set_preds shape: (n_samples, 2, 1) boolean
    include_0 = np.asarray(set_preds[:, 0, 0], dtype=bool)
    include_1 = np.asarray(set_preds[:, 1, 0], dtype=bool)
    is_ambiguous = include_0 & include_1
    uncertainty_flag = np.where(is_ambiguous, "High Uncertainty / Ambiguous", "Determinate")

    _, sev_intervals = mapie_reg.predict_interval(X_df)
    sev_lower = np.maximum(0.0, np.expm1(sev_intervals[:, 0, 0]))
    sev_upper = np.maximum(sev_lower, np.expm1(sev_intervals[:, 1, 0]))

    return pd.DataFrame(
        {
            "uncertainty_flag": uncertainty_flag,
            "is_high_uncertainty": is_ambiguous,
            "sev_lower": sev_lower,
            "sev_upper": sev_upper,
        },
        index=X_df.index,
    )


def compute_bootstrap_probability_cis(
    tr_df: pd.DataFrame,
    target_df: pd.DataFrame,
    calibrator: IsotonicCalibratedClassifier | None = None,
    features: List[str] = FEATURES_ALL,
    n_bootstraps: int = BOOTSTRAP_CI_RESAMPLES,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute empirical 90% (5th-95th percentile) bootstrap confidence intervals on P(Incident)."""
    y_tr = tr_df["target"].astype(int)
    pos_count = float(y_tr.sum())
    neg_count = float(len(y_tr) - pos_count)
    neg_to_pos = neg_count / (pos_count + 1e-5)

    X_eval = target_df[features]
    boot_preds = np.empty((n_bootstraps, len(X_eval)), dtype=float)

    for idx in range(n_bootstraps):
        boot_tr = resample(tr_df, replace=True, random_state=idx)
        boot_y = boot_tr["target"].astype(int)
        if boot_y.sum() == 0:
            boot_y.iloc[0] = 1
        boot_clf = XGBClassifier(
            scale_pos_weight=neg_to_pos,
            max_depth=XGB_CLF_PARAMS["max_depth"],
            min_child_weight=XGB_CLF_PARAMS["min_child_weight"],
            subsample=XGB_CLF_PARAMS["subsample"],
            colsample_bytree=XGB_CLF_PARAMS["colsample_bytree"],
            reg_alpha=XGB_CLF_PARAMS["reg_alpha"],
            reg_lambda=XGB_CLF_PARAMS["reg_lambda"],
            n_estimators=50,
            random_state=idx,
            eval_metric="logloss",
        )
        boot_clf.fit(boot_tr[features], boot_y)
        raw_p = boot_clf.predict_proba(X_eval)[:, 1]
        if calibrator is not None:
            raw_p = np.clip(calibrator.calibrator.predict(raw_p), 0.0, 1.0)
        boot_preds[idx] = np.clip(raw_p, 0.0, 1.0)

    ci_low = np.clip(np.percentile(boot_preds, 5, axis=0), 0.0, 1.0)
    ci_high = np.clip(np.percentile(boot_preds, 95, axis=0), ci_low, 1.0)
    return ci_low, ci_high
