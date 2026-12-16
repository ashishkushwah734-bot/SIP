"""Monte Carlo autoregressive 2026 predictive forecaster initialized from historical panel state."""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
from libpysal.weights import Queen
from xgboost import XGBRegressor

from src.config import FEATURES_ALL, categorize_risk
from src.features.panel_builder import _proximity_to_national_day
from src.models.explainability import _compute_xgb_treeshap
from src.models.hurdle_pipeline import IsotonicCalibratedClassifier


def generate_2026_forecast(
    panel_latest: pd.DataFrame,
    w_queen: Queen,
    calibrated_clf: IsotonicCalibratedClassifier,
    severity_reg: XGBRegressor,
    raw_xgb_clf,
    forecast_year: int = 2026,
    n_simulations: int = 25,
    seed: int = 42,
) -> pd.DataFrame:
    """Roll forward 2026 weekly conflict risk forecasts using vectorized Monte Carlo simulation.

    Each of the ``n_simulations`` trajectories samples discrete weekly incidents from the
    calibrated Stage-1 occurrence probability, propagates Queen spatial spillover across
    neighboring districts, updates strictly past rolling/lag windows and 2026 calendar
    features, and aggregates mean probabilities plus 5th-95th percentile uncertainty fans.
    """
    rng = np.random.default_rng(seed)
    df = panel_latest.copy()
    df["week_dt"] = pd.to_datetime(df["week"])
    ordered_ids: List[str] = list(w_queen.id_order)
    n_dist = len(ordered_ids)
    w_sparse = w_queen.sparse

    last_obs_week = df["week_dt"].max()
    target_end = pd.Timestamp(f"{forecast_year}-12-28")
    forecast_weeks = pd.date_range(
        start=last_obs_week + pd.Timedelta(weeks=1),
        end=target_end,
        freq="W-MON",
    )

    hist_tail = df[df["week_dt"] >= last_obs_week - pd.Timedelta(weeks=51)].copy()
    ev_pivot = (
        hist_tail.pivot(index="week_dt", columns="district_id", values="weekly_events")
        .reindex(columns=ordered_ids)
        .fillna(0.0)
    )
    fat_pivot = (
        hist_tail.pivot(index="week_dt", columns="district_id", values="weekly_fatalities")
        .reindex(columns=ordered_ids)
        .fillna(0.0)
    )

    latest_slice = (
        df[df["week_dt"] == last_obs_week]
        .drop_duplicates(subset=["district_id"])
        .set_index("district_id")
        .reindex(ordered_ids)
    )
    state_ids = latest_slice["state_id"].fillna("unknown").astype(str).tolist()
    betweenness = latest_slice["betweenness_centrality"].fillna(0.0).to_numpy(dtype=float)
    pagerank = latest_slice["pagerank_centrality"].fillna(0.0).to_numpy(dtype=float)
    centrality_rank = latest_slice["centrality_rank"].fillna(n_dist).to_numpy(dtype=int)
    base_ci_halfwidth = np.maximum(
        0.02,
        (
            latest_slice["prob_ci_high"].fillna(0.05).to_numpy(dtype=float)
            - latest_slice["prob_ci_low"].fillna(0.0).to_numpy(dtype=float)
        )
        * 0.5,
    )

    # Expand 52-week rolling buffers across M Monte Carlo trajectories: shape (n_sim, 52, n_dist)
    base_ev = ev_pivot.to_numpy(dtype=float)
    if len(base_ev) < 52:
        pad = np.zeros((52 - len(base_ev), n_dist), dtype=float)
        base_ev = np.vstack([pad, base_ev])
    else:
        base_ev = base_ev[-52:]

    base_fat = fat_pivot.to_numpy(dtype=float)
    if len(base_fat) < 52:
        pad_f = np.zeros((52 - len(base_fat), n_dist), dtype=float)
        base_fat = np.vstack([pad_f, base_fat])
    else:
        base_fat = base_fat[-52:]

    ev_buf = np.broadcast_to(base_ev[None, :, :], (n_simulations, 52, n_dist)).copy()
    fat_buf = np.broadcast_to(base_fat[None, :, :], (n_simulations, 52, n_dist)).copy()
    weeks_since = np.broadcast_to(
        latest_slice["weeks_since_last_event"].fillna(52.0).to_numpy(dtype=float)[None, :],
        (n_simulations, n_dist),
    ).copy()

    bet_flat = np.tile(betweenness, n_simulations)
    pr_flat = np.tile(pagerank, n_simulations)

    rows_out: List[pd.DataFrame] = []
    for step_idx, wk in enumerate(forecast_weeks, start=1):
        lag_1 = ev_buf[:, -1, :]
        lag_2 = ev_buf[:, -2, :]
        lag_4 = ev_buf[:, -4, :]
        roll_4w = ev_buf[:, -4:, :].sum(axis=1)
        roll_12w = ev_buf[:, -12:, :].sum(axis=1)
        roll_52w = ev_buf.sum(axis=1)
        roll_fat_4w = fat_buf[:, -4:, :].sum(axis=1)

        # Queen spatial lag per Monte Carlo world: (n_sim, n_dist) @ W.T
        spatial_t1 = np.asarray(lag_1 @ w_sparse.T, dtype=float)
        spatial_4w = np.asarray(roll_4w @ w_sparse.T, dtype=float)

        month = int(wk.month)
        month_sin = float(np.sin(2.0 * np.pi * month / 12.0))
        month_cos = float(np.cos(2.0 * np.pi * month / 12.0))
        prox_nat = float(_proximity_to_national_day(pd.Timestamp(wk)))

        n_total = n_simulations * n_dist
        step_X = pd.DataFrame(
            {
                "event_lag_1": lag_1.ravel(),
                "event_lag_2": lag_2.ravel(),
                "event_lag_4": lag_4.ravel(),
                "roll_events_4w": roll_4w.ravel(),
                "roll_events_12w": roll_12w.ravel(),
                "roll_events_52w": roll_52w.ravel(),
                "roll_fatalities_4w": roll_fat_4w.ravel(),
                "weeks_since_last_event": weeks_since.ravel(),
                "month_sin": np.full(n_total, month_sin, dtype=float),
                "month_cos": np.full(n_total, month_cos, dtype=float),
                "proximity_national_day": np.full(n_total, prox_nat, dtype=float),
                "spatial_lag_events_t1": spatial_t1.ravel(),
                "spatial_lag_events_4w": spatial_4w.ravel(),
                "betweenness_centrality": bet_flat,
                "pagerank_centrality": pr_flat,
            }
        )[FEATURES_ALL]

        cal_probs_all = np.clip(calibrated_clf.predict_proba(step_X)[:, 1], 0.0, 1.0).reshape(
            n_simulations, n_dist
        )
        exp_sev_all = np.maximum(0.0, np.expm1(severity_reg.predict(step_X))).reshape(
            n_simulations, n_dist
        )
        exp_impact_all = cal_probs_all * exp_sev_all

        mean_prob = cal_probs_all.mean(axis=0)
        mean_sev = exp_sev_all.mean(axis=0)
        mean_impact = exp_impact_all.mean(axis=0)

        # Combine Monte Carlo simulation spread with baseline epistemic CI width
        mc_low = np.percentile(cal_probs_all, 5, axis=0)
        mc_high = np.percentile(cal_probs_all, 95, axis=0)
        horizon_pad = base_ci_halfwidth * float(np.sqrt(1.0 + 0.05 * step_idx))
        ci_low = np.clip(np.minimum(mc_low, mean_prob - horizon_pad), 0.0, 1.0)
        ci_high = np.clip(np.maximum(mc_high, mean_prob + horizon_pad), ci_low, 1.0)

        # Mean feature snapshot across paths for SHAP attribution & live UI
        mean_features_df = pd.DataFrame(
            {
                "event_lag_1": lag_1.mean(axis=0),
                "event_lag_2": lag_2.mean(axis=0),
                "event_lag_4": lag_4.mean(axis=0),
                "roll_events_4w": roll_4w.mean(axis=0),
                "roll_events_12w": roll_12w.mean(axis=0),
                "roll_events_52w": roll_52w.mean(axis=0),
                "roll_fatalities_4w": roll_fat_4w.mean(axis=0),
                "weeks_since_last_event": weeks_since.mean(axis=0),
                "month_sin": month_sin,
                "month_cos": month_cos,
                "proximity_national_day": prox_nat,
                "spatial_lag_events_t1": spatial_t1.mean(axis=0),
                "spatial_lag_events_4w": spatial_4w.mean(axis=0),
                "betweenness_centrality": betweenness,
                "pagerank_centrality": pagerank,
            }
        )[FEATURES_ALL]

        shap_mat = _compute_xgb_treeshap(raw_xgb_clf, mean_features_df)
        top_drivers = [
            ", ".join(FEATURES_ALL[idx] for idx in np.argsort(np.abs(row_sv))[-3:][::-1])
            for row_sv in shap_mat
        ]

        if wk.year >= forecast_year:
            step_df = mean_features_df.copy()
            step_df["district_id"] = ordered_ids
            step_df["state_id"] = state_ids
            step_df["week"] = wk
            step_df["forecast_horizon_weeks"] = step_idx
            step_df["centrality_rank"] = centrality_rank
            step_df["calibrated_prob"] = mean_prob.astype(np.float32)
            step_df["prob_ci_low"] = ci_low.astype(np.float32)
            step_df["prob_ci_high"] = ci_high.astype(np.float32)
            step_df["expected_severity"] = mean_sev.astype(np.float32)
            step_df["expected_risk_impact"] = mean_impact.astype(np.float32)
            step_df["risk_tier"] = [categorize_risk(float(p)) for p in mean_prob]
            step_df["top_3_shap_drivers"] = top_drivers
            step_df["is_forecast"] = True
            rows_out.append(step_df)

        # Sample discrete incident occurrences for next step in each Monte Carlo trajectory
        sampled_occurred = rng.random((n_simulations, n_dist)) < cal_probs_all
        extra_events = rng.poisson(0.35, size=(n_simulations, n_dist))
        sampled_events = np.where(sampled_occurred, 1.0 + extra_events, 0.0)
        sampled_fat = np.where(sampled_occurred, exp_sev_all, 0.0)

        ev_buf[:, :-1, :] = ev_buf[:, 1:, :]
        ev_buf[:, -1, :] = sampled_events
        fat_buf[:, :-1, :] = fat_buf[:, 1:, :]
        fat_buf[:, -1, :] = sampled_fat
        weeks_since = np.where(sampled_occurred, 0.0, weeks_since + 1.0)

    out_df = pd.concat(rows_out, ignore_index=True)
    float_cols = out_df.select_dtypes(include=["float64"]).columns
    if len(float_cols) > 0:
        out_df[float_cols] = out_df[float_cols].astype(np.float32)
    return out_df.sort_values(["district_id", "week"]).reset_index(drop=True)
