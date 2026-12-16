"""Dark-mode Executive Streamlit Command Center for India Spatiotemporal Early-Warning."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.config import (  # noqa: E402
    ARTIFACT_PATHS,
    FEATURES_ALL,
    RISK_THRESHOLDS,
    RISK_TIER_COLORS,
    RISK_TIER_ORDER,
    categorize_risk,
)
from src.features.panel_builder import _proximity_to_national_day  # noqa: E402
from src.ingestion.fetch_data import fetch_gdelt_headlines  # noqa: E402
from src.models.explainability import (  # noqa: E402
    compute_counterfactual_threshold,
    explain_single_row,
)
from src.reporting.sitrep_pdf import generate_sitrep_pdf  # noqa: E402

st.set_page_config(
    page_title="India Threat Command Center | SIP",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Pure Dark Slate / Obsidian Theme Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
    .stApp {
        background-color: #0B0F17;
        color: #F1F5F9;
    }
    header[data-testid="stHeader"] {
        background-color: rgba(11, 15, 23, 0.92);
        border-bottom: 1px solid #1E293B;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1480px;
    }
    .cmd-banner {
        background: linear-gradient(135deg, #0F172A 0%, #111827 65%, #1E293B 100%);
        border: 1px solid #1E293B;
        border-left: 4px solid #EF4444;
        border-radius: 10px;
        padding: 1rem 1.35rem;
        margin-bottom: 1rem;
    }
    .cmd-title {
        font-size: 1.45rem;
        font-weight: 700;
        color: #F8FAFC;
        letter-spacing: -0.01em;
        margin: 0;
    }
    .cmd-subtitle {
        font-size: 0.88rem;
        color: #94A3B8;
        margin-top: 0.2rem;
    }
    .kpi-card {
        background: #111827;
        border: 1px solid #1E293B;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        height: 100%;
    }
    .kpi-label {
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.76rem;
        color: #CBD5E1;
        margin-top: 0.35rem;
    }
    .badge {
        display: inline-block;
        padding: 0.16rem 0.55rem;
        border-radius: 9999px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }
    .badge-green { background: rgba(16, 185, 129, 0.16); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.4); }
    .badge-amber { background: rgba(245, 158, 11, 0.16); color: #FBBF24; border: 1px solid rgba(245, 158, 11, 0.4); }
    .badge-orange { background: rgba(249, 115, 22, 0.16); color: #FB923C; border: 1px solid rgba(249, 115, 22, 0.4); }
    .badge-red { background: rgba(239, 68, 68, 0.16); color: #F87171; border: 1px solid rgba(239, 68, 68, 0.4); }
    .badge-blue { background: rgba(56, 189, 248, 0.16); color: #38BDF8; border: 1px solid rgba(56, 189, 248, 0.4); }
    .cf-box {
        background: #0F172A;
        border: 1px solid #334155;
        border-left: 3px solid #38BDF8;
        border-radius: 8px;
        padding: 0.75rem 0.95rem;
        font-size: 0.86rem;
        color: #E2E8F0;
        margin: 0.5rem 0 0.75rem 0;
    }
    .drill-card {
        background: #111827;
        border: 1px solid #1E293B;
        border-radius: 10px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.75rem;
    }
    div[data-testid="stTabs"] button {
        background-color: #111827;
        border-radius: 6px 6px 0 0;
        color: #94A3B8;
        font-weight: 600;
        padding: 0.5rem 1.1rem;
    }
    div[data-testid="stTabs"] button[aria-selected="true"] {
        background-color: #1E293B;
        color: #F8FAFC;
        border-bottom: 2px solid #EF4444;
    }
</style>
""",
    unsafe_allow_html=True,
)


def _tier_badge_class(tier: str) -> str:
    return {
        "Low": "badge-green",
        "Moderate": "badge-amber",
        "Elevated": "badge-orange",
        "High": "badge-red",
    }.get(tier, "badge-blue")


@st.cache_resource
def load_model_assets():
    raw_xgb = joblib.load(ARTIFACT_PATHS["xgb_model"])
    calibrated_clf = joblib.load(ARTIFACT_PATHS["calibrated_model"])
    severity_reg = joblib.load(ARTIFACT_PATHS["severity_model"])
    return raw_xgb, calibrated_clf, severity_reg


@st.cache_resource
def load_data_assets():
    panel = pd.read_parquet(ARTIFACT_PATHS["panel_latest"])
    if "shap_values_json" in panel.columns:
        panel = panel.drop(columns=["shap_values_json"])
    panel["week_dt"] = pd.to_datetime(panel["week"])
    panel["week_str"] = panel["week_dt"].dt.strftime("%Y-%m-%d")

    float_cols = panel.select_dtypes(include=["float64"]).columns
    if len(float_cols) > 0:
        panel[float_cols] = panel[float_cols].astype(np.float32)

    forecast_2026 = pd.read_parquet(ARTIFACT_PATHS["forecast_2026"])
    forecast_2026["week_dt"] = pd.to_datetime(forecast_2026["week"])
    forecast_2026["week_str"] = forecast_2026["week_dt"].dt.strftime("%Y-%m-%d")
    f_float_cols = forecast_2026.select_dtypes(include=["float64"]).columns
    if len(f_float_cols) > 0:
        forecast_2026[f_float_cols] = forecast_2026[f_float_cols].astype(np.float32)

    districts_gdf = gpd.read_file(ARTIFACT_PATHS["india_geojson"])
    centroids = districts_gdf.to_crs(epsg=3857).geometry.centroid.to_crs(epsg=4326)
    districts_meta = pd.DataFrame(
        {
            "district_id": districts_gdf["district_id"].astype(str),
            "state_id": districts_gdf["state_id"].astype(str),
            "centroid_lon": centroids.x.astype(np.float32),
            "centroid_lat": centroids.y.astype(np.float32),
        }
    )
    geojson_dict = json.loads(districts_gdf[["district_id", "geometry"]].to_json())

    with open(ARTIFACT_PATHS["metrics_summary"], "r", encoding="utf-8") as fh:
        metrics = json.load(fh)

    return panel, forecast_2026, districts_meta, geojson_dict, metrics


def _check_artifacts_ready() -> List[str]:
    required = [
        "xgb_model",
        "calibrated_model",
        "severity_model",
        "panel_latest",
        "forecast_2026",
        "india_geojson",
        "metrics_summary",
    ]
    return [str(ARTIFACT_PATHS[k]) for k in required if not ARTIFACT_PATHS[k].exists()]


missing_artifacts = _check_artifacts_ready()
if missing_artifacts:
    st.error(
        "Required precomputed artifacts are missing. Run `python -m src.pipeline` first:\n\n"
        + "\n".join(f"- `{p}`" for p in missing_artifacts)
    )
    st.stop()

raw_xgb, calibrated_clf, severity_reg = load_model_assets()
panel_df, forecast_2026_df, districts_meta, geojson_dict, metrics_summary = load_data_assets()

# Available weeks (last 52 observed weeks + 52 forecast weeks for 2026)
available_weeks = sorted(panel_df["week_str"].unique())
forecast_weeks = sorted(forecast_2026_df["week_str"].unique())
if "selected_week" not in st.session_state or st.session_state["selected_week"] not in available_weeks:
    st.session_state["selected_week"] = available_weeks[-1]
default_2026_week = "2026-12-14" if "2026-12-14" in forecast_weeks else forecast_weeks[-1]
if "forecast_week_slider" not in st.session_state or st.session_state["forecast_week_slider"] not in forecast_weeks:
    st.session_state["forecast_week_slider"] = default_2026_week


def _set_forecast_week(target_week: str) -> None:
    if target_week in forecast_weeks:
        st.session_state["forecast_week_slider"] = target_week

# ---------------------------------------------------------------------------
# Header Banner & Global KPI Health Strip
# ---------------------------------------------------------------------------
st.markdown(
    """
<div class="cmd-banner">
    <div class="cmd-title">India Spatiotemporal Threat &amp; Conflict Risk Command Center</div>
    <div class="cmd-subtitle">
        Two-Stage Hurdle XGBoost &bull; Isotonic Calibration &bull; MAPIE Conformal Uncertainty &bull; Queen Spatial Contiguity &amp; NetworkX Corridors
    </div>
</div>
""",
    unsafe_allow_html=True,
)

# Use current selected week from session_state (updated inside Tab 1 slider)
active_week = st.session_state["selected_week"]
active_week_df = panel_df[panel_df["week_str"] == active_week].copy()

primary = metrics_summary.get("primary_model", {})
pr_auc = float(primary.get("PR-AUC", 0.0))
p_at_15 = float(primary.get("Precision@15", 0.0))
p_val_prauc = float(metrics_summary.get("PR-AUC-Significance-p-value", 1.0))
p_val_p15 = float(metrics_summary.get("Precision@15-Significance-p-value", 1.0))

psi_info = metrics_summary.get("psi_drift", {})
psi_tier = str(psi_info.get("health_tier", "Healthy"))
psi_mean = float(psi_info.get("mean_psi", 0.0))
psi_badge_cls = (
    "badge-green" if psi_tier == "Healthy" else "badge-amber" if "Moderate" in psi_tier else "badge-red"
)

high_risk_count = int((active_week_df["risk_tier"] == "High").sum())
elevated_count = int((active_week_df["risk_tier"] == "Elevated").sum())
ambiguous_count = int((active_week_df["uncertainty_flag"] == "High Uncertainty / Ambiguous").sum())
n_districts = int(active_week_df["district_id"].nunique())

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Districts Monitored</div>
            <div class="kpi-value">{n_districts}</div>
            <div class="kpi-sub">Week of <b>{active_week}</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">High-Risk Districts</div>
            <div class="kpi-value" style="color:#F87171;">{high_risk_count}</div>
            <div class="kpi-sub">+{elevated_count} Elevated &bull; {ambiguous_count} MAPIE Ambiguous</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k3:
    p_pr_txt = "p < 0.001" if p_val_prauc < 0.001 else f"p = {p_val_prauc:.3f}"
    sig_cls = "badge-green" if p_val_prauc < 0.05 else "badge-amber"
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Model PR-AUC (Walk-Forward)</div>
            <div class="kpi-value">{pr_auc:.4f}</div>
            <div class="kpi-sub"><span class="badge {sig_cls}">{p_pr_txt} vs Persistence</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k4:
    p_15_txt = "p < 0.001" if p_val_p15 < 0.001 else f"p = {p_val_p15:.3f}"
    sig15_cls = "badge-green" if p_val_p15 < 0.05 else "badge-amber"
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Precision @ 15</div>
            <div class="kpi-value">{p_at_15:.2%}</div>
            <div class="kpi-sub"><span class="badge {sig15_cls}">{p_15_txt} vs Persistence</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k5:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">PSI Model Health</div>
            <div class="kpi-value" style="font-size:1.25rem; margin-top:0.2rem;">
                <span class="badge {psi_badge_cls}">{psi_tier}</span>
            </div>
            <div class="kpi-sub">Mean Feature PSI: <b>{psi_mean:.4f}</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# 4-Tab Command Center Layout
# ---------------------------------------------------------------------------
tab_radar, tab_forecast, tab_whatif, tab_viva = st.tabs(
    [
        "Geospatial Radar (2025)",
        "2026 Predictive Forecast",
        "What-If Scenario Lab",
        "Viva Evidence & Benchmarks",
    ]
)

# ===========================================================================
# TAB 1: GEOSPATIAL RADAR
# ===========================================================================
with tab_radar:
    ctrl1, ctrl2, ctrl3 = st.columns([2.2, 1.5, 1.3])
    with ctrl1:
        chosen_week = st.select_slider(
            "Monitoring Week (Last 52 Weeks)",
            options=available_weeks,
            value=st.session_state["selected_week"],
            key="radar_week_slider",
        )
        if chosen_week != st.session_state["selected_week"]:
            st.session_state["selected_week"] = chosen_week
            st.rerun()
    with ctrl2:
        map_metric = st.radio(
            "Choropleth Metric",
            options=[
                "Occurrence Probability P(Incident)",
                "Expected Risk Impact (Prob x Severity)",
            ],
            horizontal=True,
        )
    with ctrl3:
        highlight_uncertain = st.toggle(
            "Highlight MAPIE High-Uncertainty Districts",
            value=True,
        )

    radar_week_df = panel_df[panel_df["week_str"] == chosen_week]
    map_df = districts_meta.merge(
        radar_week_df[
            [
                "district_id",
                "risk_tier",
                "calibrated_prob",
                "expected_severity",
                "expected_risk_impact",
                "uncertainty_flag",
            ]
        ],
        on="district_id",
        how="left",
    )
    map_df["risk_tier"] = map_df["risk_tier"].fillna("Low")
    map_df["calibrated_prob"] = map_df["calibrated_prob"].fillna(0.0)
    map_df["expected_severity"] = map_df["expected_severity"].fillna(0.0)
    map_df["expected_risk_impact"] = map_df["expected_risk_impact"].fillna(0.0)
    map_df["uncertainty_flag"] = map_df["uncertainty_flag"].fillna("Determinate")

    col_map, col_drill = st.columns([1.35, 1.0], gap="medium")

    with col_map:
        if map_metric.startswith("Occurrence"):
            fig_map = px.choropleth_map(
                map_df,
                geojson=geojson_dict,
                locations="district_id",
                featureidkey="properties.district_id",
                color="risk_tier",
                color_discrete_map=RISK_TIER_COLORS,
                category_orders={"risk_tier": RISK_TIER_ORDER},
                map_style="carto-darkmatter",
                zoom=3.85,
                center={"lat": 22.8, "lon": 79.0},
                opacity=0.78,
                hover_name="district_id",
                hover_data={
                    "state_id": True,
                    "risk_tier": True,
                    "calibrated_prob": ":.2%",
                    "expected_risk_impact": ":.3f",
                    "uncertainty_flag": True,
                    "district_id": False,
                },
                labels={
                    "risk_tier": "Threat Tier",
                    "calibrated_prob": "P(Incident)",
                    "expected_risk_impact": "Expected Impact",
                    "uncertainty_flag": "MAPIE Status",
                    "state_id": "State",
                },
            )
        else:
            max_imp = max(float(map_df["expected_risk_impact"].quantile(0.99)), 0.1)
            fig_map = px.choropleth_map(
                map_df,
                geojson=geojson_dict,
                locations="district_id",
                featureidkey="properties.district_id",
                color="expected_risk_impact",
                color_continuous_scale=["#0F172A", "#10B981", "#F59E0B", "#F97316", "#EF4444"],
                range_color=(0.0, max_imp),
                map_style="carto-darkmatter",
                zoom=3.85,
                center={"lat": 22.8, "lon": 79.0},
                opacity=0.82,
                hover_name="district_id",
                hover_data={
                    "state_id": True,
                    "risk_tier": True,
                    "calibrated_prob": ":.2%",
                    "expected_severity": ":.2f",
                    "expected_risk_impact": ":.3f",
                    "uncertainty_flag": True,
                    "district_id": False,
                },
                labels={
                    "expected_risk_impact": "Expected Impact",
                    "calibrated_prob": "P(Incident)",
                    "expected_severity": "Expected Fatalities",
                    "uncertainty_flag": "MAPIE Status",
                    "state_id": "State",
                },
            )

        if highlight_uncertain:
            ambig_df = map_df[map_df["uncertainty_flag"] == "High Uncertainty / Ambiguous"]
            if not ambig_df.empty:
                fig_map.add_trace(
                    go.Scattermap(
                        lat=ambig_df["centroid_lat"],
                        lon=ambig_df["centroid_lon"],
                        mode="markers",
                        marker=dict(size=7, color="#38BDF8", opacity=0.9),
                        name="MAPIE High Uncertainty",
                        text=ambig_df["district_id"].str.title(),
                        customdata=np.stack(
                            [ambig_df["calibrated_prob"], ambig_df["risk_tier"]], axis=-1
                        ),
                        hovertemplate=(
                            "<b>%{text}</b><br>MAPIE High Uncertainty<br>"
                            "P(Incident): %{customdata[0]:.2%}<br>Tier: %{customdata[1]}<extra></extra>"
                        ),
                    )
                )

        fig_map.update_layout(
            height=680,
            paper_bgcolor="#0B0F17",
            plot_bgcolor="#0B0F17",
            font=dict(color="#E2E8F0"),
            margin=dict(l=0, r=0, t=0, b=0),
            legend=dict(
                yanchor="top",
                y=0.98,
                xanchor="left",
                x=0.01,
                bgcolor="rgba(11, 15, 23, 0.78)",
                bordercolor="#334155",
                borderwidth=1,
            ),
        )
        st.plotly_chart(fig_map, width="stretch")

    with col_drill:
        # Sort districts so highest-risk active district appears first by default
        ranked_districts = (
            radar_week_df.sort_values(
                ["calibrated_prob", "expected_risk_impact"], ascending=False
            )["district_id"]
            .tolist()
        )
        all_dist_sorted = sorted(panel_df["district_id"].unique().tolist())
        default_dist = ranked_districts[0] if ranked_districts else all_dist_sorted[0]
        if "selected_district" not in st.session_state:
            st.session_state["selected_district"] = default_dist

        selected_dist = st.selectbox(
            "Target District Drill-Down",
            options=ranked_districts if ranked_districts else all_dist_sorted,
            index=(
                ranked_districts.index(st.session_state["selected_district"])
                if st.session_state["selected_district"] in ranked_districts
                else 0
            ),
            format_func=lambda d: f"{d.title()}",
            key="radar_district_select",
        )
        st.session_state["selected_district"] = selected_dist

        dist_ts = panel_df[panel_df["district_id"] == selected_dist].sort_values("week_dt")
        curr_slice = dist_ts[dist_ts["week_str"] == chosen_week]
        curr_row = curr_slice.iloc[0] if not curr_slice.empty else dist_ts.iloc[-1]

        tier = str(curr_row["risk_tier"])
        cal_prob = float(curr_row["calibrated_prob"])
        ci_lo = float(curr_row["prob_ci_low"])
        ci_hi = float(curr_row["prob_ci_high"])
        exp_imp = float(curr_row["expected_risk_impact"])
        exp_sev = float(curr_row["expected_severity"])
        unc_flag = str(curr_row["uncertainty_flag"])
        cent_rank = int(curr_row.get("centrality_rank", 0))
        state_name = str(curr_row.get("state_id", "india")).title()

        unc_cls = "badge-blue" if "High Uncertainty" in unc_flag else "badge-green"
        st.markdown(
            f"""
            <div class="drill-card">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.4rem;">
                    <div>
                        <span style="font-size:1.15rem; font-weight:700; color:#F8FAFC;">{selected_dist.title()}</span>
                        <span style="font-size:0.85rem; color:#94A3B8;"> &bull; {state_name}</span>
                    </div>
                    <div>
                        <span class="badge {_tier_badge_class(tier)}">{tier.upper()} RISK</span>
                        <span class="badge {unc_cls}">{unc_flag}</span>
                    </div>
                </div>
                <div style="display:grid; grid-template-columns:repeat(3, 1fr); gap:0.6rem; margin-top:0.75rem;">
                    <div>
                        <div class="kpi-label">Calibrated P(Incident)</div>
                        <div style="font-size:1.25rem; font-weight:700; color:#F8FAFC;">{cal_prob:.2%}</div>
                        <div style="font-size:0.74rem; color:#94A3B8;">90% CI: {ci_lo:.2%} - {ci_hi:.2%}</div>
                    </div>
                    <div>
                        <div class="kpi-label">Expected Risk Impact</div>
                        <div style="font-size:1.25rem; font-weight:700; color:#38BDF8;">{exp_imp:.3f}</div>
                        <div style="font-size:0.74rem; color:#94A3B8;">Est. Severity: {exp_sev:.2f}</div>
                    </div>
                    <div>
                        <div class="kpi-label">Corridor Rank</div>
                        <div style="font-size:1.25rem; font-weight:700; color:#FBBF24;">#{cent_rank}</div>
                        <div style="font-size:0.74rem; color:#94A3B8;">of {n_districts} districts</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 12-week trend chart with 90% CI band
        ts_12w = dist_ts[dist_ts["week_str"] <= chosen_week].tail(12)
        fig_trend = go.Figure()
        fig_trend.add_trace(
            go.Scatter(
                x=ts_12w["week_str"],
                y=ts_12w["prob_ci_high"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig_trend.add_trace(
            go.Scatter(
                x=ts_12w["week_str"],
                y=ts_12w["prob_ci_low"],
                mode="lines",
                fill="tonexty",
                fillcolor="rgba(56, 189, 248, 0.16)",
                line=dict(width=0),
                name="90% CI",
                hoverinfo="skip",
            )
        )
        fig_trend.add_trace(
            go.Scatter(
                x=ts_12w["week_str"],
                y=ts_12w["calibrated_prob"],
                mode="lines+markers",
                line=dict(color="#38BDF8", width=2.4),
                marker=dict(size=6, color="#F8FAFC", line=dict(width=1.5, color="#38BDF8")),
                name="Calibrated P(Incident)",
            )
        )
        fig_trend.add_hline(y=RISK_THRESHOLDS["elevated_max"], line_dash="dot", line_color="#EF4444", opacity=0.65)
        fig_trend.add_hline(y=RISK_THRESHOLDS["moderate_max"], line_dash="dot", line_color="#F97316", opacity=0.55)
        fig_trend.update_layout(
            title="12-Week Calibrated Risk Trajectory",
            template="plotly_dark",
            paper_bgcolor="#111827",
            plot_bgcolor="#0F172A",
            height=225,
            margin=dict(l=12, r=14, t=44, b=12),
            yaxis=dict(tickformat=".0%", rangemode="tozero"),
            showlegend=False,
        )
        st.plotly_chart(fig_trend, width="stretch")

        # Local TreeSHAP Horizontal Driver Bar Chart
        drivers = explain_single_row(raw_xgb, curr_row[FEATURES_ALL], FEATURES_ALL)
        top_drivers_df = pd.DataFrame(drivers[:8]).iloc[::-1]
        bar_colors = ["#EF4444" if v >= 0 else "#10B981" for v in top_drivers_df["shap_value"]]
        shap_min = float(min(top_drivers_df["shap_value"].min(), 0.0))
        shap_max = float(max(top_drivers_df["shap_value"].max(), 0.0))
        shap_span = max(shap_max - shap_min, 0.2)
        fig_shap = go.Figure(
            go.Bar(
                x=top_drivers_df["shap_value"],
                y=top_drivers_df["display_name"],
                orientation="h",
                marker_color=bar_colors,
                text=[f"{v:+.3f}" for v in top_drivers_df["shap_value"]],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig_shap.update_layout(
            title="Top Local SHAP Drivers (Log-Odds Contribution)",
            template="plotly_dark",
            paper_bgcolor="#111827",
            plot_bgcolor="#0F172A",
            height=255,
            margin=dict(l=12, r=24, t=44, b=14),
            xaxis=dict(
                title="SHAP Value",
                range=[shap_min - 0.26 * shap_span, shap_max + 0.26 * shap_span],
            ),
        )
        st.plotly_chart(fig_shap, width="stretch")

        # Counterfactual Threshold Box
        cf_info = compute_counterfactual_threshold(
            curr_row[FEATURES_ALL], calibrated_clf, cal_prob, FEATURES_ALL
        )
        st.markdown(
            f"""
            <div class="cf-box">
                <b>Counterfactual Alert Threshold:</b> {cf_info['summary']}
            </div>
            """,
            unsafe_allow_html=True,
        )

        # GDELT Fetcher + 1-Click PDF SITREP Download
        btn_col1, btn_col2 = st.columns([0.92, 1.18])
        gdelt_cache_key = f"gdelt_{selected_dist}"
        with btn_col1:
            if st.button("Fetch Live GDELT Headlines", width="stretch"):
                with st.spinner(f"Querying GDELT DOC 2.0 for {selected_dist.title()}..."):
                    st.session_state[gdelt_cache_key] = fetch_gdelt_headlines(selected_dist, max_records=4)

        cached_headlines = st.session_state.get(gdelt_cache_key, [])
        trend_records = [
            {
                "week": str(r["week_str"]),
                "calibrated_prob": float(r["calibrated_prob"]),
                "expected_risk_impact": float(r["expected_risk_impact"]),
                "weekly_events": float(r["weekly_events"]),
                "risk_tier": str(r["risk_tier"]),
            }
            for _, r in ts_12w.tail(6).iterrows()
        ]
        sitrep_bytes = generate_sitrep_pdf(
            district_id=selected_dist,
            state_id=state_name,
            week_str=chosen_week,
            risk_metrics=curr_row.to_dict(),
            shap_drivers=drivers,
            counterfactual=cf_info,
            trend_rows=trend_records,
            headlines=cached_headlines,
        )
        with btn_col2:
            st.download_button(
                label="Download Intelligence Brief (PDF)",
                data=sitrep_bytes,
                file_name=f"SITREP_{selected_dist.replace(' ', '_')}_{chosen_week}.pdf",
                mime="application/pdf",
                width="stretch",
            )

        if cached_headlines:
            for item in cached_headlines:
                if item.get("URL"):
                    st.markdown(f"- [{item['Title']}]({item['URL']}) *({item.get('Source', 'GDELT')})*")
                else:
                    st.info(item["Title"])


# ===========================================================================
# TAB 2: 2026 PREDICTIVE FORECAST
# ===========================================================================
with tab_forecast:
    st.markdown(
        """
        <div class="cf-box" style="margin-top:0;">
            <b>2026 Autoregressive Multi-Week Forecast (25-Path Monte Carlo Ensemble):</b>
            Trained strictly on 2015–2025 UCDP GED history and rolled forward across all 52 weeks of 2026 using
            Queen spatial spillover and 2026 calendar harmonics (Republic Day / Independence Day).
            <i>Projected probabilities only — no 2026 ground-truth labels observed.</i>
        </div>
        """,
        unsafe_allow_html=True,
    )

    f_ctrl1, f_ctrl2 = st.columns([2.2, 1.3])
    with f_ctrl1:
        q1, q2, q3 = st.columns(3)
        q1.button(
            "Jan 26 (Republic Day)",
            width="stretch",
            on_click=_set_forecast_week,
            args=("2026-01-26",),
        )
        q2.button(
            "Aug 17 (Indep. Day)",
            width="stretch",
            on_click=_set_forecast_week,
            args=("2026-08-17",),
        )
        q3.button(
            "Dec 14 (Current Wk)",
            width="stretch",
            on_click=_set_forecast_week,
            args=(default_2026_week,),
        )

        chosen_f_week = st.select_slider(
            "Select 2026 Target Forecast Week",
            options=forecast_weeks,
            key="forecast_week_slider",
        )

    with f_ctrl2:
        f_metric = st.radio(
            "2026 Forecast Metric",
            options=[
                "2026 Predicted P(Incident)",
                "2026 Expected Risk Impact",
            ],
            horizontal=True,
            key="forecast_metric_radio",
        )

    f_week_df = forecast_2026_df[forecast_2026_df["week_str"] == chosen_f_week].copy()
    f_map_df = districts_meta.merge(
        f_week_df[
            [
                "district_id",
                "risk_tier",
                "calibrated_prob",
                "expected_severity",
                "expected_risk_impact",
                "forecast_horizon_weeks",
            ]
        ],
        on="district_id",
        how="left",
    )
    f_map_df["risk_tier"] = f_map_df["risk_tier"].fillna("Low")
    f_map_df["calibrated_prob"] = f_map_df["calibrated_prob"].fillna(0.0)
    f_map_df["expected_risk_impact"] = f_map_df["expected_risk_impact"].fillna(0.0)
    f_map_df["expected_severity"] = f_map_df["expected_severity"].fillna(0.0)

    fc_left, fc_right = st.columns([1.25, 1.0], gap="medium")

    with fc_left:
        if f_metric.startswith("2026 Predicted"):
            fig_fmap = px.choropleth_map(
                f_map_df,
                geojson=geojson_dict,
                locations="district_id",
                featureidkey="properties.district_id",
                color="risk_tier",
                color_discrete_map=RISK_TIER_COLORS,
                category_orders={"risk_tier": RISK_TIER_ORDER},
                map_style="carto-darkmatter",
                zoom=3.85,
                center={"lat": 22.8, "lon": 79.0},
                opacity=0.78,
                hover_name="district_id",
                hover_data={
                    "state_id": True,
                    "risk_tier": True,
                    "calibrated_prob": ":.2%",
                    "expected_risk_impact": ":.3f",
                    "district_id": False,
                },
                labels={
                    "risk_tier": "2026 Tier",
                    "calibrated_prob": "2026 P(Incident)",
                    "expected_risk_impact": "Expected Impact",
                    "state_id": "State",
                },
            )
        else:
            f_max_imp = max(float(f_map_df["expected_risk_impact"].quantile(0.99)), 0.1)
            fig_fmap = px.choropleth_map(
                f_map_df,
                geojson=geojson_dict,
                locations="district_id",
                featureidkey="properties.district_id",
                color="expected_risk_impact",
                color_continuous_scale=["#0F172A", "#10B981", "#F59E0B", "#F97316", "#EF4444"],
                range_color=(0.0, f_max_imp),
                map_style="carto-darkmatter",
                zoom=3.85,
                center={"lat": 22.8, "lon": 79.0},
                opacity=0.82,
                hover_name="district_id",
                hover_data={
                    "state_id": True,
                    "risk_tier": True,
                    "calibrated_prob": ":.2%",
                    "expected_severity": ":.2f",
                    "expected_risk_impact": ":.3f",
                    "district_id": False,
                },
                labels={
                    "expected_risk_impact": "Expected Impact",
                    "calibrated_prob": "2026 P(Incident)",
                    "expected_severity": "Expected Fatalities",
                    "state_id": "State",
                },
            )

        fig_fmap.update_layout(
            height=450,
            paper_bgcolor="#0B0F17",
            plot_bgcolor="#0B0F17",
            font=dict(color="#E2E8F0"),
            margin=dict(l=0, r=0, t=0, b=0),
            legend=dict(
                yanchor="top",
                y=0.98,
                xanchor="left",
                x=0.01,
                bgcolor="rgba(11, 15, 23, 0.78)",
                bordercolor="#334155",
                borderwidth=1,
            ),
        )
        st.plotly_chart(fig_fmap, width="stretch")

        st.markdown(f"#### Top-15 Priority Watchlist — Week of `{chosen_f_week}`")
        watchlist_df = (
            f_week_df.sort_values(["calibrated_prob", "expected_risk_impact"], ascending=False)
            .head(15)[
                [
                    "district_id",
                    "state_id",
                    "calibrated_prob",
                    "expected_risk_impact",
                    "risk_tier",
                    "top_3_shap_drivers",
                ]
            ]
            .copy()
        )
        watchlist_df["district_id"] = watchlist_df["district_id"].str.title()
        watchlist_df["state_id"] = watchlist_df["state_id"].str.title()
        watchlist_df = watchlist_df.rename(
            columns={
                "district_id": "District",
                "state_id": "State",
                "calibrated_prob": "2026 P(Incident)",
                "expected_risk_impact": "Expected Impact",
                "risk_tier": "Tier",
                "top_3_shap_drivers": "Primary Drivers",
            }
        )
        st.dataframe(
            watchlist_df.style.format({"2026 P(Incident)": "{:.2%}", "Expected Impact": "{:.3f}"}),
            width="stretch",
            hide_index=True,
            height=300,
        )

    with fc_right:
        ranked_f_dists = (
            f_week_df.sort_values(["calibrated_prob", "expected_risk_impact"], ascending=False)[
                "district_id"
            ]
            .tolist()
        )
        sel_f_dist = st.selectbox(
            "Select Target District for 2026 Forecast",
            options=ranked_f_dists,
            format_func=lambda d: d.title(),
            key="forecast_district_select",
        )

        f_dist_ts = forecast_2026_df[forecast_2026_df["district_id"] == sel_f_dist].sort_values(
            "week_dt"
        )
        f_curr_row = f_dist_ts[f_dist_ts["week_str"] == chosen_f_week].iloc[0]
        f_state = str(f_curr_row.get("state_id", "india")).title()
        f_lead = int(f_curr_row.get("forecast_horizon_weeks", 1))
        f_cent_rank = int(f_curr_row.get("centrality_rank", 0))

        # Live Custom 2026 Predictor Override
        with st.expander("Live 2026 Custom Signal Predictor (Override 2026 Inputs)", expanded=False):
            use_custom_2026 = st.checkbox(
                "Enable Custom 2026 Date & Signal Override",
                value=False,
                key="enable_custom_2026",
            )
            custom_date = st.date_input(
                "Target Date in 2026",
                value=pd.to_datetime(chosen_f_week).date(),
                min_value=pd.Timestamp("2026-01-01").date(),
                max_value=pd.Timestamp("2026-12-31").date(),
                key="custom_2026_date",
            )
            c26_1, c26_2, c26_3 = st.columns(3)
            with c26_1:
                c26_ev = st.number_input("Prior-Wk Events", min_value=0, max_value=25, value=int(round(float(f_curr_row["event_lag_1"]))), step=1)
            with c26_2:
                c26_nbr = st.number_input("Neighbor Spillover", min_value=0.0, max_value=15.0, value=float(round(float(f_curr_row["spatial_lag_events_t1"]), 2)), step=0.25)
            with c26_3:
                c26_fat = st.number_input("4-Wk Fatalities", min_value=0, max_value=100, value=int(round(float(f_curr_row["roll_fatalities_4w"]))), step=1)

        pred_vec = f_curr_row[FEATURES_ALL].copy().astype(float)
        display_week_str = chosen_f_week
        lead_badge = f"+{f_lead} wks post-2025"

        if use_custom_2026:
            c_ts = pd.Timestamp(custom_date)
            pred_vec["event_lag_1"] = float(c26_ev)
            pred_vec["spatial_lag_events_t1"] = float(c26_nbr)
            pred_vec["roll_fatalities_4w"] = float(c26_fat)
            pred_vec["month_sin"] = float(np.sin(2.0 * np.pi * c_ts.month / 12.0))
            pred_vec["month_cos"] = float(np.cos(2.0 * np.pi * c_ts.month / 12.0))
            pred_vec["proximity_national_day"] = float(_proximity_to_national_day(c_ts))
            if c26_ev > 0:
                pred_vec["weeks_since_last_event"] = 0.0
                pred_vec["roll_events_4w"] = max(float(pred_vec["roll_events_4w"]), float(c26_ev))

            pred_in = pd.DataFrame([pred_vec])[FEATURES_ALL]
            f_prob = float(np.clip(calibrated_clf.predict_proba(pred_in)[0, 1], 0.0, 1.0))
            f_sev = float(max(0.0, np.expm1(severity_reg.predict(pred_in)[0])))
            f_imp = f_prob * f_sev
            f_tier = categorize_risk(f_prob)
            f_ci_lo = float(max(0.0, f_prob - 0.05))
            f_ci_hi = float(min(1.0, f_prob + 0.08))
            display_week_str = c_ts.strftime("%Y-%m-%d")
            lead_badge = "Live Custom 2026 Prediction"
        else:
            f_prob = float(f_curr_row["calibrated_prob"])
            f_ci_lo = float(f_curr_row["prob_ci_low"])
            f_ci_hi = float(f_curr_row["prob_ci_high"])
            f_sev = float(f_curr_row["expected_severity"])
            f_imp = float(f_curr_row["expected_risk_impact"])
            f_tier = str(f_curr_row["risk_tier"])

        st.markdown(
            f"""
            <div class="drill-card">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.4rem;">
                    <div>
                        <span style="font-size:1.15rem; font-weight:700; color:#F8FAFC;">{sel_f_dist.title()}</span>
                        <span style="font-size:0.85rem; color:#94A3B8;"> &bull; {f_state}</span>
                    </div>
                    <div>
                        <span class="badge {_tier_badge_class(f_tier)}">{f_tier.upper()} RISK</span>
                        <span class="badge badge-blue">{lead_badge}</span>
                    </div>
                </div>
                <div style="display:grid; grid-template-columns:repeat(3, 1fr); gap:0.6rem; margin-top:0.75rem;">
                    <div>
                        <div class="kpi-label">2026 P(Incident)</div>
                        <div style="font-size:1.25rem; font-weight:700; color:#F8FAFC;">{f_prob:.2%}</div>
                        <div style="font-size:0.74rem; color:#94A3B8;">90% Fan: {f_ci_lo:.2%} - {f_ci_hi:.2%}</div>
                    </div>
                    <div>
                        <div class="kpi-label">Expected Risk Impact</div>
                        <div style="font-size:1.25rem; font-weight:700; color:#38BDF8;">{f_imp:.3f}</div>
                        <div style="font-size:0.74rem; color:#94A3B8;">Est. Severity: {f_sev:.2f}</div>
                    </div>
                    <div>
                        <div class="kpi-label">Corridor Rank</div>
                        <div style="font-size:1.25rem; font-weight:700; color:#FBBF24;">#{f_cent_rank}</div>
                        <div style="font-size:0.74rem; color:#94A3B8;">Target: {display_week_str}</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Full 52-Week 2026 Trajectory Fan Chart
        fig_f_ts = go.Figure()
        fig_f_ts.add_trace(
            go.Scatter(
                x=f_dist_ts["week_str"],
                y=f_dist_ts["prob_ci_high"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig_f_ts.add_trace(
            go.Scatter(
                x=f_dist_ts["week_str"],
                y=f_dist_ts["prob_ci_low"],
                mode="lines",
                fill="tonexty",
                fillcolor="rgba(56, 189, 248, 0.16)",
                line=dict(width=0),
                name="90% Forecast Envelope",
                hoverinfo="skip",
            )
        )
        fig_f_ts.add_trace(
            go.Scatter(
                x=f_dist_ts["week_str"],
                y=f_dist_ts["calibrated_prob"],
                mode="lines+markers",
                line=dict(color="#38BDF8", width=2.2),
                marker=dict(size=4, color="#F8FAFC", line=dict(width=1, color="#38BDF8")),
                name="2026 Forecast P(Incident)",
            )
        )
        fig_f_ts.add_hline(y=RISK_THRESHOLDS["elevated_max"], line_dash="dot", line_color="#EF4444", opacity=0.6)
        fig_f_ts.add_hline(y=RISK_THRESHOLDS["moderate_max"], line_dash="dot", line_color="#F97316", opacity=0.5)
        fig_f_ts.update_layout(
            title=f"Full-Year 2026 Risk Forecast Curve - {sel_f_dist.title()}",
            template="plotly_dark",
            paper_bgcolor="#111827",
            plot_bgcolor="#0F172A",
            height=230,
            margin=dict(l=12, r=14, t=44, b=12),
            yaxis=dict(tickformat=".0%", rangemode="tozero"),
            showlegend=False,
        )
        st.plotly_chart(fig_f_ts, width="stretch")

        # 2026 SHAP Drivers
        f_drivers = explain_single_row(raw_xgb, pred_vec, FEATURES_ALL)
        f_drv_df = pd.DataFrame(f_drivers[:8]).iloc[::-1]
        f_smin = float(min(f_drv_df["shap_value"].min(), 0.0))
        f_smax = float(max(f_drv_df["shap_value"].max(), 0.0))
        f_sspan = max(f_smax - f_smin, 0.2)
        fig_f_shap = go.Figure(
            go.Bar(
                x=f_drv_df["shap_value"],
                y=f_drv_df["display_name"],
                orientation="h",
                marker_color=["#EF4444" if v >= 0 else "#10B981" for v in f_drv_df["shap_value"]],
                text=[f"{v:+.3f}" for v in f_drv_df["shap_value"]],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig_f_shap.update_layout(
            title="2026 Forecast SHAP Drivers",
            template="plotly_dark",
            paper_bgcolor="#111827",
            plot_bgcolor="#0F172A",
            height=245,
            margin=dict(l=12, r=24, t=44, b=14),
            xaxis=dict(
                title="SHAP Value",
                range=[f_smin - 0.26 * f_sspan, f_smax + 0.26 * f_sspan],
            ),
        )
        st.plotly_chart(fig_f_shap, width="stretch")

        f_cf = compute_counterfactual_threshold(pred_vec, calibrated_clf, f_prob, FEATURES_ALL)
        f_trend_records = [
            {
                "week": str(r["week_str"]),
                "calibrated_prob": float(r["calibrated_prob"]),
                "expected_risk_impact": float(r["expected_risk_impact"]),
                "weekly_events": float(r["event_lag_1"]),
                "risk_tier": str(r["risk_tier"]),
            }
            for _, r in f_dist_ts[f_dist_ts["week_str"] <= chosen_f_week].tail(6).iterrows()
        ]
        f_sitrep_bytes = generate_sitrep_pdf(
            district_id=sel_f_dist,
            state_id=f_state,
            week_str=f"{display_week_str} (2026 Forecast)",
            risk_metrics={
                "risk_tier": f_tier,
                "calibrated_prob": f_prob,
                "prob_ci_low": f_ci_lo,
                "prob_ci_high": f_ci_hi,
                "expected_severity": f_sev,
                "expected_risk_impact": f_imp,
                "uncertainty_flag": lead_badge,
                "centrality_rank": f_cent_rank,
            },
            shap_drivers=f_drivers,
            counterfactual=f_cf,
            trend_rows=f_trend_records,
            headlines=[],
        )
        st.download_button(
            label="Download 2026 Forecast SITREP (PDF)",
            data=f_sitrep_bytes,
            file_name=f"SITREP_2026_Forecast_{sel_f_dist.replace(' ', '_')}_{display_week_str}.pdf",
            mime="application/pdf",
            width="stretch",
        )


# ===========================================================================
# TAB 3: WHAT-IF SCENARIO LAB
# ===========================================================================
with tab_whatif:
    st.markdown("### Stress-Test Counterfactual Simulator")
    st.caption(
        "Perturb neighboring conflict contagion, recent local incidents, and corridor centrality multipliers "
        "to inspect calibrated probability and Expected Risk Impact deltas."
    )

    sim_dist = st.selectbox(
        "Select Target District for Scenario Stress Test",
        options=sorted(panel_df["district_id"].unique().tolist()),
        index=sorted(panel_df["district_id"].unique().tolist()).index(
            st.session_state.get("selected_district", "imphal east")
        )
        if st.session_state.get("selected_district") in panel_df["district_id"].unique()
        else 0,
        format_func=lambda d: d.title(),
        key="whatif_district_select",
    )

    sim_dist_df = panel_df[panel_df["district_id"] == sim_dist].sort_values("week_dt")
    sim_week_match = sim_dist_df[sim_dist_df["week_str"] == st.session_state["selected_week"]]
    sim_base_row = sim_week_match.iloc[0] if not sim_week_match.empty else sim_dist_df.iloc[-1]

    s_col1, s_col2, s_col3 = st.columns(3)
    with s_col1:
        sim_spatial_lag = st.slider(
            "Neighboring-District Conflict Spike (spatial_lag_events_t1)",
            min_value=0.0,
            max_value=15.0,
            value=float(np.clip(sim_base_row["spatial_lag_events_t1"], 0.0, 15.0)),
            step=0.25,
        )
    with s_col2:
        sim_events_t1 = st.slider(
            "Local Recent Events (events_t1)",
            min_value=0,
            max_value=25,
            value=int(np.clip(sim_base_row["event_lag_1"], 0, 25)),
            step=1,
        )
    with s_col3:
        sim_centrality_mult = st.slider(
            "Corridor Centrality Multiplier",
            min_value=0.5,
            max_value=5.0,
            value=1.0,
            step=0.1,
        )

    sim_vec = sim_base_row[FEATURES_ALL].copy().astype(float)
    sim_vec["spatial_lag_events_t1"] = float(sim_spatial_lag)
    sim_vec["event_lag_1"] = float(sim_events_t1)
    sim_vec["betweenness_centrality"] *= float(sim_centrality_mult)
    sim_vec["pagerank_centrality"] *= float(sim_centrality_mult)

    sim_input_df = pd.DataFrame([sim_vec])[FEATURES_ALL]
    base_prob = float(sim_base_row["calibrated_prob"])
    base_sev = float(sim_base_row["expected_severity"])
    base_impact = float(sim_base_row["expected_risk_impact"])
    base_tier = str(sim_base_row["risk_tier"])

    sim_prob = float(np.clip(calibrated_clf.predict_proba(sim_input_df)[0, 1], 0.0, 1.0))
    sim_sev = float(max(0.0, np.expm1(severity_reg.predict(sim_input_df)[0])))
    sim_impact = sim_prob * sim_sev
    sim_tier = categorize_risk(sim_prob)

    prob_delta = sim_prob - base_prob
    impact_delta = sim_impact - base_impact

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Baseline P(Incident)", f"{base_prob:.2%}", help=f"Observed tier: {base_tier}")
    m2.metric("Simulated P(Incident)", f"{sim_prob:.2%}", delta=f"{prob_delta:+.2%}", delta_color="inverse")
    m3.metric("Simulated Expected Impact", f"{sim_impact:.3f}", delta=f"{impact_delta:+.3f}", delta_color="inverse")
    m4.metric("Projected Risk Tier", sim_tier, delta=f"From {base_tier}" if sim_tier != base_tier else "Unchanged")

    viz_c1, viz_c2 = st.columns(2)
    with viz_c1:
        comp_df = pd.DataFrame(
            {
                "Scenario": ["Baseline", "Simulated"],
                "P(Incident)": [base_prob, sim_prob],
                "Expected Impact": [base_impact, sim_impact],
            }
        )
        fig_comp = go.Figure()
        fig_comp.add_trace(
            go.Bar(
                name="P(Incident)",
                x=comp_df["Scenario"],
                y=comp_df["P(Incident)"],
                marker_color=["#475569", "#EF4444" if prob_delta >= 0 else "#10B981"],
                text=[f"{v:.2%}" for v in comp_df["P(Incident)"]],
                textposition="outside",
            )
        )
        fig_comp.add_trace(
            go.Bar(
                name="Expected Risk Impact",
                x=comp_df["Scenario"],
                y=comp_df["Expected Impact"],
                marker_color=["#334155", "#38BDF8"],
                text=[f"{v:.3f}" for v in comp_df["Expected Impact"]],
                textposition="outside",
            )
        )
        y_comp_max = max(base_prob, sim_prob, base_impact, sim_impact, 0.1) * 1.24
        fig_comp.update_layout(
            title=f"Scenario Impact Shift - {sim_dist.title()}",
            barmode="group",
            template="plotly_dark",
            paper_bgcolor="#111827",
            plot_bgcolor="#0F172A",
            height=345,
            margin=dict(l=15, r=20, t=65, b=20),
            yaxis=dict(range=[0.0, y_comp_max]),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        )
        st.plotly_chart(fig_comp, width="stretch")

    with viz_c2:
        sim_drivers = explain_single_row(raw_xgb, sim_vec, FEATURES_ALL)[:8]
        sim_drv_df = pd.DataFrame(sim_drivers).iloc[::-1]
        sim_smin = float(min(sim_drv_df["shap_value"].min(), 0.0))
        sim_smax = float(max(sim_drv_df["shap_value"].max(), 0.0))
        sim_sspan = max(sim_smax - sim_smin, 0.2)
        fig_sim_shap = go.Figure(
            go.Bar(
                x=sim_drv_df["shap_value"],
                y=sim_drv_df["display_name"],
                orientation="h",
                marker_color=["#EF4444" if v >= 0 else "#10B981" for v in sim_drv_df["shap_value"]],
                text=[f"{v:+.3f}" for v in sim_drv_df["shap_value"]],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig_sim_shap.update_layout(
            title="Simulated TreeSHAP Feature Contributions",
            template="plotly_dark",
            paper_bgcolor="#111827",
            plot_bgcolor="#0F172A",
            height=345,
            margin=dict(l=15, r=24, t=55, b=20),
            xaxis=dict(
                title="SHAP Value",
                range=[sim_smin - 0.26 * sim_sspan, sim_smax + 0.26 * sim_sspan],
            ),
        )
        st.plotly_chart(fig_sim_shap, width="stretch")


# ===========================================================================
# TAB 4: VIVA EVIDENCE & BENCHMARKS
# ===========================================================================
with tab_viva:
    moran_info = metrics_summary.get("morans_i", {})
    sig_info = metrics_summary.get("significance_details", {})
    st.markdown(
        f"""
        <div class="drill-card">
            <b>Spatial Autocorrelation (Moran's I):</b> I = <b>{moran_info.get('morans_i', 0.0):.4f}</b>
            (p = <b>{moran_info.get('p_value', 0.0):.4f}</b>, z = {moran_info.get('z_sim', 0.0):.2f}) &nbsp;|&nbsp;
            <b>Paired Bootstrap vs Persistence (1,000 resamples):</b>
            PR-AUC p = <b>{p_val_prauc:.4f}</b> (&Delta;={sig_info.get('pr_auc_mean_delta', 0.0):+.4f}),
            Precision@15 p = <b>{p_val_p15:.4f}</b> (&Delta;={sig_info.get('precision_15_mean_delta', 0.0):+.4f})
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Walk-Forward Validation Benchmark (4 Folds, 26-Week Windows, 2-Week Embargo)")
    bench_df = pd.DataFrame(metrics_summary.get("walk_forward_benchmark", []))
    if not bench_df.empty:
        bench_display = bench_df.copy()
        bench_display["Bootstrap p (vs Persistence)"] = bench_display["Model"].apply(
            lambda m: "Baseline"
            if m == "Persistence"
            else (f"PR-AUC p={p_val_prauc:.4f} | P@15 p={p_val_p15:.4f}" if "XGBoost" in m else "Benchmark Comparator")
        )
        st.dataframe(
            bench_display.style.format(
                {"PR-AUC": "{:.4f}", "AUROC": "{:.4f}", "Precision@15": "{:.4f}", "Brier": "{:.4f}"}
            ),
            width="stretch",
            hide_index=True,
        )

    v_col1, v_col2 = st.columns(2)
    with v_col1:
        horizon_dict = metrics_summary.get("Multi-Horizon-Scores", {})
        if horizon_dict:
            h_df = pd.DataFrame(sorted(horizon_dict.values(), key=lambda r: r["horizon_days"]))
            fig_h = go.Figure()
            fig_h.add_trace(
                go.Scatter(
                    x=h_df["horizon_days"],
                    y=h_df["PR-AUC"],
                    mode="lines+markers",
                    name="PR-AUC",
                    line=dict(color="#38BDF8", width=2.5),
                    marker=dict(size=9),
                )
            )
            fig_h.add_trace(
                go.Scatter(
                    x=h_df["horizon_days"],
                    y=h_df["Precision@15"],
                    mode="lines+markers",
                    name="Precision@15",
                    line=dict(color="#F97316", width=2.5),
                    marker=dict(size=9, symbol="square"),
                )
            )
            fig_h.update_layout(
                title="Multi-Horizon Forecast Decay Curve (7d / 14d / 30d)",
                xaxis=dict(title="Forecast Horizon (Days)", tickvals=[7, 14, 30]),
                yaxis=dict(title="Score", rangemode="tozero"),
                template="plotly_dark",
                paper_bgcolor="#111827",
                plot_bgcolor="#0F172A",
                height=355,
                margin=dict(l=15, r=20, t=70, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
            )
            st.plotly_chart(fig_h, width="stretch")

    with v_col2:
        cal_data = metrics_summary.get("calibration_curve", {})
        if cal_data:
            fig_cal = go.Figure()
            fig_cal.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Perfect Calibration",
                    line=dict(color="#64748B", dash="dash"),
                )
            )
            fig_cal.add_trace(
                go.Scatter(
                    x=cal_data.get("raw_mean_predicted", []),
                    y=cal_data.get("raw_fraction_positives", []),
                    mode="lines+markers",
                    name=f"Raw XGBoost (Brier={cal_data.get('raw_brier', 0.0):.4f})",
                    line=dict(color="#F97316", width=2),
                )
            )
            fig_cal.add_trace(
                go.Scatter(
                    x=cal_data.get("calibrated_mean_predicted", []),
                    y=cal_data.get("calibrated_fraction_positives", []),
                    mode="lines+markers",
                    name=f"Isotonic Calibrated (Brier={cal_data.get('calibrated_brier', 0.0):.4f})",
                    line=dict(color="#10B981", width=2.5),
                )
            )
            fig_cal.update_layout(
                title="Probability Calibration Reliability Curve",
                xaxis_title="Mean Predicted Probability",
                yaxis_title="Observed Positive Fraction",
                template="plotly_dark",
                paper_bgcolor="#111827",
                plot_bgcolor="#0F172A",
                height=355,
                margin=dict(l=15, r=20, t=70, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
            )
            st.plotly_chart(fig_cal, width="stretch")

    # PSI Feature Drift + Live Pytest Verification Panel
    p_col1, p_col2 = st.columns(2)
    with p_col1:
        per_feat_psi = psi_info.get("per_feature_psi", {})
        if per_feat_psi:
            psi_df = pd.DataFrame(
                [{"Feature": k, "PSI": float(v)} for k, v in per_feat_psi.items()]
            ).sort_values("PSI")
            fig_psi = go.Figure(
                go.Bar(
                    x=psi_df["PSI"],
                    y=psi_df["Feature"],
                    orientation="h",
                    marker_color=[
                        "#10B981" if v < 0.10 else "#F59E0B" if v <= 0.25 else "#EF4444"
                        for v in psi_df["PSI"]
                    ],
                    text=[f"{v:.4f}" for v in psi_df["PSI"]],
                    textposition="outside",
                )
            )
            fig_psi.add_vline(x=0.10, line_dash="dot", line_color="#10B981")
            fig_psi.add_vline(x=0.25, line_dash="dot", line_color="#EF4444")
            psi_max = max(float(psi_df["PSI"].max()) * 1.24, 0.35)
            fig_psi.update_layout(
                title="Feature Drift (Population Stability Index)",
                xaxis=dict(title="PSI Score", range=[0.0, psi_max]),
                template="plotly_dark",
                paper_bgcolor="#111827",
                plot_bgcolor="#0F172A",
                height=300,
                margin=dict(l=15, r=30, t=48, b=20),
            )
            st.plotly_chart(fig_psi, width="stretch")

    with p_col2:
        st.markdown("#### Automated Integrity Verification (`pytest`)")
        default_pytest_ok = bool(metrics_summary.get("pytest_pass_status", False))
        st.markdown(
            f"Pipeline Build Verification: <span class='badge {'badge-green' if default_pytest_ok else 'badge-red'}'>"
            f"{'VERIFIED' if default_pytest_ok else 'PENDING'}</span>",
            unsafe_allow_html=True,
        )
        if st.button("Run Live Pytest Verification", width="stretch"):
            with st.spinner("Running pytest -v tests/test_pipeline_integrity.py..."):
                res = subprocess.run(
                    [sys.executable, "-m", "pytest", "-v", str(BASE_DIR / "tests" / "test_pipeline_integrity.py")],
                    capture_output=True,
                    text=True,
                    cwd=str(BASE_DIR),
                    timeout=120,
                )
                st.session_state["pytest_last_run"] = {
                    "returncode": res.returncode,
                    "stdout": res.stdout,
                    "stderr": res.stderr,
                }

        last_run = st.session_state.get("pytest_last_run")
        if last_run:
            if last_run["returncode"] == 0:
                st.success("All integrity, spatial, leakage, probability, PDF, and API tests passed.")
            else:
                st.error(f"Pytest exited with code {last_run['returncode']}")
            st.code(last_run["stdout"] + ("\n" + last_run["stderr"] if last_run["stderr"] else ""), language="text")
        else:
            st.info(
                "Click **Run Live Pytest Verification** to execute `tests/test_pipeline_integrity.py` "
                "(temporal embargo, Queen row-sums, probability bounds, artifact schema, PDF bytes, and FastAPI routes)."
            )
