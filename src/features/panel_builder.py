"""District x ISO-Week panel construction and leakage-free temporal feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point

from src.config import FEATURES_TEMPORAL, HORIZONS_WEEKS, PANEL_START_DATE


def spatial_join_events(
    india_events: pd.DataFrame,
    districts_gdf: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Spatially join point conflict records to Indian district polygons."""
    geometry_points = [
        Point(xy) for xy in zip(india_events["longitude"], india_events["latitude"])
    ]
    events_gdf = gpd.GeoDataFrame(india_events, geometry=geometry_points, crs="EPSG:4326")
    joined = gpd.sjoin(
        events_gdf,
        districts_gdf[["district_id", "state_id", "geometry"]],
        how="left",
        predicate="intersects",
    )
    return joined.dropna(subset=["district_id"]).copy()


def _weeks_since_last_series(shifted_events: pd.Series) -> pd.Series:
    """Compute weeks elapsed since the previous non-zero conflict event within one district."""
    out = []
    # Initialize at 999 days (~142.7 weeks) matching notebook baseline convention
    counter_days = 999
    for val in shifted_events:
        if pd.notna(val) and val > 0:
            counter_days = 0
        else:
            counter_days += 7
        out.append(counter_days / 7.0)
    return pd.Series(out, index=shifted_events.index, dtype=float)


def _proximity_to_national_day(date_val: pd.Timestamp) -> int:
    """Minimum distance in days to Republic Day (Jan 26) or Independence Day (Aug 15)."""
    year = date_val.year
    candidates = [
        pd.Timestamp(f"{year}-01-26"),
        pd.Timestamp(f"{year}-08-15"),
        pd.Timestamp(f"{year + 1}-01-26"),
        pd.Timestamp(f"{year - 1}-08-15"),
    ]
    return int(min(abs((date_val - d).days) for d in candidates))


def build_district_week_panel(
    joined_events: gpd.GeoDataFrame,
    districts_gdf: gpd.GeoDataFrame,
    start_date: str = PANEL_START_DATE,
) -> pd.DataFrame:
    """Construct balanced District x ISO-Week grid with weekly event & fatality counts."""
    events = joined_events.copy()
    events["date_start"] = pd.to_datetime(events["date_start"])
    events["year_week"] = events["date_start"].dt.to_period("W").dt.start_time

    max_week = events["year_week"].max()
    all_weeks = pd.date_range(start=start_date, end=max_week, freq="W-MON")
    all_districts = districts_gdf["district_id"].unique()

    index_grid = pd.MultiIndex.from_product(
        [all_districts, all_weeks], names=["district_id", "week"]
    )
    panel_df = pd.DataFrame(index=index_grid).reset_index()

    weekly_agg = (
        events.groupby(["district_id", "year_week"])
        .agg(
            weekly_events=("id", "count"),
            weekly_fatalities=("best", "sum"),
        )
        .reset_index()
        .rename(columns={"year_week": "week"})
    )

    panel_df = panel_df.merge(weekly_agg, on=["district_id", "week"], how="left")
    panel_df[["weekly_events", "weekly_fatalities"]] = panel_df[
        ["weekly_events", "weekly_fatalities"]
    ].fillna(0.0)

    # Attach standardized state_id per district
    state_map = districts_gdf.set_index("district_id")["state_id"].to_dict()
    panel_df["state_id"] = panel_df["district_id"].map(state_map).fillna("unknown")

    panel_df = panel_df.sort_values(["district_id", "week"]).reset_index(drop=True)
    return panel_df


def engineer_temporal_features(panel_df: pd.DataFrame) -> pd.DataFrame:
    """Add strictly past-only temporal lag, rolling, cyclical calendar, and multi-horizon targets."""
    df = panel_df.sort_values(["district_id", "week"]).reset_index(drop=True).copy()
    grp = df.groupby("district_id", group_keys=False)

    # Strictly past event & fatality lags (per-district rolling prevents cross-district leakage)
    df["event_lag_1"] = grp["weekly_events"].shift(1)
    df["event_lag_2"] = grp["weekly_events"].shift(2)
    df["event_lag_4"] = grp["weekly_events"].shift(4)

    df["roll_events_4w"] = grp["weekly_events"].transform(
        lambda s: s.shift(1).rolling(4, min_periods=1).sum()
    )
    df["roll_events_12w"] = grp["weekly_events"].transform(
        lambda s: s.shift(1).rolling(12, min_periods=1).sum()
    )
    df["roll_events_52w"] = grp["weekly_events"].transform(
        lambda s: s.shift(1).rolling(52, min_periods=1).sum()
    )
    df["roll_fatalities_4w"] = grp["weekly_fatalities"].transform(
        lambda s: s.shift(1).rolling(4, min_periods=1).sum()
    )

    df["weeks_since_last_event"] = grp["weekly_events"].transform(
        lambda s: _weeks_since_last_series(s.shift(1))
    )

    # Cyclical seasonality & national event proximity
    month = df["week"].dt.month
    df["month"] = month
    df["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    df["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)
    unique_weeks = pd.Series(df["week"].unique())
    prox_map = {w: _proximity_to_national_day(pd.Timestamp(w)) for w in unique_weeks}
    df["proximity_national_day"] = df["week"].map(prox_map)

    # Fill NaNs on engineered temporal feature columns only
    df[FEATURES_TEMPORAL] = df[FEATURES_TEMPORAL].fillna(0.0)

    # Lead targets (preserve NaN at horizon boundary so unlabeled tail rows are excluded from training)
    next_1w = grp["weekly_events"].shift(-1)
    df["target"] = np.where(next_1w.isna(), np.nan, (next_1w >= 1).astype(float))
    for h in HORIZONS_WEEKS:
        shifted = grp["weekly_events"].shift(-h)
        df[f"target_{h}w"] = np.where(shifted.isna(), np.nan, (shifted >= 1).astype(float))

    return df
