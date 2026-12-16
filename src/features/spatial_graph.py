"""Spatial contiguity weights (libpysal Queen), spatial lags, Moran's I, and NetworkX graph features."""

from __future__ import annotations

from typing import Dict, Tuple

import esda
import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from libpysal.weights import Queen


def build_queen_weights(districts_gdf: gpd.GeoDataFrame) -> Queen:
    """Build row-standardized Queen contiguity spatial weights indexed by district_id."""
    ids = districts_gdf["district_id"].tolist()
    w_queen = Queen.from_dataframe(districts_gdf, ids=ids, use_index=False)
    w_queen.transform = "R"
    return w_queen


def compute_morans_i(panel_df: pd.DataFrame, w_queen: Queen) -> Dict[str, float]:
    """Compute Global Moran's I spatial autocorrelation over cumulative district events."""
    total_events = panel_df.groupby("district_id")["weekly_events"].sum().to_dict()
    ordered_counts = np.array(
        [float(total_events.get(d, 0.0)) for d in w_queen.id_order], dtype=float
    )
    moran = esda.moran.Moran(ordered_counts, w_queen, permutations=999)
    return {
        "morans_i": float(moran.I),
        "p_value": float(moran.p_sim),
        "z_sim": float(moran.z_sim),
    }


def compute_spatial_lags(panel_df: pd.DataFrame, w_queen: Queen) -> pd.DataFrame:
    """Compute row-standardized Queen spatial lag features vectorized over all weeks."""
    df = panel_df.copy()
    ordered_ids = list(w_queen.id_order)
    w_sparse = w_queen.sparse  # (n_districts, n_districts) row-standardized

    pivot_t1 = (
        df.pivot(index="week", columns="district_id", values="event_lag_1")
        .reindex(columns=ordered_ids)
        .fillna(0.0)
    )
    pivot_4w = (
        df.pivot(index="week", columns="district_id", values="roll_events_4w")
        .reindex(columns=ordered_ids)
        .fillna(0.0)
    )

    lag_t1_mat = pivot_t1.to_numpy(dtype=float) @ w_sparse.T
    lag_4w_mat = pivot_4w.to_numpy(dtype=float) @ w_sparse.T

    lag_t1_df = (
        pd.DataFrame(lag_t1_mat, index=pivot_t1.index, columns=ordered_ids)
        .stack()
        .rename("spatial_lag_events_t1")
    )
    lag_4w_df = (
        pd.DataFrame(lag_4w_mat, index=pivot_4w.index, columns=ordered_ids)
        .stack()
        .rename("spatial_lag_events_4w")
    )
    lag_merged = pd.concat([lag_t1_df, lag_4w_df], axis=1).reset_index()
    lag_merged = lag_merged.rename(columns={"level_1": "district_id"})

    df = df.drop(
        columns=[c for c in ("spatial_lag_events_t1", "spatial_lag_events_4w") if c in df.columns]
    )
    df = df.merge(lag_merged, on=["week", "district_id"], how="left")
    df[["spatial_lag_events_t1", "spatial_lag_events_4w"]] = df[
        ["spatial_lag_events_t1", "spatial_lag_events_4w"]
    ].fillna(0.0)
    return df.sort_values(["district_id", "week"]).reset_index(drop=True)


def compute_graph_centralities(
    districts_gdf: gpd.GeoDataFrame,
    w_queen: Queen,
    hist_conflict: Dict[str, float],
) -> Tuple[pd.DataFrame, nx.Graph]:
    """Compute Betweenness Centrality and Conflict-Weighted PageRank on the district graph."""
    districts_list = districts_gdf["district_id"].tolist()
    graph = nx.Graph()
    for dist in districts_list:
        graph.add_node(dist)

    for dist in districts_list:
        for nbr in w_queen.neighbors.get(dist, []):
            weight = float(hist_conflict.get(dist, 0.0) + hist_conflict.get(nbr, 0.0) + 1e-3)
            graph.add_edge(dist, nbr, weight=weight)

    betweenness = nx.betweenness_centrality(graph, normalized=True)
    pagerank = nx.pagerank(graph, weight="weight")

    cent_df = pd.DataFrame(
        {
            "district_id": districts_list,
            "betweenness_centrality": [float(betweenness.get(d, 0.0)) for d in districts_list],
            "pagerank_centrality": [float(pagerank.get(d, 0.0)) for d in districts_list],
        }
    )
    # Composite rank (1 = highest corridor centrality) based on weighted PageRank + Betweenness
    cent_df["centrality_score"] = (
        cent_df["pagerank_centrality"].rank(pct=True) * 0.6
        + cent_df["betweenness_centrality"].rank(pct=True) * 0.4
    )
    cent_df["centrality_rank"] = (
        cent_df["centrality_score"].rank(ascending=False, method="min").astype(int)
    )
    return cent_df, graph


def add_graph_centralities_to_panel(
    panel_df: pd.DataFrame,
    districts_gdf: gpd.GeoDataFrame,
    w_queen: Queen,
    train_end_week: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Attach leakage-free graph centralities computed strictly on training-window conflict sums."""
    history_slice = (
        panel_df[panel_df["week"] <= train_end_week]
        if train_end_week is not None
        else panel_df
    )
    hist_conflict = history_slice.groupby("district_id")["weekly_events"].sum().to_dict()
    cent_df, _ = compute_graph_centralities(districts_gdf, w_queen, hist_conflict)

    cols_to_drop = [
        c
        for c in ("betweenness_centrality", "pagerank_centrality", "centrality_rank", "centrality_score")
        if c in panel_df.columns
    ]
    df = panel_df.drop(columns=cols_to_drop).merge(
        cent_df[
            ["district_id", "betweenness_centrality", "pagerank_centrality", "centrality_rank"]
        ],
        on="district_id",
        how="left",
    )
    df[["betweenness_centrality", "pagerank_centrality"]] = df[
        ["betweenness_centrality", "pagerank_centrality"]
    ].fillna(0.0)
    df["centrality_rank"] = df["centrality_rank"].fillna(len(districts_gdf)).astype(int)
    return df
