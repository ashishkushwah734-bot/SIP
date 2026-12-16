"""Data ingestion fetchers for UCDP GED v26.1, India District GeoJSON, and GDELT DOC 2.0."""

from __future__ import annotations

import logging
import urllib.parse
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import geopandas as gpd
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.config import (
    ARTIFACT_PATHS,
    DATA_RAW_DIR,
    GDELT_DOC_API_URL,
    INDIA_DISTRICTS_URL,
    UCDP_GED_URL,
    UCDP_MIN_YEAR,
)

logger = logging.getLogger(__name__)


def _build_retry_session(total_retries: int = 3, backoff_factor: float = 0.8) -> requests.Session:
    """Create a requests Session configured with exponential backoff retries."""
    retry = Retry(
        total=total_retries,
        read=total_retries,
        connect=total_retries,
        backoff_factor=backoff_factor,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET"]),
    )
    adapter = HTTPAdapter(max_retries=retry)
    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "Mozilla/5.0 (compatible; SIP-EarlyWarning/1.0)"})
    return session


def _download_with_cache(
    url: str,
    dest_path: Path,
    force_refresh: bool = False,
    timeout: tuple[float, float] | float = (15.0, 60.0),
) -> Path:
    """Download a file to dest_path atomically, falling back to cache when offline."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 0 and not force_refresh:
        return dest_path

    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    session = _build_retry_session()
    try:
        with session.get(url, stream=True, timeout=timeout) as resp:
            resp.raise_for_status()
            with open(tmp_path, "wb") as fh:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        fh.write(chunk)
        tmp_path.replace(dest_path)
        return dest_path
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        if dest_path.exists() and dest_path.stat().st_size > 0:
            logger.warning("Download failed (%s); using cached file at %s", exc, dest_path)
            return dest_path
        raise RuntimeError(f"Failed to download {url} and no local cache exists at {dest_path}: {exc}") from exc


def fetch_ucdp_ged(
    raw_dir: Path = DATA_RAW_DIR,
    min_year: int = UCDP_MIN_YEAR,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Fetch and filter UCDP GED v26.1 events for India from min_year onward."""
    zip_path = raw_dir / "ged261-csv.zip"
    extract_dir = raw_dir / "ucdp"
    _download_with_cache(UCDP_GED_URL, zip_path, force_refresh=force_refresh)

    extract_dir.mkdir(parents=True, exist_ok=True)
    csv_candidates = list(extract_dir.glob("*.csv"))
    if not csv_candidates or force_refresh:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        csv_candidates = list(extract_dir.glob("*.csv"))

    if not csv_candidates:
        raise FileNotFoundError(f"No CSV found after extracting {zip_path}")

    ucdp_df = pd.read_csv(csv_candidates[0], low_memory=False)
    india_events = ucdp_df[
        (ucdp_df["country"] == "India") & (ucdp_df["year"] >= min_year)
    ].copy()
    return india_events


def standardize_districts_gdf(districts: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Standardize CRS (EPSG:4326), district_id, and state_id columns on a GeoDataFrame."""
    gdf = districts.copy()
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4326)
    else:
        gdf = gdf.to_crs(epsg=4326)

    if "district_id" not in gdf.columns or "state_id" not in gdf.columns:
        dist_candidates = [
            c for c in gdf.columns if c.lower() in ["district", "dist", "distname", "name_2"]
        ]
        state_candidates = [
            c for c in gdf.columns if c.lower() in ["state", "st_nm", "name_1"]
        ]
        district_col = dist_candidates[0] if dist_candidates else gdf.columns[0]
        state_col = state_candidates[0] if state_candidates else gdf.columns[1]
        gdf["district_id"] = gdf[district_col].astype(str).str.strip().str.lower()
        gdf["state_id"] = gdf[state_col].astype(str).str.strip().str.lower()
    else:
        gdf["district_id"] = gdf["district_id"].astype(str).str.strip().str.lower()
        gdf["state_id"] = gdf["state_id"].astype(str).str.strip().str.lower()

    gdf = (
        gdf.dropna(subset=["district_id", "geometry"])
        .drop_duplicates(subset=["district_id"])
        .reset_index(drop=True)
    )
    return gdf


def fetch_india_geojson(
    raw_dir: Path = DATA_RAW_DIR,
    force_refresh: bool = False,
) -> gpd.GeoDataFrame:
    """Fetch India Admin-2 District boundaries GeoJSON with cached & artifact fallback."""
    raw_geojson = raw_dir / "india_district.geojson"
    fallback_artifact = ARTIFACT_PATHS["india_geojson"]

    try:
        path = _download_with_cache(
            INDIA_DISTRICTS_URL, raw_geojson, force_refresh=force_refresh, timeout=60.0
        )
    except RuntimeError:
        if fallback_artifact.exists():
            logger.warning("Falling back to precomputed GeoJSON at %s", fallback_artifact)
            path = fallback_artifact
        else:
            raise

    districts = gpd.read_file(path)
    return standardize_districts_gdf(districts)


def fetch_gdelt_headlines(
    district_name: str,
    max_records: int = 5,
    timeout: float = 8.0,
    session: Optional[requests.Session] = None,
) -> List[Dict[str, Any]]:
    """Retrieve live GDELT DOC 2.0 headlines for an Indian district with safe fallback."""
    clean_name = district_name.strip()
    safe_query = urllib.parse.quote(f'"{clean_name}" sourcecountry:IN')
    url = (
        f"{GDELT_DOC_API_URL}?query={safe_query}"
        f"&mode=artlist&maxrecords={max_records}&format=json"
    )

    client = session or _build_retry_session(total_retries=2, backoff_factor=0.5)
    try:
        resp = client.get(url, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        articles = payload.get("articles", []) if isinstance(payload, dict) else []
        formatted: List[Dict[str, Any]] = []
        for art in articles[:max_records]:
            title = str(art.get("title") or "").strip()
            art_url = str(art.get("url") or "").strip()
            if title:
                formatted.append(
                    {
                        "Title": title,
                        "URL": art_url,
                        "Source": str(art.get("domain") or "GDELT"),
                        "Date": str(art.get("seendate") or "")[:10],
                        "Status": "live",
                    }
                )
        if formatted:
            return formatted
    except Exception as exc:
        logger.info("GDELT DOC 2.0 unavailable for %s: %s", clean_name, exc)

    return [
        {
            "Title": f"No live GDELT headlines available for {clean_name.title()} (offline or query limit).",
            "URL": "",
            "Source": "Offline Fallback",
            "Date": "N/A",
            "Status": "fallback",
        }
    ]
