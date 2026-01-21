from __future__ import annotations

"""Step 8: Route Planner (Work Content / Load).

This module computes the *workload minutes* required per polygon for a given
(timeframe, polygon_set) scenario, using:
  - Step 7 planner_base: available_operational_min, hub selection, and the
    operational profiles already merged into planner_base.
  - polygon_metrics_*: demand volumes (avg_stops_per_day / avg_pieces_per_day).

Core philosophy: capacity is a budget of minutes.

Outputs per polygon:
  - intra_travel_min (inter-stop travel)
  - service_delivery_min
  - service_pickup_tail_min
  - service_pickup_head_min (dynamic)
  - total_load_min
  - utilization_pct_of_available
  - spare_min / over_min

Notes
-----
- This is NOT a route optimizer yet. It is a deterministic workload estimate.
- The pickup "head" (SA/A) dynamic logic is approximated from pieces-per-stop.
  You can refine thresholds later when SA/A flags exist.
"""

from dataclasses import dataclass
from typing import Optional, Dict, Any

import numpy as np
import pandas as pd


@dataclass
class PickupHeadPolicy:
    head_share_pct: float = 0.20
    ratio_low: float = 5.0
    ratio_high: float = 50.0
    service_floor_min: float = 4.0
    service_ceiling_min: float = 15.0


def _safe_div(a: pd.Series, b: pd.Series, default: float = 0.0) -> pd.Series:
    out = pd.Series(np.full(len(a), default, dtype=float), index=a.index)
    mask = (b.astype(float) != 0) & a.notna() & b.notna()
    out.loc[mask] = (a.loc[mask].astype(float) / b.loc[mask].astype(float)).astype(float)
    return out


def _linear_clamped(x: pd.Series, x0: float, x1: float, y0: float, y1: float) -> pd.Series:
    """Linear interpolation y(x) with clamps outside [x0, x1]."""
    x = pd.to_numeric(x, errors="coerce").fillna(x0)
    if x1 == x0:
        return pd.Series(np.full(len(x), float(y0), dtype=float), index=x.index)
    t = (x - float(x0)) / float(x1 - x0)
    t = t.clip(lower=0.0, upper=1.0)
    return (float(y0) + t * float(y1 - y0)).astype(float)


def compute_workload_load(
    *,
    planner_base: pd.DataFrame,
    polygon_metrics: Optional[pd.DataFrame],
    polygon_set: str,
    timeframe_id: str,
    timeframe_label: str,
    settings: Any,
    logger=None,
) -> pd.DataFrame:
    """Compute workload minutes per polygon for the given scenario.

    Parameters
    ----------
    planner_base:
        Step 7 output for same polygon_set+timeframe.
    polygon_metrics:
        polygon_metrics_* table for the same polygon_set+timeframe.
    settings:
        App settings object (Qt settings).
    """

    if planner_base is None or len(planner_base) == 0:
        return pd.DataFrame()

    pb = planner_base.copy()
    pb["seed_id"] = pb["seed_id"].astype(str)

    met = polygon_metrics.copy() if isinstance(polygon_metrics, pd.DataFrame) else pd.DataFrame()
    if len(met):
        if "seed_id" not in met.columns:
            met["seed_id"] = met.index.astype(str)
        met["seed_id"] = met["seed_id"].astype(str)

    # Demand columns
    demand_cols = [c for c in ["seed_id", "avg_stops_per_day", "avg_pieces_per_day", "days_analyzed"] if c in met.columns]
    if len(met) and demand_cols:
        df = pb.merge(met[demand_cols], on="seed_id", how="left")
    else:
        df = pb.copy()
        df["avg_stops_per_day"] = np.nan
        df["avg_pieces_per_day"] = np.nan
        df["days_analyzed"] = np.nan

    df["polygon_set"] = str(polygon_set)
    df["timeframe_id"] = str(timeframe_id)
    df["timeframe_label"] = str(timeframe_label)

    # Fill demand defaults
    df["avg_stops_per_day"] = pd.to_numeric(df["avg_stops_per_day"], errors="coerce").fillna(0.0)
    df["avg_pieces_per_day"] = pd.to_numeric(df["avg_pieces_per_day"], errors="coerce").fillna(0.0)

    # Operational profiles (already merged into planner_base in Step 7)
    df["speed_profile_kmh"] = pd.to_numeric(df.get("speed_profile_kmh", 0.0), errors="coerce").fillna(20.0).clip(lower=2.0, upper=80.0)
    df["density_profile_km"] = pd.to_numeric(df.get("density_profile_km", 0.0), errors="coerce").fillna(1.0).clip(lower=0.01, upper=50.0)
    df["service_time_delivery_min"] = pd.to_numeric(df.get("service_time_delivery_min", 0.0), errors="coerce").fillna(6.0).clip(lower=0.0, upper=60.0)
    df["service_time_pickup_tail_min"] = pd.to_numeric(df.get("service_time_pickup_tail_min", 0.0), errors="coerce").fillna(7.0).clip(lower=0.0, upper=60.0)

    # Available minutes
    df["available_operational_min"] = pd.to_numeric(df.get("available_operational_min", 0.0), errors="coerce").fillna(0.0)

    stops = df["avg_stops_per_day"].astype(float)
    pieces = df["avg_pieces_per_day"].astype(float)

    # Intra travel: (stops-1) legs * avg distance / speed
    legs = (stops - 1.0).clip(lower=0.0)
    df["intra_travel_km"] = (legs * df["density_profile_km"]).astype(float)
    df["intra_travel_min"] = (df["intra_travel_km"] / df["speed_profile_kmh"] * 60.0).astype(float)

    # Service time: delivery vs pickup dynamic
    pset = str(polygon_set).lower()

    # Defaults / tuning knobs
    pol = PickupHeadPolicy(
        head_share_pct=float(getattr(settings, "pickup_head_share_pct", 0.20) or 0.20),
        ratio_low=float(getattr(settings, "pickup_head_ratio_low", 5.0) or 5.0),
        ratio_high=float(getattr(settings, "pickup_head_ratio_high", 50.0) or 50.0),
        service_floor_min=float(getattr(settings, "pickup_head_floor_min", 4.0) or 4.0),
        service_ceiling_min=float(getattr(settings, "pickup_head_ceiling_min", 15.0) or 15.0),
    )

    if pset in ("delivery", "benchmark_original", "benchmark_optimized"):
        df["service_delivery_min"] = (stops * df["service_time_delivery_min"]).astype(float)
        df["service_pickup_tail_min"] = 0.0
        df["service_pickup_head_min"] = 0.0
        df["pickup_head_stops"] = 0.0
        df["pickup_tail_stops"] = 0.0
        df["pickup_head_ratio"] = 0.0
        df["pickup_head_service_min"] = 0.0

    elif pset == "pickup":
        # Approximate head stops as a fraction of total pickup stops
        head_stops = (stops * float(pol.head_share_pct)).round().clip(lower=1.0)
        head_stops = head_stops.where(stops > 0, 0.0)
        tail_stops = (stops - head_stops).clip(lower=0.0)

        # Ratio proxy: pieces per head stop (if no pieces -> ratio 0)
        ratio = _safe_div(pieces, head_stops.replace(0.0, np.nan), default=0.0)

        # Head service time: linear interpolation, clamped to floor/ceiling
        head_service = _linear_clamped(ratio, pol.ratio_low, pol.ratio_high, pol.service_floor_min, pol.service_ceiling_min)

        df["pickup_head_stops"] = head_stops.astype(float)
        df["pickup_tail_stops"] = tail_stops.astype(float)
        df["pickup_head_ratio"] = ratio.astype(float)
        df["pickup_head_service_min"] = head_service.astype(float)

        df["service_pickup_head_min"] = (head_stops * head_service).astype(float)
        df["service_pickup_tail_min"] = (tail_stops * df["service_time_pickup_tail_min"]).astype(float)
        df["service_delivery_min"] = 0.0

    else:  # mixed
        # Mixed: approximate split using a configurable delivery share
        mix_del_share = float(getattr(settings, "mixed_delivery_share", 0.50) or 0.50)
        mix_del_share = min(max(mix_del_share, 0.0), 1.0)

        del_stops = (stops * mix_del_share).astype(float)
        pup_stops = (stops - del_stops).clip(lower=0.0)

        df["mixed_delivery_stops"] = del_stops
        df["mixed_pickup_stops"] = pup_stops

        df["service_delivery_min"] = (del_stops * df["service_time_delivery_min"]).astype(float)
        df["service_pickup_tail_min"] = (pup_stops * df["service_time_pickup_tail_min"]).astype(float)
        df["service_pickup_head_min"] = 0.0
        df["pickup_head_stops"] = 0.0
        df["pickup_tail_stops"] = pup_stops.astype(float)
        df["pickup_head_ratio"] = 0.0
        df["pickup_head_service_min"] = 0.0

    # Total load
    df["total_load_min"] = (
        df["intra_travel_min"]
        + df["service_delivery_min"]
        + df["service_pickup_tail_min"]
        + df["service_pickup_head_min"]
    ).astype(float)

    # Utilization vs available minutes
    avail = df["available_operational_min"].astype(float)
    df["utilization_pct_available"] = _safe_div(df["total_load_min"], avail.replace(0.0, np.nan), default=np.nan) * 100.0

    df["spare_min"] = (avail - df["total_load_min"]).clip(lower=0.0)
    df["over_min"] = (df["total_load_min"] - avail).clip(lower=0.0)

    df["status"] = np.where(
        df["utilization_pct_available"].fillna(0.0) <= 100.0,
        "UNDER_CAPACITY",
        "OVER_CAPACITY",
    )
    df["severe_overload"] = (df["utilization_pct_available"].fillna(0.0) >= 150.0).astype(int)

    # Keep a tidy schema
    keep = [
        "polygon_set", "timeframe_id", "timeframe_label", "seed_id",
        "hub_name", "hub_kind", "hub_lat", "hub_lon",
        "centroid_lat", "centroid_lon",
        "available_operational_min",
        "avg_stops_per_day", "avg_pieces_per_day",
        "speed_profile_kmh", "density_profile_km",
        "intra_travel_km", "intra_travel_min",
        "service_time_delivery_min", "service_time_pickup_tail_min",
        "service_delivery_min", "service_pickup_tail_min", "service_pickup_head_min",
        "pickup_head_stops", "pickup_tail_stops", "pickup_head_ratio", "pickup_head_service_min",
        "total_load_min", "utilization_pct_available", "spare_min", "over_min",
        "status", "severe_overload",
    ]
    keep = [c for c in keep if c in df.columns]
    out = df[keep].copy()

    return out



def merge_planner_load_into_polys(polys_gdf, planner_load: pd.DataFrame):
    """Merge Step 8 planner load columns into a polygon GeoDataFrame.

    We keep this in Step 8 so the UI can consume planner outputs without
    changing how polygons are exported elsewhere.

    Parameters
    ----------
    polys_gdf:
        GeoDataFrame with at least a `seed_id` column.
    planner_load:
        DataFrame from `compute_workload_load`.

    Returns
    -------
    GeoDataFrame
        The input polygons with planner columns merged (left join on seed_id).
    """
    if polys_gdf is None or len(polys_gdf) == 0:
        return polys_gdf
    if planner_load is None or len(planner_load) == 0:
        return polys_gdf

    gdf = polys_gdf.copy()
    df = planner_load.copy()
    if 'seed_id' not in gdf.columns:
        gdf['seed_id'] = gdf.index.astype(str)
    gdf['seed_id'] = gdf['seed_id'].astype(str)
    if 'seed_id' not in df.columns:
        df['seed_id'] = df.index.astype(str)
    df['seed_id'] = df['seed_id'].astype(str)

    # Only merge a stable set of UI-friendly columns
    keep = [
        'seed_id',
        'hub_name', 'hub_kind', 'hub_lat', 'hub_lon',
        'centroid_lat', 'centroid_lon',
        'available_operational_min',
        'speed_profile_kmh', 'density_profile_km',
        'intra_travel_km', 'intra_travel_min',
        'service_time_delivery_min', 'service_time_pickup_tail_min',
        'service_delivery_min', 'service_pickup_tail_min', 'service_pickup_head_min',
        'pickup_head_stops', 'pickup_tail_stops', 'pickup_head_ratio', 'pickup_head_service_min',
        'total_load_min', 'utilization_pct_available', 'spare_min', 'over_min',
        'status', 'severe_overload',
    ]
    keep = [c for c in keep if c in df.columns]
    df2 = df[keep].copy()

    try:
        out = gdf.merge(df2, on='seed_id', how='left')
    except Exception:
        # As a fallback, try to align by index
        df2 = df2.set_index('seed_id')
        out = gdf.join(df2, on='seed_id')

    # numeric cleanup
    for c in [
        'available_operational_min','intra_travel_km','intra_travel_min',
        'service_delivery_min','service_pickup_tail_min','service_pickup_head_min',
        'total_load_min','utilization_pct_available','spare_min','over_min',
        'pickup_head_stops','pickup_tail_stops','pickup_head_ratio','pickup_head_service_min',
    ]:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors='coerce')
    if 'severe_overload' in out.columns:
        out['severe_overload'] = pd.to_numeric(out['severe_overload'], errors='coerce').fillna(0).astype(int)

    # Normalize status values (string)
    if 'status' in out.columns:
        out['status'] = out['status'].astype(str).replace({'nan': ''})

    return out
