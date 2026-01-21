from __future__ import annotations

"""Step 6: Operational Metrics export.

Produces Route-Planner-ready operational profiles per polygon and timeframe:
  - Speed profile (km/h)
  - Density profile (avg distance between stops, km)
  - Service time per delivery stop (min)
  - Service time per pickup stop (tail, min)

Service time is inferred from consecutive-stop legs:
  observed_dt = time between consecutive events (min)
  travel_dt   = network_length / speed_model(hour)
  service_dt  = max(observed_dt - travel_dt, 0)

We keep it robust and conservative:
  - clip service_dt to [0, max_service_min]
  - trim tail outliers for pickup (quantile tail_trim_q)
  - fall back to polygon_metrics.service_min when samples are insufficient

This module is intentionally dependency-light (pandas/geopandas only).
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import geopandas as gpd

from .speed_model import SpeedModel


def _median_speed(sm: SpeedModel) -> float:
    try:
        vals = [float(v) for v in (sm.speed_by_hour or {}).values() if v is not None and float(v) > 0]
        if vals:
            return float(np.median(vals))
    except Exception:
        pass
    return 20.0


def _ensure_seed_id(polys: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if polys is None:
        return polys
    if "seed_id" in polys.columns:
        polys["seed_id"] = polys["seed_id"].astype(str)
        return polys
    # Common alternates
    for alt in ("polygon_id", "id", "ID"):
        if alt in polys.columns:
            polys = polys.copy()
            polys["seed_id"] = polys[alt].astype(str)
            return polys
    polys = polys.copy()
    polys["seed_id"] = polys.index.astype(str)
    return polys


def _compute_service_by_polygon(
    *,
    legs: pd.DataFrame,
    polygons: gpd.GeoDataFrame,
    speed_model: SpeedModel,
    max_legs: int = 30000,
    max_service_min: float = 30.0,
    trim_q: Optional[float] = None,
) -> pd.DataFrame:
    """Return DataFrame(seed_id, service_time_est_min, service_samples)."""

    if legs is None or len(legs) == 0 or polygons is None or len(polygons) == 0:
        return pd.DataFrame(columns=["seed_id", "service_time_est_min", "service_samples"])

    req = ["a_lon", "a_lat", "dt_min", "hour", "length_m"]
    for c in req:
        if c not in legs.columns:
            return pd.DataFrame(columns=["seed_id", "service_time_est_min", "service_samples"])

    df = legs[req].copy()
    df["a_lon"] = pd.to_numeric(df["a_lon"], errors="coerce")
    df["a_lat"] = pd.to_numeric(df["a_lat"], errors="coerce")
    df["dt_min"] = pd.to_numeric(df["dt_min"], errors="coerce")
    df["hour"] = pd.to_numeric(df["hour"], errors="coerce")
    df["length_m"] = pd.to_numeric(df["length_m"], errors="coerce")
    df = df.dropna(subset=["a_lon", "a_lat", "dt_min", "length_m"])  # hour can be NaN
    if df.empty:
        return pd.DataFrame(columns=["seed_id", "service_time_est_min", "service_samples"])

    # Lightweight cap for slow machines
    if max_legs and len(df) > int(max_legs):
        df = df.sample(n=int(max_legs), random_state=42).reset_index(drop=True)

    # Build GeoDataFrame for spatial join
    glegs = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["a_lon"], df["a_lat"]),
        crs="EPSG:4326",
    )

    polys = _ensure_seed_id(polygons)
    try:
        join = gpd.sjoin(glegs, polys[["seed_id", "geometry"]], how="inner", predicate="within")
    except Exception:
        # If sjoin fails (rare), return empty
        return pd.DataFrame(columns=["seed_id", "service_time_est_min", "service_samples"])

    if join.empty:
        return pd.DataFrame(columns=["seed_id", "service_time_est_min", "service_samples"])

    # Hour -> speed mapping
    med_speed = _median_speed(speed_model)
    hours = join["hour"].dropna().astype(int).unique().tolist()
    sp_map = {int(h): float(speed_model.speed(int(h))) for h in hours}

    def _speed_for(h):
        try:
            if pd.isna(h):
                return med_speed
            hi = int(h)
            return float(sp_map.get(hi, float(speed_model.speed(hi))))
        except Exception:
            return med_speed

    join["speed_kmh"] = join["hour"].apply(_speed_for).clip(lower=2.0, upper=80.0)
    join["travel_min"] = (join["length_m"] / 1000.0) / join["speed_kmh"] * 60.0

    # Service time residual
    join["service_min_est"] = (join["dt_min"] - join["travel_min"]).clip(lower=0.0, upper=float(max_service_min))

    # Remove obvious junk: if observed delta is extremely small compared to travel, residual is 0 anyway.
    join = join[np.isfinite(join["service_min_est"])].copy()
    if join.empty:
        return pd.DataFrame(columns=["seed_id", "service_time_est_min", "service_samples"])

    # Aggregate per polygon
    def _agg(x: pd.Series) -> float:
        if x is None or len(x) == 0:
            return np.nan
        xx = x.astype(float)
        xx = xx[np.isfinite(xx)]
        if len(xx) == 0:
            return np.nan
        if trim_q is not None:
            try:
                tq = float(trim_q)
                if 0 < tq < 1:
                    cut = float(np.quantile(xx, tq))
                    xx = xx[xx <= cut]
            except Exception:
                pass
        if len(xx) == 0:
            return np.nan
        return float(np.median(xx))

    out = (
        join.groupby("seed_id", as_index=False)
        .agg(
            service_time_est_min=("service_min_est", _agg),
            service_samples=("service_min_est", "size"),
        )
    )

    out["seed_id"] = out["seed_id"].astype(str)
    out["service_time_est_min"] = pd.to_numeric(out["service_time_est_min"], errors="coerce")
    out["service_samples"] = pd.to_numeric(out["service_samples"], errors="coerce").fillna(0).astype(int)

    return out


def build_operational_metrics_table(
    *,
    polygon_set: str,
    timeframe,
    polygons: gpd.GeoDataFrame,
    polygon_metrics: Optional[pd.DataFrame],
    legs_primary: Optional[pd.DataFrame],
    speed_model: SpeedModel,
    tail_trim_q: float = 0.85,
    max_service_min: float = 30.0,
    max_legs: int = 30000,
    pickup_tail_only: bool = False,
    legs_secondary: Optional[pd.DataFrame] = None,
    speed_model_secondary: Optional[SpeedModel] = None,
) -> pd.DataFrame:
    """Build the Route-Planner-ready operational metrics table for a polygon set."""

    # Base
    base_cols = [
        "seed_id",
        "avg_step_km",
        "avg_step_speed_kmh",
        "service_min",
        "days_analyzed",
    ]

    if polygon_metrics is None or len(polygon_metrics) == 0:
        df = pd.DataFrame(columns=base_cols)
    else:
        keep = [c for c in base_cols if c in polygon_metrics.columns]
        df = polygon_metrics[keep].copy()
        if "seed_id" not in df.columns:
            df["seed_id"] = polygon_metrics.get("seed_id", polygon_metrics.index.astype(str))

    if "seed_id" not in df.columns:
        df["seed_id"] = _ensure_seed_id(polygons).get("seed_id")

    df["seed_id"] = df["seed_id"].astype(str)

    # Defaults & fallbacks
    df["avg_step_km"] = pd.to_numeric(df.get("avg_step_km", 0.0), errors="coerce").fillna(0.0)
    df["avg_step_speed_kmh"] = pd.to_numeric(df.get("avg_step_speed_kmh", 0.0), errors="coerce").fillna(0.0)
    df["service_min"] = pd.to_numeric(df.get("service_min", 0.0), errors="coerce").fillna(0.0)

    med_speed = _median_speed(speed_model)
    df["speed_profile_kmh"] = df["avg_step_speed_kmh"].where(df["avg_step_speed_kmh"] > 0.1, med_speed)

    # Density: fallback to positive median if needed
    try:
        pos = df.loc[df["avg_step_km"] > 0.0001, "avg_step_km"]
        med_step = float(pos.median()) if len(pos) else 1.0
    except Exception:
        med_step = 1.0
    df["density_profile_km"] = df["avg_step_km"].where(df["avg_step_km"] > 0.0001, med_step)

    # Service times inferred from legs
    # Delivery: no trimming (keep typical median)
    svc_del = _compute_service_by_polygon(
        legs=legs_primary,
        polygons=polygons,
        speed_model=speed_model,
        max_legs=max_legs,
        max_service_min=max_service_min,
        trim_q=None,
    )

    # Pickup tail: trimmed
    svc_pup = None
    if pickup_tail_only:
        svc_pup = _compute_service_by_polygon(
            legs=legs_primary,
            polygons=polygons,
            speed_model=speed_model,
            max_legs=max_legs,
            max_service_min=max_service_min,
            trim_q=float(tail_trim_q) if tail_trim_q and 0 < float(tail_trim_q) < 1 else None,
        )
    elif legs_secondary is not None:
        sm2 = speed_model_secondary or speed_model
        svc_pup = _compute_service_by_polygon(
            legs=legs_secondary,
            polygons=polygons,
            speed_model=sm2,
            max_legs=max_legs,
            max_service_min=max_service_min,
            trim_q=float(tail_trim_q) if tail_trim_q and 0 < float(tail_trim_q) < 1 else None,
        )

    # Merge service into df
    df = df.merge(svc_del.rename(columns={
        "service_time_est_min": "service_time_delivery_min",
        "service_samples": "service_samples_delivery",
    }), on="seed_id", how="left")

    if svc_pup is not None:
        df = df.merge(svc_pup.rename(columns={
            "service_time_est_min": "service_time_pickup_tail_min",
            "service_samples": "service_samples_pickup",
        }), on="seed_id", how="left")
    else:
        df["service_time_pickup_tail_min"] = np.nan
        df["service_samples_pickup"] = 0

    # Fallback to polygon_metrics.service_min when we have too few samples
    min_samples = 5
    df["service_samples_delivery"] = pd.to_numeric(df.get("service_samples_delivery", 0), errors="coerce").fillna(0).astype(int)
    df["service_samples_pickup"] = pd.to_numeric(df.get("service_samples_pickup", 0), errors="coerce").fillna(0).astype(int)

    df["service_time_delivery_min"] = pd.to_numeric(df.get("service_time_delivery_min"), errors="coerce")
    df["service_time_pickup_tail_min"] = pd.to_numeric(df.get("service_time_pickup_tail_min"), errors="coerce")

    df["service_time_delivery_min"] = df["service_time_delivery_min"].where(
        (df["service_samples_delivery"] >= min_samples) & df["service_time_delivery_min"].notna(),
        df["service_min"],
    )

    df["service_time_pickup_tail_min"] = df["service_time_pickup_tail_min"].where(
        (df["service_samples_pickup"] >= min_samples) & df["service_time_pickup_tail_min"].notna(),
        df["service_min"],
    )

    # Final schema
    df_out = pd.DataFrame({
        "polygon_set": str(polygon_set),
        "timeframe_id": str(getattr(timeframe, "id", "")),
        "timeframe_label": str(getattr(timeframe, "label", "")),
        "seed_id": df["seed_id"].astype(str),
        "speed_profile_kmh": pd.to_numeric(df["speed_profile_kmh"], errors="coerce").fillna(med_speed),
        "density_profile_km": pd.to_numeric(df["density_profile_km"], errors="coerce").fillna(med_step),
        "service_time_delivery_min": pd.to_numeric(df["service_time_delivery_min"], errors="coerce").fillna(df["service_min"]),
        "service_time_pickup_tail_min": pd.to_numeric(df["service_time_pickup_tail_min"], errors="coerce").fillna(df["service_min"]),
        "service_samples_delivery": df["service_samples_delivery"].astype(int),
        "service_samples_pickup": df["service_samples_pickup"].astype(int),
        "speed_model_source": str(getattr(speed_model, "source", "")),
    })

    return df_out


def merge_operational_metrics_into_polys(polys: gpd.GeoDataFrame, op: pd.DataFrame) -> gpd.GeoDataFrame:
    """Merge operational metrics columns into a polygon GeoDataFrame (by seed_id)."""
    if polys is None or len(polys) == 0 or op is None or len(op) == 0:
        return polys
    g = _ensure_seed_id(polys).copy()
    o = op.copy()
    o["seed_id"] = o["seed_id"].astype(str)
    keep = [
        "seed_id",
        "speed_profile_kmh",
        "density_profile_km",
        "service_time_delivery_min",
        "service_time_pickup_tail_min",
        "service_samples_delivery",
        "service_samples_pickup",
    ]
    keep = [c for c in keep if c in o.columns]
    merged = g.merge(o[keep], on="seed_id", how="left")
    # ensure numeric
    for c in [
        "speed_profile_kmh",
        "density_profile_km",
        "service_time_delivery_min",
        "service_time_pickup_tail_min",
    ]:
        if c in merged.columns:
            merged[c] = pd.to_numeric(merged[c], errors="coerce").fillna(0.0)
    for c in ["service_samples_delivery", "service_samples_pickup"]:
        if c in merged.columns:
            merged[c] = pd.to_numeric(merged[c], errors="coerce").fillna(0).astype(int)
    return gpd.GeoDataFrame(merged, geometry="geometry", crs=polys.crs)
