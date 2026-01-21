from __future__ import annotations

"""Step 7: Route Planner (Initialization + Workload Budget Base).

This module does NOT attempt to build full routes yet.

It produces the Route Planner "base" table per polygon/timeframe/scenario:
  - Nearest hub selection (network shortest-path length)
  - Stem + return travel minutes (raw + capped)
  - Overhead buffer minutes
  - Available operational minutes per polygon

The goal is to persist deterministic inputs for the later time-based engine.

Routing backend:
  - Preferred: OSMNX/NetworkX shortest-path on the cached AOI drive graph.
  - Fallback: haversine distance if shortest-path is unavailable.

Notes:
  - We intentionally keep this module dependency-light.
  - No external services (OSRM/Valhalla) are required to run Step 7.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Any

import math

import numpy as np
import pandas as pd
import geopandas as gpd

try:
    import osmnx as ox
    import networkx as nx
except Exception:  # pragma: no cover
    ox = None  # type: ignore
    nx = None  # type: ignore

from .speed_model import SpeedModel


@dataclass
class Hub:
    name: str
    lat: float
    lon: float
    kind: str = "main"  # main|additional|user|minihub|suggested|config
    capacity: float = 0.0


def build_hub_candidates(
    *,
    main_hub: Tuple[float, float],
    additional_hubs: Optional[List[Tuple[float, float]]] = None,
    user_minihubs: Optional[List[Tuple[float, float, float]]] = None,
    suggested_minihubs: Optional[List[Tuple[float, float, float]]] = None,
    config_hubs: Optional[List[Tuple[str, float, float]]] = None,
) -> List[Hub]:
    """Construct a deduplicated list of hub candidates."""

    hubs: List[Hub] = []

    mh_lat, mh_lon = float(main_hub[0]), float(main_hub[1])
    hubs.append(Hub(name="Main Hub", lat=mh_lat, lon=mh_lon, kind="main", capacity=0.0))

    if additional_hubs:
        for i, (lat, lon) in enumerate(additional_hubs):
            hubs.append(Hub(name=f"Extra Hub {i+1}", lat=float(lat), lon=float(lon), kind="additional", capacity=0.0))

    if user_minihubs:
        for i, (lat, lon, cap) in enumerate(user_minihubs):
            hubs.append(Hub(name=f"User Minihub {i+1}", lat=float(lat), lon=float(lon), kind="user", capacity=float(cap)))

    if suggested_minihubs:
        for i, (lat, lon, cap) in enumerate(suggested_minihubs):
            hubs.append(Hub(name=f"Suggested Minihub {i+1}", lat=float(lat), lon=float(lon), kind="suggested", capacity=float(cap)))

    if config_hubs:
        for name, lat, lon in config_hubs:
            hubs.append(Hub(name=str(name), lat=float(lat), lon=float(lon), kind="config", capacity=0.0))

    # Deduplicate by rounded coordinates + kind priority
    seen = set()
    out: List[Hub] = []
    for h in hubs:
        key = (round(h.lat, 6), round(h.lon, 6))
        if key in seen:
            continue
        seen.add(key)
        out.append(h)
    return out


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km."""
    r = 6371.0088
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _median_speed(sm: SpeedModel) -> float:
    try:
        vals = [float(v) for v in (sm.speed_by_hour or {}).values() if v is not None and float(v) > 0]
        if vals:
            return float(np.median(vals))
    except Exception:
        pass
    return 20.0


def _speed_at(sm: SpeedModel, hour: int) -> float:
    try:
        v = float(sm.speed(int(hour)))
        if v > 0:
            return v
    except Exception:
        pass
    return _median_speed(sm)


def compute_planner_base(
    *,
    polygons: gpd.GeoDataFrame,
    op_metrics: Optional[pd.DataFrame],
    hubs: List[Hub],
    G: Optional[object],
    speed_model: SpeedModel,
    shift_minutes: float,
    stem_cap_pct: float = 0.125,
    return_cap_pct: float = 0.125,
    overhead_pct: float = 0.05,
    departure_hour: int = 7,
    polygon_set: str = "mixed",
    timeframe_id: str = "",
    timeframe_label: str = "",
    logger=None,
    max_polys: int = 2000,
) -> pd.DataFrame:
    """Compute the Route Planner base (time budget) table for a polygon set.

    Parameters
    ----------
    polygons:
        Polygon GeoDataFrame with column seed_id (or index).
    op_metrics:
        Operational metrics table (Step 6) for same polygon_set+timeframe.
    hubs:
        Hub candidates.
    G:
        OSMNX drive graph. If None or routing fails, haversine fallback is used.
    speed_model:
        Hourly speed model.
    shift_minutes:
        Total shift duration in minutes.
    """

    if polygons is None or len(polygons) == 0:
        return pd.DataFrame(columns=[
            "polygon_set", "timeframe_id", "timeframe_label", "seed_id",
            "hub_name", "hub_kind", "hub_lat", "hub_lon",
            "centroid_lat", "centroid_lon",
            "stem_length_km", "stem_time_min_raw", "stem_time_min_capped",
            "return_time_min_raw", "return_time_min_capped",
            "overhead_min", "available_operational_min",
        ])

    polys = polygons.copy()
    if "seed_id" not in polys.columns:
        polys["seed_id"] = polys.index.astype(str)
    polys["seed_id"] = polys["seed_id"].astype(str)

    if len(polys) > max_polys:
        polys = polys.sample(n=max_polys, random_state=42).reset_index(drop=True)
        if logger:
            logger.warn(f"Planner base: polygons capped at {max_polys} sampled polygons for runtime.")

    # Centroids
    cent = polys.geometry.centroid
    cent_lat = cent.y.astype(float)
    cent_lon = cent.x.astype(float)
    polys["centroid_lat"] = cent_lat
    polys["centroid_lon"] = cent_lon

    # Choose routing backend
    use_network = (G is not None) and (ox is not None) and (nx is not None)
    if not use_network and logger:
        logger.warn("Planner base: OSM graph unavailable; using haversine fallback for hub distances.")

    # Precompute nearest nodes
    centroid_nodes = None
    hub_nodes: Dict[str, Any] = {}
    if use_network:
        try:
            centroid_nodes = ox.distance.nearest_nodes(G, cent_lon.to_numpy(), cent_lat.to_numpy())
            for h in hubs:
                hub_nodes[h.name] = ox.distance.nearest_nodes(G, np.array([h.lon]), np.array([h.lat]))[0]
        except Exception as e:
            use_network = False
            centroid_nodes = None
            if logger:
                logger.warn(f"Planner base: failed nearest_nodes; using haversine. Reason: {e}")

    # Compute distances (km) to each hub, pick min
    best_hub_name = []
    best_hub_kind = []
    best_hub_lat = []
    best_hub_lon = []
    best_len_km = []

    # If we can do network distances, do Dijkstra per hub and pick min
    if use_network and centroid_nodes is not None:
        # Build mapping centroid index -> node
        cent_nodes_arr = list(centroid_nodes)
        target_nodes_set = set(cent_nodes_arr)

        # For each hub, compute shortest path to all nodes (one dijkstra), then extract
        best_len_m = np.full(len(polys), np.inf, dtype=float)
        best_idx = np.full(len(polys), -1, dtype=int)

        for hi, h in enumerate(hubs):
            hn = hub_nodes.get(h.name)
            if hn is None:
                continue
            try:
                # Dijkstra from hub to all nodes; then keep only centroid nodes
                dists = nx.single_source_dijkstra_path_length(G, hn, weight="length")
                # Extract centroid distances
                for i, cn in enumerate(cent_nodes_arr):
                    dm = dists.get(cn)
                    if dm is None:
                        continue
                    if dm < best_len_m[i]:
                        best_len_m[i] = float(dm)
                        best_idx[i] = hi
            except Exception as e:
                if logger:
                    logger.warn(f"Planner base: dijkstra failed for hub {h.name}; will fallback for missing. Reason: {e}")
                continue

        # Fill results
        for i in range(len(polys)):
            hi = int(best_idx[i])
            if hi >= 0 and math.isfinite(float(best_len_m[i])):
                h = hubs[hi]
                best_hub_name.append(h.name)
                best_hub_kind.append(h.kind)
                best_hub_lat.append(h.lat)
                best_hub_lon.append(h.lon)
                best_len_km.append(float(best_len_m[i]) / 1000.0)
            else:
                # haversine fallback for this polygon
                lat = float(polys.loc[i, "centroid_lat"])
                lon = float(polys.loc[i, "centroid_lon"])
                km_min = None
                h_best = None
                for h in hubs:
                    km = _haversine_km(lat, lon, h.lat, h.lon)
                    if km_min is None or km < km_min:
                        km_min = km
                        h_best = h
                if h_best is None:
                    h_best = hubs[0]
                    km_min = _haversine_km(lat, lon, h_best.lat, h_best.lon)
                best_hub_name.append(h_best.name)
                best_hub_kind.append(h_best.kind)
                best_hub_lat.append(h_best.lat)
                best_hub_lon.append(h_best.lon)
                best_len_km.append(float(km_min))

    else:
        # Pure haversine
        for i in range(len(polys)):
            lat = float(polys.loc[i, "centroid_lat"])
            lon = float(polys.loc[i, "centroid_lon"])
            km_min = None
            h_best = None
            for h in hubs:
                km = _haversine_km(lat, lon, h.lat, h.lon)
                if km_min is None or km < km_min:
                    km_min = km
                    h_best = h
            if h_best is None:
                h_best = hubs[0]
                km_min = _haversine_km(lat, lon, h_best.lat, h_best.lon)
            best_hub_name.append(h_best.name)
            best_hub_kind.append(h_best.kind)
            best_hub_lat.append(h_best.lat)
            best_hub_lon.append(h_best.lon)
            best_len_km.append(float(km_min))

    # Times
    stem_speed = _speed_at(speed_model, int(departure_hour))
    return_hour = int(min(23, max(0, int(departure_hour) + int(round(shift_minutes / 60.0)))))
    ret_speed = _speed_at(speed_model, return_hour)

    stem_time_raw = (np.array(best_len_km, dtype=float) / max(2.0, stem_speed) * 60.0)
    ret_time_raw = (np.array(best_len_km, dtype=float) / max(2.0, ret_speed) * 60.0)

    stem_cap = float(shift_minutes) * float(stem_cap_pct)
    ret_cap = float(shift_minutes) * float(return_cap_pct)
    overhead_min = float(shift_minutes) * float(overhead_pct)

    stem_time_cap = np.minimum(stem_time_raw, stem_cap)
    ret_time_cap = np.minimum(ret_time_raw, ret_cap)
    avail = float(shift_minutes) - overhead_min - stem_time_cap - ret_time_cap
    avail = np.maximum(avail, 0.0)

    out = pd.DataFrame({
        "polygon_set": str(polygon_set),
        "timeframe_id": str(timeframe_id),
        "timeframe_label": str(timeframe_label),
        "seed_id": polys["seed_id"].astype(str).to_numpy(),
        "hub_name": np.array(best_hub_name, dtype=object),
        "hub_kind": np.array(best_hub_kind, dtype=object),
        "hub_lat": np.array(best_hub_lat, dtype=float),
        "hub_lon": np.array(best_hub_lon, dtype=float),
        "centroid_lat": polys["centroid_lat"].astype(float).to_numpy(),
        "centroid_lon": polys["centroid_lon"].astype(float).to_numpy(),
        "stem_length_km": np.array(best_len_km, dtype=float),
        "stem_time_min_raw": stem_time_raw,
        "stem_time_min_capped": stem_time_cap,
        "return_time_min_raw": ret_time_raw,
        "return_time_min_capped": ret_time_cap,
        "overhead_min": np.full(len(polys), float(overhead_min), dtype=float),
        "available_operational_min": avail,
        "shift_minutes": np.full(len(polys), float(shift_minutes), dtype=float),
        "stem_cap_min": np.full(len(polys), float(stem_cap), dtype=float),
        "return_cap_min": np.full(len(polys), float(ret_cap), dtype=float),
        "stem_speed_kmh": np.full(len(polys), float(stem_speed), dtype=float),
        "return_speed_kmh": np.full(len(polys), float(ret_speed), dtype=float),
    })

    # Merge operational metrics columns (planner needs them later)
    if op_metrics is not None and len(op_metrics):
        o = op_metrics.copy()
        o["seed_id"] = o["seed_id"].astype(str)
        keep_cols = [
            "seed_id",
            "speed_profile_kmh",
            "density_profile_km",
            "service_time_delivery_min",
            "service_time_pickup_tail_min",
            "service_samples_delivery",
            "service_samples_pickup",
        ]
        keep_cols = [c for c in keep_cols if c in o.columns]
        out = out.merge(o[keep_cols], on="seed_id", how="left")

    return out
