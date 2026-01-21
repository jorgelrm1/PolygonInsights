from __future__ import annotations

import math
from typing import Dict, List, Optional, Any

import numpy as np
import pandas as pd
import geopandas as gpd
import osmnx as ox


def _haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Great-circle distance in km."""
    r = 6371.0088
    lat1 = float(lat1)
    lon1 = float(lon1)
    lat2 = float(lat2)
    lon2 = float(lon2)
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * (math.sin(dl / 2.0) ** 2)
    a = min(1.0, max(0.0, a))
    return 2.0 * r * math.asin(math.sqrt(a))


def _ensure_seed_id(polys: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if polys is None:
        return polys
    if "seed_id" in polys.columns:
        out = polys.copy()
        out["seed_id"] = out["seed_id"].astype(str)
        return out
    out = polys.copy()
    for alt in ("polygon_id", "id", "ID"):
        if alt in out.columns:
            out["seed_id"] = out[alt].astype(str)
            break
    if "seed_id" not in out.columns:
        out["seed_id"] = out.index.astype(str)
    out["seed_id"] = out["seed_id"].astype(str)
    return out


def build_workload_budget_init_table(
    *,
    polygon_set: str,
    timeframe: Any,
    polygons: gpd.GeoDataFrame,
    op_metrics: Optional[pd.DataFrame],
    G: Any,
    hubs: List[Dict[str, Any]],
    hub_depart_dists: Dict[str, Dict[int, float]],
    hub_return_dists: Dict[str, Dict[int, float]],
    settings: Any,
    logger: Any = None,
) -> pd.DataFrame:
    """Return a DataFrame with available operational minutes per polygon.

    hub_depart_dists: seconds from hub -> node (weight='travel_time_depart')
    hub_return_dists: seconds from node -> hub (computed via reversed graph, weight='travel_time')
    """
    if polygons is None or len(polygons) == 0:
        return pd.DataFrame(columns=[
            "polygon_set","timeframe_id","timeframe_label","seed_id","hub_id","hub_name",
            "centroid_lat","centroid_lon","stem_min_raw","return_min_raw","stem_min_cap","return_min_cap",
            "overhead_min","shift_min","available_operational_min","hub_method"
        ])

    polys = _ensure_seed_id(polygons)

    # Planner params (defaults align with spec)
    shift_min = float(getattr(settings, "planner_shift_minutes", 0) or 0)
    if shift_min <= 0:
        shift_min = float(getattr(settings, "shift_hours", 10.0) or 10.0) * 60.0

    stem_cap_pct = float(getattr(settings, "planner_stem_cap_pct", None) or 12.5)
    return_cap_pct = float(getattr(settings, "planner_return_cap_pct", None) or stem_cap_pct)
    overhead_pct = float(getattr(settings, "planner_overhead_pct", None) or 5.0)

    overhead_min = float(getattr(settings, "overhead_minutes", 0) or 0)
    overhead_min = max(overhead_min, shift_min * (overhead_pct / 100.0))

    stem_cap_min = max(0.0, shift_min * (stem_cap_pct / 100.0))
    return_cap_min = max(0.0, shift_min * (return_cap_pct / 100.0))

    # Operational speed profile used only for fallback
    op_idx = None
    if op_metrics is not None and len(op_metrics) > 0 and "seed_id" in op_metrics.columns:
        try:
            op_idx = op_metrics.copy()
            op_idx["seed_id"] = op_idx["seed_id"].astype(str)
            op_idx = op_idx.set_index("seed_id", drop=False)
        except Exception:
            op_idx = None

    cent = polys.geometry.centroid
    xs = cent.x.to_numpy(dtype=float)
    ys = cent.y.to_numpy(dtype=float)

    try:
        nodes = ox.distance.nearest_nodes(G, X=xs, Y=ys)
        nodes = np.asarray(nodes, dtype=int)
    except Exception as e:
        if logger:
            logger.warn(f"RoutePlanner init: failed to snap centroids to graph; will use haversine fallback. Reason: {e}")
        nodes = np.full(len(polys), -1, dtype=int)

    # Precompute hub names
    hub_name = {str(h.get("hub_id")): str(h.get("name", h.get("hub_id"))) for h in (hubs or [])}

    rows = []
    for i in range(len(polys)):
        seed = str(polys.iloc[i]["seed_id"])
        lon = float(xs[i])
        lat = float(ys[i])
        node = int(nodes[i])

        best_h = None
        best_sum = None
        best_stem = None
        best_ret = None
        best_method = "network"

        if node >= 0:
            for h in hubs or []:
                hid = str(h.get("hub_id"))
                dm = hub_depart_dists.get(hid, {})
                rm = hub_return_dists.get(hid, {})
                s = dm.get(node, None)
                r = rm.get(node, None)
                if s is None and r is None:
                    continue
                s_val = float(s) if s is not None else float("inf")
                r_val = float(r) if r is not None else float("inf")
                ss = s_val + r_val
                if not np.isfinite(ss):
                    continue
                if best_sum is None or ss < best_sum:
                    best_sum = ss
                    best_h = hid
                    best_stem = s_val
                    best_ret = r_val

        # Fallback: haversine (only if network cannot reach centroid)
        if best_h is None:
            best_method = "fallback_haversine"
            sp = 20.0
            if op_idx is not None and seed in op_idx.index and "speed_profile_kmh" in op_idx.columns:
                try:
                    sp = float(op_idx.loc[seed, "speed_profile_kmh"])
                except Exception:
                    sp = 20.0
            sp = float(np.clip(sp, 5.0, 60.0))

            for h in hubs or []:
                hid = str(h.get("hub_id"))
                try:
                    dkm = _haversine_km(lon, lat, float(h.get("lon")), float(h.get("lat")))
                except Exception:
                    continue
                # assume same one-way time both directions
                one_way_min = (dkm / max(sp, 1e-6)) * 60.0
                ss = one_way_min * 2.0
                if best_sum is None or ss < best_sum:
                    best_sum = ss
                    best_h = hid
                    best_stem = one_way_min * 60.0  # store in seconds for consistency
                    best_ret = one_way_min * 60.0

        # Convert to minutes
        stem_min_raw = float(best_stem) / 60.0 if best_stem is not None and np.isfinite(best_stem) else 0.0
        ret_min_raw = float(best_ret) / 60.0 if best_ret is not None and np.isfinite(best_ret) else 0.0

        stem_min_cap = min(stem_min_raw, stem_cap_min) if stem_cap_min > 0 else stem_min_raw
        ret_min_cap = min(ret_min_raw, return_cap_min) if return_cap_min > 0 else ret_min_raw

        avail = max(0.0, shift_min - overhead_min - stem_min_cap - ret_min_cap)

        tf_id = getattr(timeframe, "id", "") if timeframe is not None else ""
        tf_label = getattr(timeframe, "label", "") if timeframe is not None else ""

        rows.append({
            "polygon_set": str(polygon_set),
            "timeframe_id": str(tf_id),
            "timeframe_label": str(tf_label),
            "seed_id": seed,
            "hub_id": str(best_h) if best_h is not None else "",
            "hub_name": str(hub_name.get(str(best_h), best_h)) if best_h is not None else "",
            "centroid_lat": float(lat),
            "centroid_lon": float(lon),
            "stem_min_raw": float(stem_min_raw),
            "return_min_raw": float(ret_min_raw),
            "stem_min_cap": float(stem_min_cap),
            "return_min_cap": float(ret_min_cap),
            "overhead_min": float(overhead_min),
            "shift_min": float(shift_min),
            "available_operational_min": float(avail),
            "hub_method": str(best_method),
        })

    out = pd.DataFrame(rows)
    return out


def merge_workload_budget_into_polys(polys: gpd.GeoDataFrame, budget_df: pd.DataFrame) -> gpd.GeoDataFrame:
    if polys is None or len(polys) == 0 or budget_df is None or len(budget_df) == 0:
        return polys
    g = _ensure_seed_id(polys)
    b = budget_df.copy()
    if "seed_id" not in b.columns:
        return g
    b["seed_id"] = b["seed_id"].astype(str)

    keep = [c for c in b.columns if c not in ("polygon_set", "timeframe_id", "timeframe_label")]
    b2 = b[keep].copy()
    try:
        merged = g.merge(b2, on="seed_id", how="left")
        return merged
    except Exception:
        return g
