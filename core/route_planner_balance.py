from __future__ import annotations

"""Step 9: Route Planner balancing recommendations.

This module produces *actionable* recommendations based on Step 8 outputs.

We do NOT solve a VRP here. We provide deterministic, explainable guidance:
  - If a polygon is OVER capacity, try to offload work to neighboring polygons
    with spare minutes ("Neighbor Help")
  - If a polygon is severely overloaded (>= 150% utilized) OR cannot be
    resolved by neighbor help, recommend splitting the route (add vehicle).

Important constraints / design choices
-------------------------------------
* Step 8 produces aggregated demand per polygon. We don't have stop-level
  assignment yet, so transfers are estimates in minutes and estimated stops.
* Neighbor relationships are computed from polygon geometry adjacency and/or
  centroid distance within a configured radius.
* The output is meant to be consumed by later modules (UI visualization and
  route planner). It's kept tidy and stable.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import math

import numpy as np
import pandas as pd


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance (km) between two WGS84 points."""
    r = 6371.0088
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dlat = p2 - p1
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlon / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return float(r * c)


@dataclass
class BalancePolicy:
    neighbor_radius_km: float = 5.0
    neighbor_expand_pct: float = 0.25
    neighbor_max_neighbors: int = 5
    transfer_max_share_of_neighbor_spare: float = 0.80
    transfer_min_minutes: float = 5.0
    split_threshold_pct: float = 150.0


def _get_policy(settings: Any) -> BalancePolicy:
    return BalancePolicy(
        neighbor_radius_km=float(getattr(settings, "planner_neighbor_radius_km", 5.0) or 5.0),
        neighbor_expand_pct=float(getattr(settings, "planner_neighbor_expand_pct", 0.25) or 0.25),
        neighbor_max_neighbors=int(getattr(settings, "planner_neighbor_max_neighbors", 5) or 5),
        transfer_max_share_of_neighbor_spare=float(getattr(settings, "planner_transfer_max_share_of_neighbor_spare", 0.80) or 0.80),
        transfer_min_minutes=float(getattr(settings, "planner_transfer_min_minutes", 5.0) or 5.0),
        split_threshold_pct=float(getattr(settings, "planner_split_threshold_pct", 150.0) or 150.0),
    )


def _neighbors_from_polygons(
    polys_gdf,
    *,
    radius_km: float,
    max_neighbors: int,
) -> Dict[str, List[Tuple[str, float, bool]]]:
    """Return adjacency list: seed_id -> [(neighbor_seed_id, dist_km, touches)].

    Uses brute-force O(n^2) (fine for typical polygon counts).
    Neighbor if:
      - geometries touch/intersect, OR
      - centroid distance <= radius_km
    """
    if polys_gdf is None or len(polys_gdf) == 0:
        return {}

    gdf = polys_gdf.copy()
    if "seed_id" not in gdf.columns:
        # fall back to index
        gdf["seed_id"] = gdf.index.astype(str)
    gdf["seed_id"] = gdf["seed_id"].astype(str)

    # centroids in EPSG:4326
    try:
        cent = gdf.geometry.centroid
    except Exception:
        cent = gdf.geometry
    gdf["_clat"] = cent.y.astype(float)
    gdf["_clon"] = cent.x.astype(float)

    ids = gdf["seed_id"].tolist()
    geom = gdf.geometry.tolist()
    lat = gdf["_clat"].tolist()
    lon = gdf["_clon"].tolist()

    neigh: Dict[str, List[Tuple[str, float, bool]]] = {sid: [] for sid in ids}

    n = len(ids)
    for i in range(n):
        for j in range(i + 1, n):
            touches = False
            try:
                touches = bool(geom[i].touches(geom[j]) or geom[i].intersects(geom[j]))
            except Exception:
                touches = False

            d = _haversine_km(lat[i], lon[i], lat[j], lon[j])
            if touches or (d <= float(radius_km)):
                neigh[ids[i]].append((ids[j], d, touches))
                neigh[ids[j]].append((ids[i], d, touches))

    # sort and limit
    out: Dict[str, List[Tuple[str, float, bool]]] = {}
    for sid, lst in neigh.items():
        lst2 = sorted(lst, key=lambda t: (0 if t[2] else 1, t[1]))  # touches first, then distance
        out[sid] = lst2[: int(max_neighbors)]
    return out


def compute_balance_recommendations(
    *,
    planner_load: pd.DataFrame,
    polygons,
    polygon_set: str,
    timeframe_id: str,
    timeframe_label: str,
    settings: Any,
    logger=None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute balancing recommendations.

    Returns
    -------
    recs_df:
        One row per suggested action (transfer or add route).
    summary_df:
        One row per polygon summarizing overload, transfers, and route needs.
    """

    if planner_load is None or len(planner_load) == 0:
        return pd.DataFrame(), pd.DataFrame()

    pol = _get_policy(settings)

    df = planner_load.copy()
    df["seed_id"] = df["seed_id"].astype(str)
    df["polygon_set"] = str(polygon_set)
    df["timeframe_id"] = str(timeframe_id)
    df["timeframe_label"] = str(timeframe_label)

    # minutes per stop proxy
    stops = pd.to_numeric(df.get("avg_stops_per_day", 0.0), errors="coerce").fillna(0.0)
    total = pd.to_numeric(df.get("total_load_min", 0.0), errors="coerce").fillna(0.0)
    mps = np.where(stops.to_numpy() > 0, (total / stops).to_numpy(), np.nan)
    df["minutes_per_stop"] = mps

    df["available_operational_min"] = pd.to_numeric(df.get("available_operational_min", 0.0), errors="coerce").fillna(0.0)
    df["spare_min"] = pd.to_numeric(df.get("spare_min", 0.0), errors="coerce").fillna(0.0)
    df["over_min"] = pd.to_numeric(df.get("over_min", 0.0), errors="coerce").fillna(0.0)
    df["utilization_pct_available"] = pd.to_numeric(df.get("utilization_pct_available", np.nan), errors="coerce")

    # neighbor graph
    neigh = _neighbors_from_polygons(polygons, radius_km=pol.neighbor_radius_km, max_neighbors=pol.neighbor_max_neighbors)
    if (not neigh) and (pol.neighbor_expand_pct > 0):
        # attempt expanded radius
        neigh = _neighbors_from_polygons(polygons, radius_km=pol.neighbor_radius_km * (1.0 + pol.neighbor_expand_pct), max_neighbors=pol.neighbor_max_neighbors)

    # mutable spare map for transfers
    spare_map: Dict[str, float] = {sid: float(v) for sid, v in zip(df["seed_id"].tolist(), df["spare_min"].tolist())}

    recs: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    # Process overloaded polygons (largest overload first)
    over_df = df[df["over_min"] > 0].copy().sort_values("over_min", ascending=False)

    for _, row in over_df.iterrows():
        sid = str(row["seed_id"])
        over_before = float(row["over_min"])
        remaining = over_before
        transferred_out = 0.0
        transfers_n = 0

        # candidate neighbors with spare
        cand = []
        for nid, dist_km, touches in neigh.get(sid, []):
            sp = float(spare_map.get(str(nid), 0.0) or 0.0)
            if sp <= 0:
                continue
            cand.append((str(nid), float(dist_km), bool(touches), sp))
        cand = sorted(cand, key=lambda t: (-t[3], t[1]))  # spare desc, then distance

        for nid, dist_km, touches, sp in cand:
            if remaining <= 0:
                break
            # limit transfer per neighbor to a share of its spare
            cap = float(sp) * float(pol.transfer_max_share_of_neighbor_spare)
            if cap <= 0:
                continue
            xfer = min(float(remaining), float(cap))
            if xfer < float(pol.transfer_min_minutes):
                continue

            # update remaining and spare maps
            remaining -= xfer
            spare_map[nid] = max(0.0, float(spare_map.get(nid, 0.0)) - xfer)
            transferred_out += xfer
            transfers_n += 1

            # stops estimate
            mps_val = row.get("minutes_per_stop")
            try:
                est_stops = float(xfer) / float(mps_val) if (mps_val is not None and float(mps_val) > 0) else np.nan
            except Exception:
                est_stops = np.nan

            recs.append(
                {
                    "polygon_set": polygon_set,
                    "timeframe_id": timeframe_id,
                    "timeframe_label": timeframe_label,
                    "action": "TRANSFER_TO_NEIGHBOR",
                    "from_seed_id": sid,
                    "to_seed_id": nid,
                    "transfer_min": float(xfer),
                    "transfer_stops_est": float(est_stops) if not (isinstance(est_stops, float) and math.isnan(est_stops)) else np.nan,
                    "over_min_before": over_before,
                    "over_min_remaining_est": float(max(0.0, remaining)),
                    "neighbor_dist_km": float(dist_km),
                    "neighbor_touches": int(bool(touches)),
                    "neighbor_spare_before": float(sp),
                    "icon": "swap",
                }
            )

        # Decide split-route recommendation
        util = row.get("utilization_pct_available")
        util_val = float(util) if util is not None and not (isinstance(util, float) and math.isnan(util)) else np.nan
        severe = bool((util_val is not np.nan) and (util_val >= float(pol.split_threshold_pct)))
        unresolved = float(max(0.0, remaining))

        add_routes = 0
        if severe or unresolved > 0:
            avail = float(row.get("available_operational_min") or 0.0)
            if avail > 0:
                routes_needed = int(math.ceil(float(row.get("total_load_min") or 0.0) / avail))
                add_routes = max(1, routes_needed - 1)
            else:
                add_routes = 1
            recs.append(
                {
                    "polygon_set": polygon_set,
                    "timeframe_id": timeframe_id,
                    "timeframe_label": timeframe_label,
                    "action": "ADD_ROUTE",
                    "from_seed_id": sid,
                    "to_seed_id": None,
                    "recommended_additional_routes": int(add_routes),
                    "over_min_before": over_before,
                    "over_min_remaining_est": unresolved,
                    "utilization_pct_available": util_val,
                    "icon": "truck_2x" if add_routes == 1 else "truck_multi",
                }
            )

        summary_rows.append(
            {
                "polygon_set": polygon_set,
                "timeframe_id": timeframe_id,
                "timeframe_label": timeframe_label,
                "seed_id": sid,
                "over_min": over_before,
                "transferred_out_min": float(transferred_out),
                "unresolved_over_min_est": unresolved,
                "transfer_actions": int(transfers_n),
                "recommended_additional_routes": int(add_routes),
                "severe_overload": int(severe),
            }
        )

    # Include under-capacity summary rows too
    under_df = df[df["over_min"] <= 0].copy()
    for _, row in under_df.iterrows():
        sid = str(row["seed_id"])
        summary_rows.append(
            {
                "polygon_set": polygon_set,
                "timeframe_id": timeframe_id,
                "timeframe_label": timeframe_label,
                "seed_id": sid,
                "over_min": 0.0,
                "transferred_out_min": 0.0,
                "unresolved_over_min_est": 0.0,
                "transfer_actions": 0,
                "recommended_additional_routes": 0,
                "severe_overload": 0,
            }
        )

    recs_df = pd.DataFrame(recs)
    summary_df = pd.DataFrame(summary_rows)
    if len(summary_df):
        summary_df["seed_id"] = summary_df["seed_id"].astype(str)
        summary_df = summary_df.sort_values(["polygon_set", "timeframe_id", "over_min"], ascending=[True, True, False])

    return recs_df, summary_df



def merge_planner_balance_into_polys(polys_gdf, balance_summary: pd.DataFrame):
    """Merge Step 9 balance summary columns into polygon GeoDataFrame."""
    if polys_gdf is None or len(polys_gdf) == 0:
        return polys_gdf
    if balance_summary is None or len(balance_summary) == 0:
        return polys_gdf

    gdf = polys_gdf.copy()
    df = balance_summary.copy()

    if 'seed_id' not in gdf.columns:
        gdf['seed_id'] = gdf.index.astype(str)
    gdf['seed_id'] = gdf['seed_id'].astype(str)
    if 'seed_id' not in df.columns:
        df['seed_id'] = df.index.astype(str)
    df['seed_id'] = df['seed_id'].astype(str)

    keep = [
        'seed_id',
        'over_min',
        'transferred_out_min',
        'unresolved_over_min_est',
        'transfer_actions',
        'recommended_additional_routes',
        'severe_overload',
    ]
    keep = [c for c in keep if c in df.columns]
    df2 = df[keep].copy()

    try:
        out = gdf.merge(df2, on='seed_id', how='left')
    except Exception:
        out = gdf.join(df2.set_index('seed_id'), on='seed_id')

    for c in ['over_min','transferred_out_min','unresolved_over_min_est']:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors='coerce').fillna(0.0)
    for c in ['transfer_actions','recommended_additional_routes','severe_overload']:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors='coerce').fillna(0).astype(int)

    return out
