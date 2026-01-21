from __future__ import annotations

"""MegaCOG seed generation.

This is a pragmatic implementation intended for very large datasets:

1) For each day, determine an approximate number of COGs using the chosen
   capacity metric (stops or pieces) and the configured COG capacity.
2) Fit a lightweight KMeans (MiniBatch where appropriate) on that day's points
   (in meters) to obtain daily COG centers.
3) Consolidate daily COG centers across days into MegaCOGs using a radius
   (converted from minutes to meters using a representative median speed).
4) Produce exactly k_target seeds (unless there are fewer points than k_target)
   and snap each seed to the nearest demand point.

Notes:
 - The UI can express radii either in **minutes** (legacy) or **km** (new).
   If km is provided, we treat it as a Euclidean radius and skip speed-based
   conversion. If only minutes are provided, we convert minutes -> meters using
   a representative median speed.
 - This module intentionally avoids O(N^2) clustering to remain usable with
   millions of points.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import math
import numpy as np
import pandas as pd
import geopandas as gpd

from shapely.geometry import Point
from .polygons import _alpha_shape_polygon

from sklearn.cluster import KMeans, MiniBatchKMeans, DBSCAN
from sklearn.neighbors import NearestNeighbors


@dataclass(frozen=True)
class MegaCOGParams:
    k_target: int
    capacity_value: float
    # Radius controls:
    # - If *_km > 0, that Euclidean radius (km) is used directly.
    # - Otherwise *_min is converted minutes -> meters using med_speed_kmh.
    radius_min: float
    megacog_radius_min: float
    metric: str  # "stops" or "pieces"
    med_speed_kmh: float
    radius_km: float = 0.0
    megacog_radius_km: float = 0.0
    per_day_point_cap: int = 5000
    total_point_cap: int = 200_000

    @property
    def radius_m(self) -> float:
        if float(self.radius_km or 0.0) > 0.0:
            return float(self.radius_km) * 1000.0
        return (float(self.radius_min) / 60.0) * max(float(self.med_speed_kmh), 5.0) * 1000.0

    @property
    def megacog_radius_m(self) -> float:
        if float(self.megacog_radius_km or 0.0) > 0.0:
            return float(self.megacog_radius_km) * 1000.0
        return (float(self.megacog_radius_min) / 60.0) * max(float(self.med_speed_kmh), 5.0) * 1000.0

def compute_megacog_centers(
    work: gpd.GeoDataFrame,
    params: "MegaCOGParams",
    metric: str,
    num_megacogs: int = 10,
    logger: Optional[logging.Logger] = None,
) -> tuple[np.ndarray, float]:
    """Compute stable MegaCOG center points (in EPSG:3857)."""
    if work is None or len(work) == 0:
        return np.zeros((0, 2), dtype=float), float(getattr(params, "megacog_radius_m", 0.0))

    metric = str(metric)
    if metric in work.columns:
        w_work = np.asarray(work[metric], dtype=float)
    else:
        w_work = np.ones(len(work), dtype=float)
    w_work = np.nan_to_num(w_work, nan=1.0, posinf=1.0, neginf=1.0)
    w_work = np.clip(w_work, 1.0, None)

    X_work, _ = _to_xy_m(work)

    daily_centers = []
    daily_weights = []
    if "dow" in work.columns:
        dow_vals = work["dow"].to_numpy()
        for dow in range(7):
            m = (dow_vals == dow)
            if not m.any():
                continue
            Xd = X_work[m]
            wd = w_work[m]
            wsum = float(wd.sum())
            if wsum <= 0:
                continue
            c = (Xd * wd[:, None]).sum(axis=0) / wsum
            daily_centers.append(c)
            daily_weights.append(wsum)
    else:
        wsum = float(w_work.sum())
        if wsum > 0:
            c = (X_work * w_work[:, None]).sum(axis=0) / wsum
            daily_centers.append(c)
            daily_weights.append(wsum)

    if not daily_centers:
        # Fallback: unweighted centroid
        c = X_work.mean(axis=0)
        daily_centers = [c]
        daily_weights = [float(len(X_work))]

    X_daily = np.vstack(daily_centers)
    w_daily = np.asarray(daily_weights, dtype=float)

    k_megacogs = int(max(1, min(int(num_megacogs), len(X_daily))))
    mega_centers = _cluster_weighted(X_daily, w_daily, k_megacogs)
    mega_eps = float(getattr(params, "megacog_radius_m", 0.0))

    if logger is not None:
        logger.info(f"Computed MegaCOG proto centers: k={k_megacogs} eps~{mega_eps:.0f}m")

    return mega_centers, mega_eps


def build_proto_regions(
    work: gpd.GeoDataFrame,
    aoi_poly,
    params: "MegaCOGParams",
    metric: str,
    num_megacogs: int = 10,
    logger: Optional[logging.Logger] = None,
) -> gpd.GeoDataFrame:
    """Build proto-regions as planar Voronoi cells of MegaCOG centers clipped to the AOI."""
    from .polygons import planar_voronoi_polygons

    mega_centers_xy, _eps = compute_megacog_centers(
        work=work,
        params=params,
        metric=metric,
        num_megacogs=num_megacogs,
        logger=logger,
    )
    k = int(len(mega_centers_xy))
    if k <= 0:
        return gpd.GeoDataFrame({"proto_id": [], "geometry": []}, geometry="geometry", crs="EPSG:4326")

    # Convert to WGS84 points
    pts = _centers_to_wgs84(mega_centers_xy)
    centers_gdf = gpd.GeoDataFrame(
        {"seed_id": [f"P{i}" for i in range(k)], "geometry": pts},
        geometry="geometry",
        crs="EPSG:4326",
    )

    if k == 1:
        # Single region = whole AOI
        return gpd.GeoDataFrame(
            {"proto_id": [0], "geometry": [aoi_poly]},
            geometry="geometry",
            crs="EPSG:4326",
        )

    proto = planar_voronoi_polygons(centers_gdf[["seed_id", "geometry"]], aoi_poly)
    # Recover proto_id from seed_id 'P#'
    proto["proto_id"] = proto["seed_id"].str.replace("P", "", regex=False).astype(int)
    proto = proto[["proto_id", "geometry"]].copy()
    proto = proto.set_geometry("geometry")
    proto.crs = "EPSG:4326"

    return proto

def build_proto_polygons(
    points: gpd.GeoDataFrame,
    proto_centers_xy: np.ndarray,
    clip_poly: Optional[Polygon] = None,
    radius_m: float = 2400.0,
    buffer_m: float = 200.0,
    logger: Optional[logging.Logger] = None,
) -> dict:
    """Construct proto-polygons (proto-regions) from MegaCOG centers + reference points.

    Goal: keep split/balance bounded to a demand-driven proto-region so territories don't
    'explode' across the AOI.

    Steps (metric space):
      1) Project demand reference points to a metric CRS.
      2) Assign each point to the nearest proto center.
      3) Build a concave hull (alpha shape) per proto (fallback to convex/buffer).
      4) Clip proto polygons to AOI (clip_poly) and *fill any AOI gaps* by assigning
         leftover areas to the nearest proto center (belt-and-suspenders).

    Returns:
      dict[int, shapely Polygon] in EPSG:4326, mapping proto_id -> polygon.
    """
    if points is None or len(points) == 0 or proto_centers_xy is None or len(proto_centers_xy) == 0:
        return {}

    # Project points to metric CRS
    X_pts, pts_m = _to_xy_m(points)
    centers = np.asarray(proto_centers_xy, dtype=float)

    # Assign points to nearest center
    if len(centers) == 1:
        lbl = np.zeros(len(X_pts), dtype=int)
    else:
        d2 = ((X_pts[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        lbl = d2.argmin(axis=1).astype(int)

    clip_m = None
    if clip_poly is not None:
        try:
            clip_m = gpd.GeoSeries([clip_poly], crs="EPSG:4326").to_crs(pts_m.crs).iloc[0]
        except Exception:
            clip_m = None

    polys_m = []
    for pid in range(len(centers)):
        msk = (lbl == pid)
        pts_xy = X_pts[msk]
        if len(pts_xy) >= 4:
            r = float(radius_m)
            r = max(600.0, min(12000.0, r))
            poly_m = _alpha_shape_polygon(pts_xy, radius_m=r)
            if poly_m is None or poly_m.is_empty:
                # Fallback to convex hull
                poly_m = gpd.GeoSeries(gpd.points_from_xy(pts_xy[:, 0], pts_xy[:, 1]), crs=pts_m.crs).unary_union.convex_hull
            if buffer_m and buffer_m > 0:
                poly_m = poly_m.buffer(float(buffer_m))
        else:
            # Too few points: use a buffer around the center
            cx, cy = centers[pid]
            poly_m = Point(float(cx), float(cy)).buffer(float(max(radius_m * 0.6, 400.0)))

        if clip_m is not None and not poly_m.is_empty:
            try:
                poly_m = poly_m.intersection(clip_m)
            except Exception:
                pass

        polys_m.append(poly_m)

    # Fill AOI gaps so proto-regions cover the full AOI (prevents 'proto explosion' later)
    if clip_m is not None:
        try:
            from shapely.ops import unary_union

            union_m = unary_union([p for p in polys_m if p is not None and not p.is_empty])
            leftover_m = clip_m.difference(union_m) if union_m is not None else clip_m
            if leftover_m is not None and not leftover_m.is_empty:
                parts = list(leftover_m.geoms) if hasattr(leftover_m, "geoms") else [leftover_m]
                for part in parts:
                    if part is None or part.is_empty:
                        continue
                    rp = part.representative_point()
                    d2 = (centers[:, 0] - rp.x) ** 2 + (centers[:, 1] - rp.y) ** 2
                    tgt = int(np.argmin(d2))
                    polys_m[tgt] = polys_m[tgt].union(part)
        except Exception as e:
            if logger:
                try:
                    logger.warn(f"ProtoPolygon gap-fill failed: {e}")
                except Exception:
                    pass

    # Reproject to EPSG:4326
    try:
        polys_ll = gpd.GeoSeries(polys_m, crs=pts_m.crs).to_crs("EPSG:4326")
    except Exception:
        polys_ll = gpd.GeoSeries(polys_m, crs=pts_m.crs)

    # Clean invalids
    try:
        polys_ll = polys_ll.buffer(0)
    except Exception:
        pass

    out = {}
    for pid, geom in enumerate(list(polys_ll)):
        if geom is None or geom.is_empty:
            continue
        if clip_poly is not None:
            try:
                geom = geom.intersection(clip_poly)
            except Exception:
                pass
        out[int(pid)] = geom

    if logger:
        try:
            logger.info(f"ProtoPolygon construction: built {len(out)} proto-regions")
        except Exception:
            pass
    gdf = gpd.GeoDataFrame({"proto_id": list(out.keys())}, geometry=list(out.values()), crs="EPSG:4326")
    return gdf



def _metric_weights(points: gpd.GeoDataFrame, metric: str) -> np.ndarray:
    if metric == "pieces" and "pieces" in points.columns:
        w = pd.to_numeric(points["pieces"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        return np.clip(w, 1.0, None)
    return np.ones(len(points), dtype=float)


def _to_xy_m(points: gpd.GeoDataFrame) -> Tuple[np.ndarray, gpd.GeoDataFrame]:
    pts_m = points.to_crs(3857)
    X = np.column_stack([pts_m.geometry.x.to_numpy(), pts_m.geometry.y.to_numpy()])
    return X, pts_m


def _kmeans_centers_with_weights(X: np.ndarray, w: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """KMeans centers plus per-center summed weights.

    We use these weights later when compressing/expanding MegaCOGs so that
    high-demand regions receive more territory seeds.
    """
    k = int(max(1, min(k, len(X))))
    if len(X) <= k:
        # One point per center
        w_out = np.asarray(w, dtype=float).copy()
        if w_out.size != len(X):
            w_out = np.ones(len(X), dtype=float)
        return X.copy(), w_out

    if len(X) >= 4000:
        km = MiniBatchKMeans(n_clusters=k, random_state=42, batch_size=2048, n_init=3)
        km.fit(X, sample_weight=w)
    else:
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        km.fit(X, sample_weight=w)

    centers = km.cluster_centers_
    try:
        labels = km.labels_
        w_in = np.asarray(w, dtype=float)
        w_cent = np.zeros(k, dtype=float)
        for lab in range(k):
            m = (labels == lab)
            if m.any():
                w_cent[lab] = float(w_in[m].sum())
            else:
                w_cent[lab] = 1.0
        w_cent = np.clip(w_cent, 1.0, None)
    except Exception:
        w_cent = np.ones(k, dtype=float)

    return centers, w_cent


def _kmeans_centers(X: np.ndarray, w: np.ndarray, k: int) -> np.ndarray:
    centers, _w = _kmeans_centers_with_weights(X, w, k)
    return centers


def _centers_to_wgs84(centers_3857: np.ndarray) -> List[Point]:
    g = gpd.GeoDataFrame(geometry=[Point(float(x), float(y)) for x, y in centers_3857], crs="EPSG:3857")
    g = g.to_crs("EPSG:4326")
    return list(g.geometry.values)


def _snap_to_nearest(
    points_wgs84: gpd.GeoDataFrame,
    X_3857: np.ndarray,
    centers_3857: np.ndarray,
    snap_limit_n: int = 250_000,
    k_neigh: int = 10,
) -> List[Point]:
    """Return geometries for centers.

    If the demand point cloud is very large, snapping can be expensive and offers
    limited practical benefit. In that case we return the transformed center
    points directly.
    """
    if len(points_wgs84) == 0:
        return []
    if len(X_3857) > int(snap_limit_n):
        return _centers_to_wgs84(centers_3857)
    # Important: ensure unique snapped points to avoid seed collapse when later snapping
    # to network nodes (a common cause of "monster" territories).
    n_neighbors = int(max(1, min(int(k_neigh), len(X_3857))))
    nn = NearestNeighbors(n_neighbors=n_neighbors, algorithm="kd_tree")
    nn.fit(X_3857)
    _, idx = nn.kneighbors(centers_3857)

    used: set[int] = set()
    out: List[Point] = []
    for row in idx:
        chosen = None
        for ii in row:
            ii = int(ii)
            if ii not in used:
                chosen = ii
                break
        if chosen is None:
            chosen = int(row[0])
        used.add(chosen)
        out.append(points_wgs84.geometry.iloc[chosen])
    # NOTE: `out` is a simple list of snapped demand-point geometries.
    # Downstream code assigns proto_id separately by comparing snapped seed
    # positions to the MegaCOG centers. Returning a list here keeps the
    # function consistent with its signature and avoids accidental attempts
    # to treat `out` as a dict.
    return out


def build_megacog_seeds(
    points: gpd.GeoDataFrame,
    params: MegaCOGParams,
) -> gpd.GeoDataFrame:
    """Build MegaCOG seed points.

    Parameters
    ----------
    points:
        Aggregated visit points with at least geometry + fecha_key and optionally pieces.
    params:
        MegaCOGParams defining k_target and clustering radii.
    """

    if points is None or points.empty:
        return gpd.GeoDataFrame({"seed_id": [], "geometry": []}, geometry="geometry", crs="EPSG:4326")

    k_target = int(max(1, params.k_target))
    k_target = int(min(k_target, len(points)))

    # Cap total points to keep the daily loop bounded.
    work = points
    if len(work) > params.total_point_cap:
        # Weighted sampling to preserve high-demand locations
        w_all = _metric_weights(work, params.metric)
        p = w_all / max(w_all.sum(), 1e-9)
        idx = np.random.RandomState(42).choice(len(work), size=params.total_point_cap, replace=False, p=p)
        work = work.iloc[idx].copy()

    if "fecha_key" not in work.columns:
        # No per-day logic possible; fall back to global weighted KMeans
        X, _pts_m = _to_xy_m(work)
        w = _metric_weights(work, params.metric)
        centers = _kmeans_centers(X, w, k_target)
        snapped = _snap_to_nearest(work, X, centers)
        return gpd.GeoDataFrame(
            {"seed_id": [f"T{i+1}" for i in range(len(snapped))], "geometry": snapped},
            geometry="geometry",
            crs="EPSG:4326",
        )

    metric = params.metric
    cap = float(params.capacity_value) if params.capacity_value and params.capacity_value > 0 else None
    if cap is None:
        # Derive cap from average demand and k_target
        if metric == "pieces" and "pieces" in work.columns:
            total = float(pd.to_numeric(work["pieces"], errors="coerce").fillna(0.0).sum())
        else:
            total = float(len(work))
        days = int(work["fecha_key"].nunique()) if "fecha_key" in work.columns else 1
        avg = total / max(days, 1)
        cap = max(1.0, avg / max(k_target, 1))

    # Daily COG centers
    daily_centers: List[np.ndarray] = []
    daily_weights: List[np.ndarray] = []
    day_sums = None
    if metric == "pieces" and "pieces" in work.columns:
        day_sums = work.groupby("fecha_key")["pieces"].sum()
    else:
        day_sums = work.groupby("fecha_key").size()

    for day, total_d in day_sums.items():
        sub = work.loc[work["fecha_key"] == day]
        if sub.empty:
            continue

        # Limit per-day points
        if len(sub) > params.per_day_point_cap:
            w_sub_all = _metric_weights(sub, metric)
            p = w_sub_all / max(w_sub_all.sum(), 1e-9)
            idx = np.random.RandomState(42).choice(len(sub), size=params.per_day_point_cap, replace=False, p=p)
            sub = sub.iloc[idx].copy()

        k_day = int(max(1, math.ceil(float(total_d) / max(cap, 1e-9))))
        k_day = int(min(k_day, 120))

        X_day, _ = _to_xy_m(sub)
        w_day = _metric_weights(sub, metric)
        centers, w_cent = _kmeans_centers_with_weights(X_day, w_day, k_day)
        daily_centers.append(centers)
        daily_weights.append(w_cent)

    if not daily_centers:
        # Fall back to global
        X, _pts_m = _to_xy_m(work)
        w = _metric_weights(work, metric)
        centers = _kmeans_centers(X, w, k_target)
        snapped = _snap_to_nearest(work, X, centers)
        return gpd.GeoDataFrame({"seed_id": [f"T{i+1}" for i in range(len(snapped))], "geometry": snapped}, geometry="geometry", crs="EPSG:4326")

    C = np.vstack(daily_centers)
    wC = np.concatenate(daily_weights) if len(daily_weights) else np.ones(len(C), dtype=float)

    # Consolidate into MegaCOGs via radius-based clustering
    mega_eps = float(params.megacog_radius_m) if params.megacog_radius_min else float(max(params.radius_m * 2.0, 350.0))
    mega_eps = float(max(250.0, min(mega_eps, 10_000.0)))

    labels = DBSCAN(eps=mega_eps, min_samples=2).fit_predict(C)

    # Compute cluster centroids
    centers_list: List[np.ndarray] = []
    centers_wlist: List[float] = []
    for lab in sorted(set(labels)):
        if lab == -1:
            continue
        pts = C[labels == lab]
        if len(pts):
            centers_list.append(np.average(pts, axis=0, weights=wC[labels == lab]))
            try:
                centers_wlist.append(float(np.sum(wC[labels == lab])))
            except Exception:
                centers_wlist.append(float(len(pts)))

    if not centers_list:
        centers_list = [np.average(C, axis=0, weights=wC)]
        centers_wlist = [float(np.sum(wC))]

    mega_centers = np.vstack(centers_list)
    mega_weights = np.asarray(centers_wlist, dtype=float) if len(centers_wlist) else np.ones(len(mega_centers), dtype=float)
    mega_weights = np.clip(mega_weights, 1.0, None)

    # ------------------------------------------------------------------
    # Region-stratified territory seeds
    #
    # The previous approach compressed/expanded MegaCOG centers globally
    # with KMeans. In highly skewed demand landscapes (dense core + sparse
    # periphery), this can allocate *too many* centers to the core and leave
    # entire MegaCOG regions with too few (or zero) territory seeds.
    # That pattern is a key driver of "monster" territories.
    #
    # New approach:
    #   1) Keep MegaCOGs as demand regions (DBSCAN clusters).
    #   2) Allocate k_target seeds across MegaCOGs proportionally to their
    #      weight, with a minimum of 1 seed per MegaCOG.
    #   3) Within each MegaCOG, run weighted KMeans on nearby demand points
    #      to produce the allocated number of territory seeds.
    #
    # This keeps seeds distributed across the AOI's demand regions and
    # dramatically reduces the chance of a single territory swallowing most
    # of the AOI.
    # ------------------------------------------------------------------

    # Work points in meters (for local KMeans)
    X_work, _ = _to_xy_m(work)
    w_work = _metric_weights(work, metric)

    # Allocate k per MegaCOG based on weights (min 1 each)
    wm = mega_weights.astype(float)
    wm = np.clip(wm, 1e-6, None)
    wm_norm = wm / float(wm.sum())
    raw = wm_norm * float(k_target)
    base = np.floor(raw).astype(int)
    base = np.maximum(base, 1)

    # Adjust to sum exactly to k_target
    # Add remaining based on largest fractional remainders
    rem = raw - np.floor(raw)
    while int(base.sum()) < int(k_target):
        i = int(np.argmax(rem))
        base[i] += 1
        rem[i] = 0.0
    # Remove extra from the smallest weights (but keep >=1)
    if int(base.sum()) > int(k_target):
        order = np.argsort(wm_norm)  # smallest first
        j = 0
        while int(base.sum()) > int(k_target) and j < len(order):
            i = int(order[j])
            if base[i] > 1:
                base[i] -= 1
            else:
                j += 1

    k_alloc = base.astype(int)

    # Build territory seed centers per MegaCOG
    seed_centers_list: List[np.ndarray] = []
    # local radius for selecting points near each MegaCOG center
    local_r = float(max(mega_eps, float(params.megacog_radius_m))) * 1.25
    local_r = float(max(400.0, min(local_r, 20_000.0)))

    for i, (mc, ki) in enumerate(zip(mega_centers, k_alloc)):
        ki = int(max(1, ki))
        dx = X_work[:, 0] - float(mc[0])
        dy = X_work[:, 1] - float(mc[1])
        dist = np.hypot(dx, dy)
        m = dist <= local_r
        if int(m.sum()) < ki:
            # If the MegaCOG neighborhood is under-sampled, take the nearest
            # points to this MegaCOG center.
            take = int(min(len(X_work), max(ki * 50, ki * 10, 250)))
            idx = np.argsort(dist)[:take]
            X_local = X_work[idx]
            w_local = w_work[idx]
        else:
            X_local = X_work[m]
            w_local = w_work[m]

        centers_i, _w_i = _kmeans_centers_with_weights(X_local, w_local, ki)
        seed_centers_list.append(centers_i)

    seed_centers = np.vstack(seed_centers_list) if seed_centers_list else mega_centers.copy()

    # Safety: enforce exactly k_target if rounding/edge cases drift
    if len(seed_centers) != int(k_target):
        seed_centers = _kmeans_centers(X_work, w_work, k_target)

    # Optional separation based on COG radius (soft)
    sep = float(params.radius_m) if params.radius_min else 0.0
    if sep > 0 and len(seed_centers) > 1:
        kept: List[np.ndarray] = []
        for c in seed_centers:
            if not kept:
                kept.append(c)
                continue
            d2 = np.min([(float(c[0] - k[0]) ** 2 + float(c[1] - k[1]) ** 2) for k in kept])
            if math.sqrt(d2) >= 0.6 * sep:
                kept.append(c)
        if len(kept) >= 2:
            seed_centers = np.vstack(kept)
            if len(seed_centers) != int(k_target):
                seed_centers = _kmeans_centers(X_work, w_work, k_target)

    # Snap seeds to nearest (sampled) demand point. Using `work` rather than
    # the full points keeps snapping consistent with the local MegaCOG splits
    # and avoids "teleporting" a seed across regions.
    snapped = _snap_to_nearest(work, X_work, seed_centers)

    # Assign each seed to its nearest MegaCOG center so downstream steps can
    # constrain territories to proto-regions (MegaCOG Voronoi cells).
    try:
        snapped_gdf = gpd.GeoDataFrame({"geometry": snapped}, geometry="geometry", crs="EPSG:4326")
        snapped_xy, _ = _to_xy_m(snapped_gdf)
        d2 = ((snapped_xy[:, None, :] - mega_centers[None, :, :]) ** 2).sum(axis=2)
        proto_id = d2.argmin(axis=1).astype(int)
    except Exception:
        # Fallback: if anything goes wrong, leave proto_id unset (-1).
        proto_id = [-1] * len(snapped)

    seeds_gdf = gpd.GeoDataFrame(
        {
            "seed_id": [f"T{i+1}" for i in range(len(snapped))],
            "proto_id": proto_id,
            "geometry": snapped,
        },
        geometry="geometry",
        crs="EPSG:4326",
    )

    # Expose proto-region centers for downstream proto-polygon construction.
    # Stored in .attrs to avoid changing function signatures.
    try:
        proto_centers_xy = mega_centers

        # Fallback: if MegaCOG clustering collapses to a single center, build multiple proto regions
        # from the demand point cloud so we can clip Voronoi per-region and prevent polygons from
        # "exploding" across the full AOI.
        if proto_centers_xy is None or len(proto_centers_xy) < 2:
            k_proto = int(max(2, min(15, round(float(params.k_target)/3.0))))
            Xp, wp = X_work, w_work
            if Xp.shape[0] > 50000:
                rng = np.random.default_rng(42)
                idx = rng.choice(Xp.shape[0], size=50000, replace=False)
                Xp, wp = Xp[idx], wp[idx]
            proto_centers_xy = _kmeans_centers(Xp, wp, k_proto)

            # Re-assign proto_id for each seed against the fallback centers
            try:
                from sklearn.neighbors import NearestNeighbors
                seeds_xy, _seeds_m = _to_xy_m(seeds_gdf)
                nn = NearestNeighbors(n_neighbors=1, algorithm="auto").fit(proto_centers_xy)
                seeds_gdf["proto_id"] = nn.kneighbors(seeds_xy, return_distance=False).reshape(-1).astype(int)
            except Exception:
                pass

        seeds_gdf.attrs["proto_centers_xy"] = proto_centers_xy
        seeds_gdf.attrs["mega_centers_xy"] = mega_centers
        seeds_gdf.attrs["mega_eps_m"] = float(mega_eps)
        seeds_gdf.attrs["proto_centers_source"] = ("fallback_kmeans" if (mega_centers is None or len(mega_centers) < 2) else "megacog")
    except Exception:
        pass

    return seeds_gdf
