from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict, List, Tuple

import geopandas as gpd
import numpy as np

from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union

try:
    # shapely>=2
    from shapely.validation import make_valid  # type: ignore
except Exception:  # pragma: no cover
    make_valid = None  # type: ignore


def _geom_is_valid(geom) -> bool:
    """Return True if a geometry looks usable.

    Shapely validity checks can raise on badly-corrupted geometries; treat those
    as invalid. We also treat empty geometries as invalid.
    """
    if geom is None:
        return False
    try:
        if geom.is_empty:
            return False
        return bool(getattr(geom, "is_valid", True))
    except Exception:
        return False


@dataclass
class CleanupSettings:
    """Settings for polygon cleanup.

    Modes:
      - A: remove islands, merge tiny polygons, fill small holes
      - B: enforce AOI coverage, resolve overlaps, gap-fill, clip outside AOI
      - A&B: both
    """

    mode: str = "A&B"
    hole_fill_threshold_m2: float = 5_000.0
    tiny_polygon_merge_pct: float = 0.05
    # If None, a reasonable default is derived from the network Voronoi grid.
    simplify_tolerance_m: Optional[float] = None
    # Optional boundary smoothing (buffer in/out) applied in meter CRS.
    # This reduces the "stair-step" look from rasterized network Voronoi.
    smooth_buffer_m: Optional[float] = None
    smooth_iterations: int = 1


def _make_geoms_valid(g: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if g is None or g.empty:
        return g
    out = g.copy()
    # make_valid exists on shapely>=2; if not, fall back to buffer(0)
    fixed = []
    for geom in out.geometry:
        if geom is None:
            fixed.append(geom)
            continue
        try:
            gg = geom if geom.is_valid else geom.buffer(0)
        except Exception:
            gg = geom
        if make_valid is not None:
            try:
                if gg is not None and hasattr(gg, "is_valid") and not gg.is_valid:
                    gg = make_valid(gg)  # type: ignore
            except Exception:
                pass
        fixed.append(gg)
    out.geometry = fixed
    out = out[~out.geometry.is_empty].copy()
    return out

def _make_valid_single(g):
    """Best-effort geometry repair to reduce TopologyException failures."""
    if g is None:
        return None
    try:
        # Shapely >= 2
        from shapely import make_valid  # type: ignore
        g2 = make_valid(g)
    except Exception:
        g2 = g
    if g2 is None or getattr(g2, "is_empty", False):
        return g2
    if not _geom_is_valid(g2):
        try:
            g2 = g2.buffer(0)
        except Exception:
            pass
    return g2


def _safe_unary_union(geoms):
    """Robust unary_union wrapper.

    We prefer a slightly slower union over raising and aborting the whole cleanup.
    """
    if geoms is None:
        return None
    gs = [g for g in geoms if g is not None and not getattr(g, "is_empty", False)]
    if not gs:
        return None
    try:
        return unary_union(gs)
    except Exception:
        gs2 = [_make_valid_single(g) for g in gs]
        gs2 = [g for g in gs2 if g is not None and not getattr(g, "is_empty", False)]
        if not gs2:
            return None
        try:
            return unary_union(gs2)
        except Exception:
            # Last resort: sequential union with buffer(0) fallbacks
            out = gs2[0]
            for g in gs2[1:]:
                try:
                    out = out.union(g)
                except Exception:
                    try:
                        out = out.buffer(0).union(g.buffer(0))
                    except Exception:
                        pass
            return out



def _largest_component(geom):
    if geom is None or geom.is_empty:
        return geom, []
    if geom.geom_type == "Polygon":
        return geom, []
    if geom.geom_type == "MultiPolygon":
        parts = list(geom.geoms)
        parts = [p for p in parts if not p.is_empty]
        if not parts:
            return geom, []
        parts.sort(key=lambda x: x.area, reverse=True)
        return parts[0], parts[1:]
    return geom, []


def _shared_border_length(a, b) -> float:
    try:
        return float(a.boundary.intersection(b.boundary).length)
    except Exception:
        return 0.0


def _best_neighbor_id(piece, polys: gpd.GeoDataFrame, sindex, id_col: str) -> Optional[str]:
    if piece is None or piece.is_empty or polys is None or polys.empty:
        return None

    # candidates: anything whose bbox intersects piece bbox expanded slightly
    minx, miny, maxx, maxy = piece.bounds
    cand_idx = list(sindex.intersection((minx, miny, maxx, maxy)))
    candidates = polys.iloc[cand_idx] if cand_idx else polys

    best_id = None
    best_score = -1.0
    for _, row in candidates.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        score = _shared_border_length(piece, geom)
        if score > best_score:
            best_score = score
            best_id = str(row[id_col])

    if best_id is not None and best_score > 0:
        return best_id

    # fallback: centroid distance
    try:
        c = piece.centroid
        dmin = None
        for _, row in candidates.iterrows():
            geom = row.geometry
            if geom is None or geom.is_empty:
                continue
            d = float(c.distance(geom.centroid))
            if dmin is None or d < dmin:
                dmin = d
                best_id = str(row[id_col])
        return best_id
    except Exception:
        return best_id


def _fill_small_holes(poly: Polygon, threshold_m2: float) -> Polygon:
    if poly is None or poly.is_empty or poly.geom_type != "Polygon":
        return poly
    if not poly.interiors:
        return poly
    keep_holes = []
    for ring in poly.interiors:
        try:
            hole = Polygon(ring)
            if hole.area >= threshold_m2:
                keep_holes.append(ring)
        except Exception:
            keep_holes.append(ring)
    try:
        return Polygon(poly.exterior, keep_holes)
    except Exception:
        return poly


def cleanup_polygons(
    polys: gpd.GeoDataFrame,
    aoi_poly,
    id_col: str = "seed_id",
    settings: Optional[CleanupSettings] = None,
    utm_crs: Optional[str] = None,
    grid_resolution_m: Optional[float] = None,
    logger=None,
) -> gpd.GeoDataFrame:
    """Best-effort cleanup pipeline.

    - Clips outside AOI
    - Resolves overlaps
    - Fills AOI gaps (assigning to best neighbor)
    - Removes islands and reassigns them
    - Merges tiny polygons into a neighbor
    - Fills small holes
    - Optionally simplifies to reduce Voronoi "stair steps"

    Notes:
    - Operates in a meter CRS if utm_crs provided; otherwise uses Web Mercator for area thresholds.
    """

    if polys is None or polys.empty:
        return polys

    s = settings or CleanupSettings()
    mode = (s.mode or "A&B").strip().upper()
    do_a = (mode in ("A", "A&B", "AB", "A+B"))
    do_b = (mode in ("B", "A&B", "AB", "A+B"))

    out = polys.copy()
    if id_col not in out.columns:
        out[id_col] = [f"P{i+1}" for i in range(len(out))]
    out[id_col] = out[id_col].astype(str)

    out = _make_geoms_valid(out)

    # clip to AOI
    try:
        out.geometry = out.geometry.intersection(aoi_poly)
        out = out[~out.geometry.is_empty].copy()
    except Exception:
        pass

    # work in meter CRS for thresholds
    meter_crs = utm_crs or "EPSG:3857"
    out_m = out.to_crs(meter_crs)
    aoi_m = gpd.GeoSeries([aoi_poly], crs="EPSG:4326").to_crs(meter_crs).iloc[0]

    # --------------- A: islands + hole fill + tiny merge ---------------
    loose_parts: List[Tuple[str, Polygon]] = []
    if do_a:
        fixed = []
        for _, row in out_m.iterrows():
            main, extras = _largest_component(row.geometry)
            fixed.append(main)
            for ex in extras:
                loose_parts.append((str(row[id_col]), ex))
        out_m.geometry = fixed
        out_m = out_m[~out_m.geometry.is_empty].copy()

    # --------------- B: overlaps removal ---------------
    if do_b and not out_m.empty:
        # Keep overlaps with the larger polygon
        out_m["__area"] = out_m.geometry.area.astype(float)
        out_m = out_m.sort_values("__area", ascending=False).copy()
        assigned = None
        cleaned = []
        for _, row in out_m.iterrows():
            geom = row.geometry
            if assigned is not None and geom is not None and not geom.is_empty:
                try:
                    geom = geom.difference(assigned)
                except Exception:
                    pass
            if geom is None or geom.is_empty:
                continue
            cleaned.append((str(row[id_col]), geom, row.drop(labels=["geometry"]).to_dict()))
            assigned = geom if assigned is None else _safe_unary_union([assigned, geom])

        # rebuild
        rows = []
        for pid, geom, props in cleaned:
            props[id_col] = pid
            props["geometry"] = geom
            rows.append(props)
        out_m = gpd.GeoDataFrame(rows, geometry="geometry", crs=meter_crs)
        out_m = out_m.drop(columns=[c for c in ["__area"] if c in out_m.columns], errors="ignore")

    # --------------- Reassign loose parts (islands) ---------------
    if do_a and loose_parts and not out_m.empty:
        sindex = out_m.sindex
        add_map: Dict[str, List[Polygon]] = {}
        for _, part in loose_parts:
            bid = _best_neighbor_id(part, out_m, sindex, id_col)
            if bid is None:
                continue
            add_map.setdefault(bid, []).append(part)
        if add_map:
            new_geoms = []
            for _, row in out_m.iterrows():
                pid = str(row[id_col])
                geom = row.geometry
                if pid in add_map:
                    try:
                        geom = _safe_unary_union([geom] + add_map[pid])
                    except Exception:
                        pass
                new_geoms.append(geom)
            out_m.geometry = new_geoms

    # --------------- gap fill to enforce full AOI coverage ---------------
    if do_b and not out_m.empty:
        try:
            assigned = _safe_unary_union(list(out_m.geometry.values))
            gap = aoi_m.difference(assigned)
        except Exception:
            gap = None

        if gap is not None and not getattr(gap, "is_empty", True):
            gaps = list(gap.geoms) if gap.geom_type == "MultiPolygon" else [gap]
            sindex = out_m.sindex
            add_map: Dict[str, List[Polygon]] = {}
            for g in gaps:
                if g.is_empty:
                    continue
                bid = _best_neighbor_id(g, out_m, sindex, id_col)
                if bid is None:
                    continue
                add_map.setdefault(bid, []).append(g)
            if add_map:
                new_geoms = []
                for _, row in out_m.iterrows():
                    pid = str(row[id_col])
                    geom = row.geometry
                    if pid in add_map:
                        try:
                            geom = _safe_unary_union([geom] + add_map[pid])
                        except Exception:
                            pass
                    new_geoms.append(geom)
                out_m.geometry = new_geoms

    # --------------- merge tiny polygons ---------------
    if do_a and not out_m.empty:
        areas = out_m.geometry.area.astype(float).values
        med = float(np.median(areas)) if len(areas) else 0.0
        thr = float(s.tiny_polygon_merge_pct) * med
        if med > 0 and thr > 0:
            small_ids = out_m.loc[out_m.geometry.area.astype(float) < thr, id_col].astype(str).tolist()
            if small_ids:
                sindex = out_m.sindex
                keep_rows = []
                geom_by_id = {str(r[id_col]): r.geometry for _, r in out_m.iterrows()}
                for sid in small_ids:
                    piece = geom_by_id.get(sid)
                    if piece is None or piece.is_empty:
                        continue
                    # candidate neighbors: those touching
                    cand = out_m[out_m[id_col] != sid]
                    bid = _best_neighbor_id(piece, cand, cand.sindex, id_col)
                    if bid is None:
                        continue
                    try:
                        geom_by_id[bid] = _safe_unary_union([geom_by_id[bid], piece])
                        geom_by_id[sid] = None
                    except Exception:
                        pass
                # rebuild
                rows = []
                for _, row in out_m.iterrows():
                    pid = str(row[id_col])
                    geom = geom_by_id.get(pid)
                    if geom is None or getattr(geom, "is_empty", True):
                        continue
                    r = row.drop(labels=["geometry"]).to_dict()
                    r[id_col] = pid
                    r["geometry"] = geom
                    rows.append(r)
                out_m = gpd.GeoDataFrame(rows, geometry="geometry", crs=meter_crs)

    # --------------- fill small holes ---------------
    if do_a and not out_m.empty and float(s.hole_fill_threshold_m2) > 0:
        out_m.geometry = [
            _fill_small_holes(g, float(s.hole_fill_threshold_m2)) if g is not None and g.geom_type == "Polygon" else g
            for g in out_m.geometry
        ]

    # --------------- optional boundary smoothing (buffer in/out) ---------------
    # This targets the rasterized-grid "stair step" artifacts without requiring a finer grid.
    # We do this before simplify and then re-enforce coverage/overlap rules later.
    sbuf = s.smooth_buffer_m
    if sbuf is None and grid_resolution_m is not None:
        # conservative default: ~15% of grid resolution
        sbuf = float(grid_resolution_m) * 0.15
    try:
        sbuf = float(sbuf) if sbuf is not None else None
    except Exception:
        sbuf = None

    if sbuf is not None and sbuf > 0 and not out_m.empty:
        iters = int(getattr(s, "smooth_iterations", 1) or 1)
        iters = max(1, min(iters, 5))
        geoms = []
        for geom in out_m.geometry:
            g = geom
            g0 = geom  # keep original to avoid creating disjoint multipolygons
            if g is None or getattr(g, "is_empty", True):
                geoms.append(g)
                continue
            try:
                for _ in range(iters):
                    # buffer out then in (closing) smooths orthogonal jagged edges
                    g_try = g.buffer(sbuf).buffer(-sbuf)
                    # Smoothing can "pinch" narrow connectors and turn a single polygon
                    # into a MultiPolygon (territory appears as two separate polygons).
                    # In that case, keep the pre-smoothing geometry to preserve connectivity.
                    if getattr(g_try, "geom_type", "") == "MultiPolygon":
                        g_try = g  # revert this iteration
                    g = g_try
            except Exception:
                pass
            # Final guard: never return MultiPolygon from smoothing
            if getattr(g, "geom_type", "") == "MultiPolygon":
                g = g0
            geoms.append(g)
        out_m.geometry = geoms
        out_m = _make_geoms_valid(out_m)

    # --------------- optional simplify (reduces stair-step artifacts) ---------------
    tol = s.simplify_tolerance_m
    if tol is None and grid_resolution_m is not None:
        # default simplify is intentionally conservative; cleanup will still enforce AOI coverage.
        tol = float(grid_resolution_m) * 0.25
    if tol is not None and tol > 0 and not out_m.empty:
        try:
            out_m.geometry = out_m.geometry.simplify(tolerance=float(tol), preserve_topology=True)
        except Exception:
            pass

    # --------------- final enforce: clip, resolve overlaps, gap fill (safety) ---------------
    if do_b and not out_m.empty:
        try:
            out_m.geometry = out_m.geometry.intersection(aoi_m)
            out_m = out_m[~out_m.geometry.is_empty].copy()
        except Exception:
            pass

        # overlaps again
        out_m["__area"] = out_m.geometry.area.astype(float)
        out_m = out_m.sort_values("__area", ascending=False).copy()
        assigned = None
        cleaned = []
        for _, row in out_m.iterrows():
            geom = row.geometry
            if assigned is not None and geom is not None and not geom.is_empty:
                try:
                    geom = geom.difference(assigned)
                except Exception:
                    pass
            if geom is None or geom.is_empty:
                continue
            cleaned.append((str(row[id_col]), geom, row.drop(labels=["geometry"]).to_dict()))
            assigned = geom if assigned is None else _safe_unary_union([assigned, geom])

        rows = []
        for pid, geom, props in cleaned:
            props[id_col] = pid
            props["geometry"] = geom
            rows.append(props)
        out_m = gpd.GeoDataFrame(rows, geometry="geometry", crs=meter_crs)
        out_m = out_m.drop(columns=["__area"], errors="ignore")

        # final gap fill
        try:
            assigned = _safe_unary_union(list(out_m.geometry.values))
            gap = aoi_m.difference(assigned)
        except Exception:
            gap = None

        if gap is not None and not getattr(gap, "is_empty", True):
            gaps = list(gap.geoms) if gap.geom_type == "MultiPolygon" else [gap]
            sindex = out_m.sindex
            add_map: Dict[str, List[Polygon]] = {}
            for g in gaps:
                if g.is_empty:
                    continue
                bid = _best_neighbor_id(g, out_m, sindex, id_col)
                if bid is None:
                    continue
                add_map.setdefault(bid, []).append(g)
            if add_map:
                new_geoms = []
                for _, row in out_m.iterrows():
                    pid = str(row[id_col])
                    geom = row.geometry
                    if pid in add_map:
                        try:
                            geom = _safe_unary_union([geom] + add_map[pid])
                        except Exception:
                            pass
                    new_geoms.append(geom)
                out_m.geometry = new_geoms

    # --------------- final enforce: single component per territory (no multi-polygons) ---------------
    # Geometric repair (difference/union) can re-introduce detached pieces. To keep the UX and
    # operational logic consistent ("1 territory = 1 polygon"), we keep the largest component and
    # reassign any detached pieces to the best neighboring territory, preserving full AOI coverage.
    if not out_m.empty:
        try:
            loose_parts: List[Tuple[str, Polygon]] = []
            main_geoms = []
            for _, row in out_m.iterrows():
                pid = str(row[id_col])
                main, extras = _largest_component(row.geometry)
                main_geoms.append(main)
                for ex in extras:
                    if ex is not None and not getattr(ex, "is_empty", True):
                        loose_parts.append((pid, ex))
            out_m.geometry = main_geoms

            if loose_parts:
                sindex = out_m.sindex
                add_map: Dict[str, List[Polygon]] = {}
                for src_id, part in loose_parts:
                    # neighbor search excluding the source id
                    minx, miny, maxx, maxy = part.bounds
                    cand_idx = list(sindex.intersection((minx, miny, maxx, maxy)))
                    candidates = out_m.iloc[cand_idx] if cand_idx else out_m
                    candidates = candidates[candidates[id_col].astype(str) != str(src_id)]
                    bid = None
                    if not candidates.empty:
                        try:
                            bid = _best_neighbor_id(part, candidates, candidates.sindex, id_col)
                        except Exception:
                            bid = None
                    if bid is None:
                        bid = _best_neighbor_id(part, out_m, sindex, id_col)
                    if bid is None or bid == src_id:
                        continue
                    add_map.setdefault(bid, []).append(part)

                if add_map:
                    new_geoms = []
                    for _, row in out_m.iterrows():
                        pid = str(row[id_col])
                        geom = row.geometry
                        if pid in add_map:
                            try:
                                geom = _safe_unary_union([geom] + add_map[pid])
                            except Exception:
                                pass
                        new_geoms.append(geom)
                    out_m.geometry = new_geoms
        except Exception:
            pass

    # return to EPSG:4326
    out_final = out_m.to_crs("EPSG:4326")
    out_final = _make_geoms_valid(out_final)
    return out_final
