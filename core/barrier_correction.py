from __future__ import annotations

from typing import Optional

import geopandas as gpd
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import snap, unary_union


def _to_lines(geom):
    """Convert arbitrary geometry (line/polygon/multi*) into a line geometry for snapping."""
    if geom is None:
        return None
    try:
        if geom.is_empty:
            return None
    except Exception:
        return None

    gt = getattr(geom, "geom_type", "")
    if gt in ("LineString", "MultiLineString"):
        return geom
    if gt == "Polygon":
        try:
            return geom.boundary
        except Exception:
            return None
    if gt == "MultiPolygon":
        try:
            return unary_union([g.boundary for g in geom.geoms])
        except Exception:
            try:
                return geom.boundary
            except Exception:
                return None
    if gt == "GeometryCollection":
        parts = []
        for g in getattr(geom, "geoms", []):
            ln = _to_lines(g)
            if ln is not None and not ln.is_empty:
                parts.append(ln)
        if not parts:
            return None
        try:
            return unary_union(parts)
        except Exception:
            return parts[0]

    # Fallback: try boundary if available
    try:
        b = geom.boundary
        if b is not None and not b.is_empty:
            return b
    except Exception:
        pass
    return None


def _largest_polygon(geom):
    """Coerce geometry to a single Polygon (largest part)."""
    if geom is None:
        return None
    try:
        if geom.is_empty:
            return None
    except Exception:
        return None

    gt = getattr(geom, "geom_type", "")
    if gt == "Polygon":
        p = geom
    elif gt == "MultiPolygon":
        try:
            p = max(list(geom.geoms), key=lambda g: g.area)
        except Exception:
            p = list(geom.geoms)[0]
    else:
        try:
            p = geom.buffer(0)
        except Exception:
            return None

    # Ensure we ended up with a polygon
    gt2 = getattr(p, "geom_type", "")
    if gt2 == "MultiPolygon":
        try:
            p = max(list(p.geoms), key=lambda g: g.area)
        except Exception:
            p = list(p.geoms)[0]
    elif gt2 != "Polygon":
        return None

    # Validate
    try:
        if not p.is_valid:
            p = p.buffer(0)
    except Exception:
        pass

    gt3 = getattr(p, "geom_type", "")
    if gt3 == "MultiPolygon":
        try:
            p = max(list(p.geoms), key=lambda g: g.area)
        except Exception:
            p = list(p.geoms)[0]
    if gt3 != "Polygon":
        return None
    return p


def barrier_correct_polygons(
    polys: gpd.GeoDataFrame,
    streets_gdf: Optional[gpd.GeoDataFrame],
    barriers_gdf: Optional[gpd.GeoDataFrame],
    aoi_poly,
    hard_snap_m: float = 40.0,
    soft_snap_m: float = 20.0,
    logger=None,
) -> gpd.GeoDataFrame:
    """First-pass polygon correction using OSM barriers (hard) and streets (soft).

    - Hard snap: waterways/water/cliffs boundaries.
    - Soft snap: street centerlines.

    This function never changes the number of polygons. It only adjusts vertices,
    and clips results to the AOI.
    """
    if polys is None or polys.empty:
        return polys

    # Work in meters for tolerances
    meter_crs = "EPSG:3857"
    out = polys.copy()

    try:
        out_m = out.to_crs(meter_crs)
    except Exception:
        # If CRS missing, assume WGS84
        out = out.set_crs("EPSG:4326", allow_override=True)
        out_m = out.to_crs(meter_crs)

    aoi_m = None
    try:
        aoi_m = gpd.GeoSeries([aoi_poly], crs="EPSG:4326").to_crs(meter_crs).iloc[0]
    except Exception:
        aoi_m = None

    hard_union = None
    soft_union = None

    try:
        if barriers_gdf is not None and not barriers_gdf.empty:
            b = barriers_gdf
            if b.crs is None:
                b = b.set_crs("EPSG:4326", allow_override=True)
            b = b.to_crs(meter_crs)
            lines = []
            for g in b.geometry:
                ln = _to_lines(g)
                if ln is not None and not ln.is_empty:
                    lines.append(ln)
            if lines:
                hard_union = unary_union(lines)
    except Exception as e:
        if logger:
            logger.warn(f"Barrier correction: failed to build hard barrier union: {e}")

    try:
        if streets_gdf is not None and not streets_gdf.empty:
            s = streets_gdf
            if s.crs is None:
                s = s.set_crs("EPSG:4326", allow_override=True)
            s = s.to_crs(meter_crs)
            lines = []
            for g in s.geometry:
                ln = _to_lines(g)
                if ln is not None and not ln.is_empty:
                    lines.append(ln)
            if lines:
                soft_union = unary_union(lines)
    except Exception as e:
        if logger:
            logger.warn(f"Barrier correction: failed to build soft barrier union: {e}")

    # Snap each polygon
    new_geoms = []
    for geom in out_m.geometry:
        g = geom
        try:
            if hard_union is not None and hard_snap_m > 0:
                g = snap(g, hard_union, float(hard_snap_m))
            if soft_union is not None and soft_snap_m > 0:
                g = snap(g, soft_union, float(soft_snap_m))
        except Exception:
            pass

        # Ensure polygon + clip to AOI
        p = _largest_polygon(g)
        if p is None:
            p = _largest_polygon(geom)

        if aoi_m is not None and p is not None:
            try:
                p = p.intersection(aoi_m)
            except Exception:
                pass

        p = _largest_polygon(p)
        new_geoms.append(p if p is not None else geom)

    out_m.geometry = new_geoms

    # Back to WGS84
    try:
        out2 = out_m.to_crs("EPSG:4326")
    except Exception:
        out2 = out_m

    return out2
