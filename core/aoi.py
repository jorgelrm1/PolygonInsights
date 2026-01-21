from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import geopandas as gpd
from shapely.geometry import Polygon, LineString, MultiPolygon
from shapely.ops import polygonize
from shapely.validation import explain_validity
from .parser import read_csv_best_effort

@dataclass
class AOIResult:
    aoi_gdf: gpd.GeoDataFrame
    crs: str = "EPSG:4326"

def _fix_polygon(poly: Polygon) -> Polygon:
    """Best-effort AOI polygon repair for OSMnx. Keeps boundary intent when possible."""
    if poly.is_empty:
        return poly
    if poly.is_valid and poly.geom_type == "Polygon":
        return poly

    # 1) Classic self-intersection fix
    try:
        p = poly.buffer(0)
    except Exception:
        p = poly

    # 2) If still invalid/empty, polygonize the ring
    if p.is_empty or (hasattr(p, "is_valid") and not p.is_valid):
        try:
            ring = LineString(list(poly.exterior.coords))
            polys = list(polygonize(ring))
            if polys:
                p = max(polys, key=lambda x: x.area)
        except Exception:
            pass

    # 3) If MultiPolygon, keep largest component (AOI is expected to be one boundary)
    if isinstance(p, MultiPolygon) or getattr(p, "geom_type", "") == "MultiPolygon":
        try:
            p = max(list(p.geoms), key=lambda x: x.area)
        except Exception:
            pass

    # 4) Last resort: convex hull
    if hasattr(p, "is_valid") and not p.is_valid:
        try:
            p = p.convex_hull
        except Exception:
            pass

    return p

def load_aoi(area_csv: Path) -> AOIResult:
    df = read_csv_best_effort(area_csv)
    if "lat" not in df.columns or "lon" not in df.columns:
        raise ValueError("AOI CSV must contain lat/lon columns (or equivalents).")
    df = df.dropna(subset=["lat", "lon"]).copy()
    df["lat"] = df["lat"].astype(float)
    df["lon"] = df["lon"].astype(float)
    coords = list(zip(df["lon"].tolist(), df["lat"].tolist()))
    if len(coords) < 3:
        raise ValueError("AOI CSV does not have enough points to form a polygon.")
    if coords[0] != coords[-1]:
        coords.append(coords[0])

    poly = Polygon(coords)
    if not poly.is_valid:
        # Repair geometry for downstream OSMnx calls
        reason = explain_validity(poly)
        poly = _fix_polygon(poly)

    gdf = gpd.GeoDataFrame([{"name": "AOI", "geometry": poly}], crs="EPSG:4326")
    return AOIResult(aoi_gdf=gdf)

def load_benchmark_polygons(poly_csv: Path) -> gpd.GeoDataFrame:
    df = read_csv_best_effort(poly_csv)
    # Best-effort: accept common polygon id column variants
    if 'polygon_id' not in df.columns:
        candidates = ['polygonid','poligonoid','poligono','zona','territorio','territory','idpoligono','idzona','idpolygon','id']
        for c in candidates:
            if c in df.columns:
                df['polygon_id'] = df[c]
                break
    required = {"polygon_id", "lat", "lon"}
    if not required.issubset(set(df.columns)):
        raise ValueError("Benchmark polygons CSV must contain columns: polygon_id, lat, lon")
    df = df.dropna(subset=["polygon_id", "lat", "lon"]).copy()
    df["lat"] = df["lat"].astype(float)
    df["lon"] = df["lon"].astype(float)
    polys = []
    for pid, g in df.groupby("polygon_id"):
        coords = list(zip(g["lon"].tolist(), g["lat"].tolist()))
        if len(coords) < 3:
            continue
        if coords[0] != coords[-1]:
            coords.append(coords[0])
        poly = Polygon(coords)
        poly = _fix_polygon(poly)
        if poly.is_empty:
            continue
        polys.append({"polygon_id": str(pid), "geometry": poly})
    return gpd.GeoDataFrame(polys, crs="EPSG:4326")