from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, List

import geopandas as gpd
import pandas as pd

from shapely.ops import unary_union

from .cleanup import cleanup_polygons, CleanupSettings


@dataclass
class BenchmarkOptimizeSettings:
    """Settings for benchmark optimization."""

    hole_fill_threshold_m2: float = 5_000.0
    tiny_polygon_merge_pct: float = 0.05


def optimize_benchmark(
    benchmark_gdf: gpd.GeoDataFrame,
    aoi_poly,
    utm_crs: Optional[str] = None,
    grid_resolution_m: Optional[float] = None,
    settings: Optional[BenchmarkOptimizeSettings] = None,
    logger=None,
) -> gpd.GeoDataFrame:
    """Create an 'optimized' benchmark with full AOI coverage and no overlaps.

    This is a best-effort implementation matching the spec:
      - clip outside AOI
      - resolve overlaps (keep overlap with larger polygon)
      - fill AOI gaps by assigning to nearest/most-adjacent polygon
      - merge too-small polygons
      - fill small holes
    """
    if benchmark_gdf is None or benchmark_gdf.empty:
        return benchmark_gdf

    s = settings or BenchmarkOptimizeSettings()
    bench = benchmark_gdf.copy()
    # Standardize id column to seed_id for cleanup
    if "seed_id" not in bench.columns:
        if "polygon_id" in bench.columns:
            bench["seed_id"] = bench["polygon_id"].astype(str)
        else:
            bench["seed_id"] = [f"B{i+1}" for i in range(len(bench))]

    clean_settings = CleanupSettings(
        mode="A&B",
        hole_fill_threshold_m2=float(s.hole_fill_threshold_m2),
        tiny_polygon_merge_pct=float(s.tiny_polygon_merge_pct),
        simplify_tolerance_m=(float(grid_resolution_m) * 0.35 if grid_resolution_m else None),
    )
    out = cleanup_polygons(
        bench[["seed_id", "geometry"]].copy(),
        aoi_poly=aoi_poly,
        id_col="seed_id",
        settings=clean_settings,
        utm_crs=utm_crs,
        grid_resolution_m=grid_resolution_m,
        logger=logger,
    )
    out["polygon_id"] = out["seed_id"].astype(str)
    return out


def export_benchmark_ring_csv(
    gdf: gpd.GeoDataFrame,
    path: Path,
    id_col: str = "polygon_id",
):
    """Export polygons as a ring CSV: polygon_id, lat, lon."""
    if gdf is None or gdf.empty:
        return
    rows = []
    for _, row in gdf.iterrows():
        pid = str(row.get(id_col, row.get("seed_id", "")))
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        # if multipolygon, keep largest
        if geom.geom_type == "MultiPolygon":
            geom = max(list(geom.geoms), key=lambda x: x.area)
        if geom.geom_type != "Polygon":
            continue
        coords = list(geom.exterior.coords)
        # ensure closure
        if coords and coords[0] != coords[-1]:
            coords.append(coords[0])
        for lon, lat in coords:
            rows.append({"polygon_id": pid, "lat": float(lat), "lon": float(lon)})
    pd.DataFrame(rows).to_csv(path, index=False)
