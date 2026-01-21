from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List

import geopandas as gpd
import osmnx as ox
from shapely.geometry import Polygon, LineString, MultiPolygon
from shapely.ops import polygonize
from shapely.validation import explain_validity

try:
    from .cache import CacheManager, hash_obj
except Exception:  # pragma: no cover
    CacheManager = None  # type: ignore
    def hash_obj(obj):  # type: ignore
        import hashlib, json
        return hashlib.sha1(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()


@dataclass
class OSMResult:
    graph: object
    streets_gdf: gpd.GeoDataFrame
    barriers_gdf: gpd.GeoDataFrame
    cache_hit: bool = False


def _fix_polygon(poly: Polygon) -> Polygon:
    if poly.is_empty:
        return poly
    if poly.is_valid and poly.geom_type == "Polygon":
        return poly
    # try buffer(0)
    try:
        p = poly.buffer(0)
    except Exception:
        p = poly
    # polygonize ring if needed
    if p.is_empty or (hasattr(p, "is_valid") and not p.is_valid):
        try:
            ring = LineString(list(poly.exterior.coords))
            polys = list(polygonize(ring))
            if polys:
                p = max(polys, key=lambda x: x.area)
        except Exception:
            pass
    # keep largest if multipolygon
    if isinstance(p, MultiPolygon) or getattr(p, "geom_type", "") == "MultiPolygon":
        try:
            p = max(list(p.geoms), key=lambda x: x.area)
        except Exception:
            pass
    if hasattr(p, "is_valid") and not p.is_valid:
        try:
            p = p.convex_hull
        except Exception:
            pass
    return p


def _default_overpass_endpoints() -> List[str]:
    # Ordered by typical reliability; we will try sequentially.
    return [
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
        "https://overpass.openstreetmap.ru/api/interpreter",
        "https://overpass.nchc.org.tw/api/interpreter",
    ]


def build_osm_graph(
    aoi_poly: Polygon,
    logger=None,
    cache_mgr: Optional["CacheManager"] = None,
    cache_key: Optional[str] = None,
    force_refresh: bool = False,
) -> OSMResult:
    """
    Build OSM drive graph + streets edges + barrier geometries.

    Resilient behavior:
      - If cache exists, load and skip network calls.
      - If Overpass fails, try multiple endpoints before erroring.
    """
    if not aoi_poly.is_valid:
        if logger:
            logger.warn(f"AOI polygon invalid for OSM; attempting repair. Reason: {explain_validity(aoi_poly)}")
        aoi_poly = _fix_polygon(aoi_poly)
        if logger:
            logger.info(f"AOI polygon validity after repair: {aoi_poly.is_valid} (type={aoi_poly.geom_type})")

    # Cache key based on AOI geometry + settings that affect graph
    if cache_key is None:
        bbox = list(map(float, aoi_poly.bounds))
        cache_key = f"osm_graph_{hash_obj({'bbox': bbox, 'type': 'drive'})}"

    if cache_mgr and cache_mgr.enabled and not force_refresh:
        g_path = cache_mgr.path(cache_key, "graph_drive", "graphml")
        s_path = cache_mgr.path(cache_key, "streets", "geojson")
        b_path = cache_mgr.path(cache_key, "barriers", "geojson")
        if g_path.exists() and s_path.exists() and b_path.exists():
            try:
                if logger:
                    logger.info("Loading cached OSM graph/barriers...")
                G = ox.load_graphml(g_path)
                streets = gpd.read_file(s_path)
                barriers = gpd.read_file(b_path)
                streets = streets.set_crs("EPSG:4326", allow_override=True)
                barriers = barriers.set_crs("EPSG:4326", allow_override=True)
                return OSMResult(graph=G, streets_gdf=streets, barriers_gdf=barriers, cache_hit=True)
            except Exception as e:
                if logger:
                    logger.warn(f"Failed to load OSM cache; will re-download. Reason: {e}")

    # Download with failover
    endpoints = _default_overpass_endpoints()
    last_err = None

    # Reasonable timeouts for big AOIs
    try:
        ox.settings.timeout = 180
        ox.settings.requests_timeout = 180
    except Exception:
        pass

    for ep in endpoints:
        try:
            ox.settings.overpass_endpoint = ep
            if logger:
                logger.info(f"Downloading OSM street network (drive) for AOI via Overpass: {ep}")
            G = ox.graph_from_polygon(aoi_poly, network_type="drive", simplify=True)

            edges = ox.graph_to_gdfs(G, nodes=False, edges=True, fill_edge_geometry=True)
            streets = edges[[c for c in ["highway", "geometry", "length"] if c in edges.columns]].copy()
            streets = streets.set_crs("EPSG:4326", allow_override=True)

            if logger:
                logger.info("Downloading OSM barriers (waterways, water, cliffs) for AOI...")
            tags = {"natural": ["water", "cliff"], "waterway": True}
            try:
                geoms = ox.geometries_from_polygon(aoi_poly, tags)
                barriers = geoms.reset_index()[["geometry"]].copy()
                barriers = gpd.GeoDataFrame(barriers, crs="EPSG:4326")
            except Exception:
                barriers = gpd.GeoDataFrame({"geometry": []}, crs="EPSG:4326")

            # Save cache
            if cache_mgr and cache_mgr.enabled:
                try:
                    g_path = cache_mgr.path(cache_key, "graph_drive", "graphml")
                    s_path = cache_mgr.path(cache_key, "streets", "geojson")
                    b_path = cache_mgr.path(cache_key, "barriers", "geojson")
                    ox.save_graphml(G, g_path)
                    streets.to_file(s_path, driver="GeoJSON")
                    barriers.to_file(b_path, driver="GeoJSON")
                    if logger:
                        logger.info(f"Saved OSM cache: {g_path.name}")
                except Exception as e:
                    if logger:
                        logger.warn(f"Could not save OSM cache. Reason: {e}")

            return OSMResult(graph=G, streets_gdf=streets, barriers_gdf=barriers, cache_hit=False)

        except Exception as e:
            last_err = e
            if logger:
                logger.warn(f"Overpass endpoint failed: {ep} :: {e}")
            continue

    # All endpoints failed
    raise RuntimeError(f"OSM download failed on all endpoints. Last error: {last_err}")
