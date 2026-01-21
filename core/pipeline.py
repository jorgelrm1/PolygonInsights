from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple, Callable
import math
import json
import heapq
import shutil
from datetime import datetime
import pandas as pd
import numpy as np
import geopandas as gpd
from sklearn.cluster import KMeans, DBSCAN, MiniBatchKMeans
from sklearn.neighbors import NearestNeighbors
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union, nearest_points
from pyproj import CRS, Transformer
import osmnx as ox
import networkx as nx

from .logger import RunLogger
from .cache import CacheManager, fingerprint_files, hash_obj, hash_file_bytes
from .timeframes import TimeframePlan, build_timeframes, union_year_months
from .parser import scan_folder_files, iter_csv_best_effort, read_csv_best_effort
from .aoi import load_aoi, load_benchmark_polygons
from .osm import build_osm_graph
from .speed_model import learn_hourly_speeds_from_legs, manual_speed_model, SpeedModel, HOURS
from .operational_metrics import build_operational_metrics_table, merge_operational_metrics_into_polys
from .route_planner import build_hub_candidates, compute_planner_base
from .route_planner_load import compute_workload_load, merge_planner_load_into_polys
from .route_planner_balance import compute_balance_recommendations, merge_planner_balance_into_polys
from .branding import build_branding_assets
from .priority_markers import load_priority_points, build_priority_markers_for_timeframe
from .polygons import planar_voronoi_polygons, network_voronoi_polygons, add_colors
from .cleanup import cleanup_polygons, CleanupSettings
from .barrier_correction import barrier_correct_polygons
from .benchmark import optimize_benchmark, export_benchmark_ring_csv, BenchmarkOptimizeSettings
from .report import create_static_map_png, create_pdf_summary
from .html_map import export_leaflet_html
from .megacogs import MegaCOGParams, build_megacog_seeds, build_proto_polygons

# Step 4: Run versioning
from .run_versioning import next_run_id, ensure_run_dir, build_run_context, write_json, json_safe

# Step 3: Dedicated Clients geofences + Parquet DB cache
try:
    from .geofence import load_dedicated_geofences, exclude_points_by_geofence
except Exception:
    load_dedicated_geofences = None
    exclude_points_by_geofence = None

try:
    from .parquet_db import ParquetDB
except Exception:
    ParquetDB = None

@dataclass
class ModeSettings:
    group_mode: str  # 'visit' or 'visit_sum_pieces'
    capacity_metric: str  # 'stops' or 'pieces'
    cog_radius_min: Optional[float] = None
    cog_capacity: Optional[float] = None
    megacog_radius_min: Optional[float] = None
    # Fix11: allow radii to be expressed in km (Euclidean), independent of speed.
    cog_radius_km: Optional[float] = None
    megacog_radius_km: Optional[float] = None

@dataclass
class AppSettings:
    area_csv: Path
    delivery_folder: Path
    pickup_folder: Path
    benchmark_csv: Optional[Path]
    output_base: Path
    years_months_delivery: Dict[int, List[int]]
    years_months_pickup: Dict[int, List[int]]
    shift_hours: float
    use_manual_speeds: bool
    manual_speeds_kmh: Dict[int, float]
    time_gap_minutes: int
    main_hub_lat: float
    main_hub_lon: float
    additional_hubs: List[Tuple[float, float]]  # extra hubs for stem-time metadata
    user_minihubs: List[Tuple[float, float, float]]  # (lat, lon, capacity)
    suggested_minihubs_k: int  # number of suggested minihubs
    reshape_polygons_with_user_minihubs: bool  # if True and user_minihubs provided, polygons reshape
    ignore_hub_radius_m: float
    suggest_mode: bool
    # Fix11: if True, interpret COG/MegaCOG radii (when provided) as km rather than minutes.
    radii_in_km: bool
    mode_delivery: ModeSettings
    mode_pickup: ModeSettings
    mode_mixed: ModeSettings

    overhead_minutes: int
    hub_departure_hour: int
    service_time_delivery_min: float
    service_time_pickup_min: float
    territories_per_route: int
    k_mode: str  # 'benchmark', 'time_based_network', or 'route_productivity'
    # Phase 9: time-based K variant selector
    # - "typical": one "typical route" model (fast)
    # - "megacog_regions": demand-region model using MegaCOG-like regions (more realistic)
    time_based_network_variant: str = "typical"
    # Manual K override controls (wired in UI). Defaults keep the dataclass valid
    # even if older code paths construct AppSettings without these newer fields.
    k_manual_enabled: bool = False
    k_manual_value: int = 0
    grid_resolution_m: float = 150.0



    # Phase 6: boundary refinement + barrier-aware discouragement
    territory_boundary_method: str = "graph_hull"  # 'grid' or 'graph_hull'
    alpha_shape_radius_m: float = 600.0
    use_boundary_bias: bool = True
    major_road_penalty_pct: float = 0.50  # +50% travel_time on major roads (assignment only)
    bridge_penalty_pct: float = 1.00  # +100% travel_time on bridges (assignment only)

    # Phase 3: cleanup + benchmark optimization + leakage
    cleanup_mode: str = "A&B"  # 'A', 'B', or 'A&B'
    hole_fill_threshold_m2: float = 5_000.0
    tiny_polygon_merge_pct: float = 0.05
    benchmark_merge_pct: float = 0.05
    benchmark_hole_fill_threshold_m2: float = 5_000.0
    leakage_mode: str = "pieces"  # 'pieces' | 'stops' | 'both'

    # Phase 4: boundary smoothing + improved intra-travel estimate
    # If simplify_tolerance_m is None, cleanup derives a conservative default from grid_resolution_m.
    simplify_tolerance_m: Optional[float] = None
    # If smooth_buffer_m is None, cleanup derives ~15% of grid_resolution_m.
    smooth_buffer_m: Optional[float] = None
    smooth_iterations: int = 1
    intra_network_enabled: bool = True
    intra_sample_points: int = 60


    # Phase 2: multi-timeframe engine
    timeframe_plan: TimeframePlan = field(default_factory=TimeframePlan)

    # Performance/caching
    enable_cache: bool = True
    cache_dir: Optional[Path] = None
    csv_chunksize: int = 200_000
    speed_learning_max_points: int = 2_000_000

    # Step 3: Parquet DB (fast startup + skip CSV reprocessing)
    use_parquet_db: bool = True
    parquet_db_dir: Optional[Path] = None
    parquet_merge_batch_files: int = 10
    parquet_keep_parts: bool = False

    # Step 3: Dedicated client geofence exclusions
    use_dedicated_clients: bool = True
    dedicated_clients_csv: Optional[Path] = None
    # Max sampled route legs for shortest-path computations (runtime cap).
    # If speed_learning_scope == "per_scenario", this cap is applied PER scenario model.
    speed_learning_max_legs: int = 5_000
    # "overall" -> one speed model from delivery+pickup; "per_scenario" -> delivery/pickup/mixed speed models.
    # Speed learning model scope:
    #   - "overall": one model learned from delivery+pickup legs (fast)
    #   - "per_scenario": separate models for delivery, pickup, and mixed (more precise, slower)
    speed_learning_scope: str = "per_scenario"

    # Route productivity reference (used when k_mode == "route_productivity"):
    # - "avg": mean visits (or pieces) per route-day across routes
    # - "min": min of per-route average
    # - "max": max of per-route average
    route_productivity_ref: str = "avg"

    # Phase 7: HTML map point rendering controls
    map_enable_clusters: bool = False
    map_max_heat_points: int = 5_000
    map_max_cluster_points: int = 5_000

    # Phase 8: export toggles
    export_html_map: bool = True
    export_pdf_report: bool = True
    export_geojson: bool = True
    export_tables: bool = True
    export_point_map: bool = True


    # Fix12: cap stem time per leg as a % of shift minutes (applies to hub→territory and territory→hub).
    # Example: 12h shift, 12.5% => 90 minutes one-way stem cap.
    stem_cap_pct: float = 10.0

    # Fix9: Time-balance band (percent-of-target). Target minutes = shift_hours*60.
    # These bounds are used to: (1) prevent overloaded territories from exceeding
    # shift capacity (by auto-increasing K when allowed), and (2) optionally reduce
    # over-fragmentation by nudging K down when many territories are far below target.
    # Default time-balance band: +/-10% (requested Jan-2026)
    time_band_low_pct: float = 90.0
    time_band_high_pct: float = 110.0
class Cancelled(Exception):
    pass

def _ensure_outdir(base: Path) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    i = 1
    while True:
        out = base / f"Run_{i:03d}"
        if not out.exists():
            out.mkdir(parents=True, exist_ok=True)
            return out
        i += 1

def _utm_crs_from_lonlat(lon: float, lat: float) -> CRS:
    """Return a UTM CRS for a lon/lat point (works on older pyproj versions)."""
    zone = int((lon + 180.0) // 6.0) + 1
    zone = max(1, min(60, zone))
    epsg = (32600 + zone) if lat >= 0 else (32700 + zone)
    return CRS.from_epsg(epsg)

def _projector_for_gdf(gdf: gpd.GeoDataFrame) -> Tuple[CRS, Transformer, Transformer]:
    centroid = gdf.geometry.iloc[0].centroid
    lon, lat = float(centroid.x), float(centroid.y)
    utm = _utm_crs_from_lonlat(lon, lat)
    fwd = Transformer.from_crs("EPSG:4326", utm, always_xy=True)
    inv = Transformer.from_crs(utm, "EPSG:4326", always_xy=True)
    return utm, fwd, inv

def _filter_by_year_month(df: pd.DataFrame, ym: Dict[int, List[int]]) -> pd.DataFrame:
    if df.empty:
        return df
    mask = pd.Series(False, index=df.index)
    for y, months in ym.items():
        mask |= ((df["year"] == y) & (df["month"].isin(months)))
    return df[mask].copy()

def _points_gdf(df: pd.DataFrame) -> gpd.GeoDataFrame:
    # Only keep columns we might need downstream to reduce memory.
    keep = [c for c in [
        "lat","lon","fecha_dt","fecha_key","ts","hm_norm","HoraMinuto",
        "pieces","stops","piezas","ruta",
        "Año","Ano","anio","year","Mes","mes","month","Día","Dia","dia","day"
    ] if c in df.columns]
    g = df[keep].copy() if keep else df[["lat","lon"]].copy()
    g["lat"] = pd.to_numeric(g.get("lat"), errors="coerce")
    g["lon"] = pd.to_numeric(g.get("lon"), errors="coerce")
    g = g.dropna(subset=["lat", "lon"])
    g = g[(g["lat"] != 0) & (g["lon"] != 0)]
    geom = [Point(xy) for xy in zip(g["lon"], g["lat"])]
    return gpd.GeoDataFrame(g, geometry=geom, crs="EPSG:4326")

def _within_aoi(points: gpd.GeoDataFrame, aoi_poly: Polygon) -> gpd.GeoDataFrame:
    return points[points.geometry.within(aoi_poly)].copy()

def _exclude_hub_radius(points: gpd.GeoDataFrame, hub_lon: float, hub_lat: float, radius_m: float, fwd: Transformer) -> Tuple[gpd.GeoDataFrame, int]:
    if radius_m <= 0 or points.empty:
        return points, 0
    hub_x, hub_y = fwd.transform(hub_lon, hub_lat)
    xs, ys = fwd.transform(points.geometry.x.to_numpy(), points.geometry.y.to_numpy())
    dist = np.sqrt((xs-hub_x)**2 + (ys-hub_y)**2)
    keep = dist > radius_m
    removed = int((~keep).sum())
    return points[keep].copy(), removed


def _aggregate_visits(points: gpd.GeoDataFrame, group_mode: str) -> gpd.GeoDataFrame:
    # Robust to empty inputs (e.g., filters remove all rows for a mode)
    empty = gpd.GeoDataFrame(
        {"lon": [], "lat": [], "fecha_key": [], "hm_norm": [], "stops": [], "pieces": [], "ts": []},
        geometry=[],
        crs="EPSG:4326",
    )
    if points is None or len(points) == 0:
        return empty

    df = points.copy()

    # Ensure lon/lat exist
    if "lon" not in df.columns:
        df["lon"] = df.geometry.x
    if "lat" not in df.columns:
        df["lat"] = df.geometry.y


    # Normalize HoraMinuto -> hm_norm if needed (HH:MM)
    if ("hm_norm" not in df.columns) or df.get("hm_norm").isna().all():
        if "HoraMinuto" in df.columns:
            s = df["HoraMinuto"].astype(str).str.strip()
            # Accept formats like '7:5', '07:05', '705', '0705'
            def _norm_hm(x: str) -> str:
                if x.lower() in ("nan","none",""):
                    return None
                x = x.replace(".",":").replace(";",":")
                if ":" in x:
                    parts = x.split(":")
                    try:
                        hh = int(parts[0]); mm = int(parts[1]) if len(parts)>1 else 0
                        return f"{hh:02d}:{mm:02d}"
                    except Exception:
                        return None
                digits = "".join([ch for ch in x if ch.isdigit()])
                if len(digits) in (3,4):
                    try:
                        hh = int(digits[:-2]); mm = int(digits[-2:])
                        return f"{hh:02d}:{mm:02d}"
                    except Exception:
                        return None
                return None
            df["hm_norm"] = s.map(_norm_hm)
        else:
            df["hm_norm"] = None
        df["hm_norm"] = df["hm_norm"].fillna("00:00")

    # Ensure fecha_dt exists; fall back to Año/Mes/Dia if needed
    if "fecha_dt" in df.columns:
        df["fecha_dt"] = pd.to_datetime(df["fecha_dt"], errors="coerce")
    else:
        df["fecha_dt"] = pd.NaT

    if df["fecha_dt"].isna().mean() > 0.5:
        # Try build from separate columns (common in these CSVs)
        year_col = next((c for c in ["Año","Ano","anio","year"] if c in df.columns), None)
        mon_col  = next((c for c in ["Mes","mes","month"] if c in df.columns), None)
        day_col  = next((c for c in ["Día","Dia","dia","day"] if c in df.columns), None)
        if year_col and mon_col and day_col:
            y = pd.to_numeric(df[year_col], errors="coerce")
            m = pd.to_numeric(df[mon_col], errors="coerce")
            d = pd.to_numeric(df[day_col], errors="coerce")
            df["fecha_dt"] = pd.to_datetime(dict(year=y, month=m, day=d), errors="coerce")
    # Ensure timestamp components exist
    if "fecha_dt" not in df.columns:
        if "ts" in df.columns:
            df["fecha_dt"] = pd.to_datetime(df["ts"], errors="coerce")
        else:
            return empty
    if "hm_norm" not in df.columns:
        df["hm_norm"] = None
    if "ts" not in df.columns:
        df["ts"] = pd.to_datetime(df["fecha_dt"], errors="coerce")

    df["fecha_key"] = pd.to_datetime(df["fecha_dt"], errors="coerce").dt.strftime("%Y-%m-%d")
    if df["fecha_key"].isna().all():
        # If we still can't parse dates, keep a single bucket to avoid empty aggregation.
        df["fecha_key"] = "unknown"
    keys = ["lon", "lat", "fecha_key", "hm_norm"]

    if group_mode == "visit_sum_pieces":
        if "piezas" in df.columns:
            df["piezas_num"] = pd.to_numeric(df["piezas"], errors="coerce").fillna(0).astype(float)
        else:
            df["piezas_num"] = 0.0
        agg = df.groupby(keys, as_index=False).agg(
            stops=("geometry", "size"),
            pieces=("piezas_num", "sum"),
            ts=("ts", "min"),
        )
    else:
        agg = df.groupby(keys, as_index=False).agg(
            stops=("geometry", "size"),
            ts=("ts", "min"),
        )
        if "piezas" in df.columns:
            df["piezas_num"] = pd.to_numeric(df["piezas"], errors="coerce").fillna(0).astype(float)
            pieces = df.groupby(keys, as_index=False)["piezas_num"].sum().rename(columns={"piezas_num": "pieces"})
            agg = agg.merge(pieces, on=keys, how="left")
        else:
            agg["pieces"] = np.nan

    geom = [Point(xy) for xy in zip(agg["lon"], agg["lat"])]
    return gpd.GeoDataFrame(agg, geometry=geom, crs="EPSG:4326")


def _build_legs_for_speed_learning(df_raw, aoi_poly: Polygon, time_gap_min: int, logger: RunLogger, max_points: int = 2_000_000) -> pd.DataFrame:
    """Build consecutive A→B legs for speed learning, strictly respecting AOI boundaries.

    Important rule: if a route goes outside the AOI, we *do not* connect inside points across an
    outside stop. We only keep legs where BOTH consecutive stops (in the original route order)
    are inside the AOI.

    For large histories, we sample rows to cap memory/runtime.
    Accepts either a single DataFrame or a list/tuple of DataFrames (e.g., deliveries + pickups).
    """
    dfs = df_raw if isinstance(df_raw, (list, tuple)) else [df_raw]

    needed = ["ruta", "lat", "lon", "fecha_dt", "fecha_key", "ts", "hm_norm", "year", "month", "day"]
    cleaned = []
    total_rows = 0
    for d in dfs:
        if d is None or len(d) == 0:
            continue
        cols = [c for c in needed if c in d.columns]
        if "ruta" not in cols:
            continue
        dd = d[cols]
        total_rows += len(dd)
        cleaned.append(dd)

    if not cleaned:
        logger.warn("No 'Ruta' column found; speed learning disabled.")
        return pd.DataFrame(columns=["a_lon","a_lat","b_lon","b_lat","dt_min","hour"])

    # Sample down early if huge (to keep AOI checks and grouping manageable)
    if total_rows > max_points:
        frac = max_points / float(total_rows)
        logger.info(f"Speed learning sampling: total_rows={total_rows:,} -> ~{max_points:,} (frac={frac:.4f})")
        sampled = []
        for dd in cleaned:
            n = max(1, int(len(dd) * frac))
            sampled.append(dd.sample(n=n, random_state=42))
        df = pd.concat(sampled, ignore_index=True)
    else:
        df = pd.concat(cleaned, ignore_index=True)

    # Normalize ruta
    df["ruta"] = df["ruta"].astype(str).str.strip()
    df = df[df["ruta"].notna() & (df["ruta"] != "") & (df["ruta"].str.lower() != "nan")]
    if df.empty:
        logger.warn("All records missing 'Ruta'; speed learning disabled.")
        return pd.DataFrame(columns=["a_lon","a_lat","b_lon","b_lat","dt_min","hour"])

    # Ensure coords & timestamps exist
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df = df.dropna(subset=["lat", "lon"])
    if df.empty:
        logger.warn("No valid coordinates for speed learning.")
        return pd.DataFrame(columns=["a_lon","a_lat","b_lon","b_lat","dt_min","hour"])

    # Build GeoDataFrame (in WGS84) and compute in-AOI flag WITHOUT dropping outside points
    gdf = _points_gdf(df)
    gdf["_in_aoi"] = gdf.geometry.within(aoi_poly)

    # Ensure timestamps exist
    if "ts" not in gdf.columns or gdf["ts"].isna().all():
        if "fecha_dt" in gdf.columns:
            base = pd.to_datetime(gdf["fecha_dt"], errors="coerce")
            hm = gdf.get("hm_norm", "00:00").astype(str)
            hh = pd.to_numeric(hm.str.slice(0,2), errors="coerce").fillna(0).astype(int)
            mm = pd.to_numeric(hm.str.slice(3,5), errors="coerce").fillna(0).astype(int)
            gdf["ts"] = base + pd.to_timedelta(hh, unit="h") + pd.to_timedelta(mm, unit="m")
        else:
            gdf["ts"] = pd.NaT

    gdf = gdf[gdf["ts"].notna()]
    if gdf.empty:
        logger.warn("No valid timestamps for speed learning after parsing.")
        return pd.DataFrame(columns=["a_lon","a_lat","b_lon","b_lat","dt_min","hour"])

    legs: List[Dict[str, Any]] = []
    gdf["date_key"] = gdf["ts"].dt.date
    for (date_key, ruta), grp in gdf.groupby(["date_key", "ruta"], sort=False):
        grp = grp.sort_values("ts")
        prev = None
        prev_in = False
        for _, row in grp.iterrows():
            if prev is None:
                prev = row
                prev_in = bool(row["_in_aoi"])
                continue
            dt = (row["ts"] - prev["ts"]).total_seconds() / 60.0
            cur_in = bool(row["_in_aoi"])
            if dt > 0 and dt <= time_gap_min and prev_in and cur_in:
                legs.append({
                    "a_lon": float(prev.geometry.x), "a_lat": float(prev.geometry.y),
                    "b_lon": float(row.geometry.x), "b_lat": float(row.geometry.y),
                    "dt_min": float(dt),
                    "hour": int(prev["ts"].hour) if pd.notna(prev["ts"]) else None,
                    "year": int(prev.get("year")) if prev.get("year") is not None else None,
                    "month": int(prev.get("month")) if prev.get("month") is not None else None,
                    "day": int(prev.get("day")) if prev.get("day") is not None else None,
                    "fecha_key": str(prev.get("fecha_key") or date_key),
                    "ruta": str(ruta),
                })
            prev = row
            prev_in = cur_in

    return pd.DataFrame(legs)

def _leg_lengths_from_osm(legs: pd.DataFrame, G, logger: RunLogger, max_legs: int = 2000) -> pd.DataFrame:
    if legs.empty:
        return legs.assign(length_m=[])
    work = legs.copy()
    if len(work) > max_legs:
        work = work.sample(n=max_legs, random_state=42).reset_index(drop=True)
        logger.warn(f"Legs capped at {max_legs} sampled legs for runtime.")
    a_nodes = ox.distance.nearest_nodes(G, work["a_lon"].to_numpy(), work["a_lat"].to_numpy())
    b_nodes = ox.distance.nearest_nodes(G, work["b_lon"].to_numpy(), work["b_lat"].to_numpy())
    lengths = []
    for i, (an, bn) in enumerate(zip(a_nodes, b_nodes)):
        try:
            length = nx.shortest_path_length(G, an, bn, weight="length")
        except Exception:
            length = None
        lengths.append(length)
        if (i+1) % 200 == 0:
            logger.info(f"Computed {i+1}/{len(work)} shortest-path lengths...")
    work["length_m"] = lengths
    return work.dropna(subset=["length_m"])

def _suggest_params(points: gpd.GeoDataFrame, speed_model: SpeedModel, budget_min: float, logger: RunLogger) -> Tuple[float, float, float]:
    if points.empty:
        return 15.0, 50.0, 30.0
    coords = np.vstack([points.geometry.x.to_numpy(), points.geometry.y.to_numpy()]).T
    lat0 = float(points.geometry.y.median())
    m_per_deg_lat = 111_320.0
    m_per_deg_lon = 111_320.0 * math.cos(math.radians(lat0))
    xy = np.column_stack([coords[:,0]*m_per_deg_lon, coords[:,1]*m_per_deg_lat])
    from sklearn.neighbors import NearestNeighbors
    nbrs = NearestNeighbors(n_neighbors=2).fit(xy)
    dists, _ = nbrs.kneighbors(xy)
    nn = dists[:,1]
    nn_p75_m = float(np.percentile(nn, 75))
    med_speed = float(np.median([speed_model.speed(h) for h in range(7, 19)]))
    radius_min = max(5.0, (nn_p75_m/1000.0) / max(5.0, med_speed) * 60.0 * 2.0)
    per_stop_service = 2.0
    per_leg_travel = max(1.5, radius_min/3.0)
    eff = budget_min * 0.85
    n = 1
    while True:
        t = max(0, n-1)*per_leg_travel + n*per_stop_service
        if t > eff:
            break
        n += 1
        if n > 400:
            break
    cap_stops = max(10.0, float(n-1))
    mega_min = max(10.0, radius_min*1.8)
    logger.info(f"Suggested: COG radius={radius_min:.1f}min, COG cap~{cap_stops:.0f} stops, MegaCOG radius={mega_min:.1f}min")
    return radius_min, cap_stops, mega_min

def run_polygon_generator(settings: AppSettings,
                          progress_cb: Callable[[int], None],
                          step_cb: Callable[[int, str, str], None],
                          cancel_flag: Callable[[], bool],
                          ui_log_cb=None) -> Dict[str, Any]:
    """Main pipeline runner.

    Phase 2: Multi-timeframe engine + HTML timeframe dropdown + per-timeframe exports.
    """
    run_id = next_run_id(settings.output_base)
    outdir = ensure_run_dir(settings.output_base, run_id)
    logger = RunLogger(ui_append=ui_log_cb, log_file=outdir / "run.log")
    logger.info(f"Run ID: {run_id}")
    _run_started_at = datetime.now().isoformat(timespec="seconds")
    _parquet_ctx = {}  # filled during ingestion
    _inputs_ctx = {}
    _exclusions_ctx = {}
    _run_context_path = outdir / "run_context.json"

    # Step 5: ingestion validation report (written early for debugging)
    ingestion_report = {
        'run_id': str(run_id),
        'started_at': _run_started_at,
        'parquet_db_dir': None,
        'dedicated_clients_csv': None,
        'modes': {},
    }
    ingestion_report_path = outdir / 'ingestion_report.json'

    cache_root = settings.cache_dir or (settings.output_base / "_cache")
    cache = CacheManager(cache_root, enabled=bool(settings.enable_cache))
    logger.info(f"Cache dir: {cache_root} (enabled={settings.enable_cache})")

    cache_stats = {"hits": 0, "saves": 0, "notes": []}

    # Export toggles (used early for benchmark optimization artifacts)
    export_geo_flag = bool(getattr(settings, "export_geojson", True))
    export_tables_flag = bool(getattr(settings, "export_tables", True))

    steps = [
        "Validate inputs",
        "Scan folders",
        "Parse CSVs",
        "Apply year/month filters",
        "AOI filter + hub ignore radius",
        "Aggregate visits",
        "Build OSM network + barriers",
        "Build route legs (speed learning)",
        "Compute shortest-path leg lengths",
        "Learn/apply speed model",
        "Suggest parameters (if enabled)",
        "Create MegaCOG seeds",
        "Generate polygons (multi-timeframes)",
        "Score polygons (avg/day metrics)",
        "Benchmark scoring (if provided)",
        "Export outputs (GeoJSON/CSV/PDF/HTML)"
    ]

    def _check_cancel():
        if cancel_flag and cancel_flag():
            raise Cancelled()

    def set_step(i: int, status: str = "running"):
        step_cb(i, steps[i], status)
        # Use (i+1) so the last step reaches 100% (previously maxed at 93% for 16 steps).
        denom = max(len(steps), 1)
        progress_cb(int(min(100, ((i + 1) / denom) * 100)))
        _check_cancel()

    # ---------- Step 0: Validate inputs ----------
    set_step(0)
    if not settings.area_csv or not Path(settings.area_csv).exists():
        raise RuntimeError("Area.csv not provided or not found.")
    aoi_res = load_aoi(settings.area_csv)
    aoi_gdf = aoi_res.aoi_gdf
    aoi_poly = aoi_gdf.geometry.iloc[0]

    # Step 4: inputs snapshot
    try:
        _inputs_ctx = {
            'area_csv': str(settings.area_csv),
            'area_csv_hash': hash_file_bytes(Path(settings.area_csv)),
            'benchmark_csv': str(settings.benchmark_csv) if settings.benchmark_csv else None,
            'benchmark_csv_hash': (hash_file_bytes(Path(settings.benchmark_csv)) if settings.benchmark_csv and Path(settings.benchmark_csv).exists() else ''),
            'delivery_folder': str(settings.delivery_folder),
            'pickup_folder': str(settings.pickup_folder),
            'aoi_wkb': aoi_poly.wkb_hex,
        }
    except Exception:
        _inputs_ctx = {
            'area_csv': str(settings.area_csv),
            'delivery_folder': str(settings.delivery_folder),
            'pickup_folder': str(settings.pickup_folder),
        }

    # Snapshot key inputs into the run folder for reproducibility
    try:
        try:
            shutil.copy2(str(settings.area_csv), str(outdir / 'Area_snapshot.csv'))
        except Exception:
            pass
        if settings.benchmark_csv and Path(settings.benchmark_csv).exists():
            try:
                shutil.copy2(str(settings.benchmark_csv), str(outdir / 'benchmark_snapshot.csv'))
            except Exception:
                pass
    except Exception:
        pass

    benchmark_gdf = None
    benchmark_opt_gdf = None
    if settings.benchmark_csv:
        try:
            benchmark_gdf = load_benchmark_polygons(settings.benchmark_csv)
            logger.info(f"Loaded benchmark polygons: {len(benchmark_gdf)}")
        except Exception as e:
            logger.warn(f"Benchmark load failed; continuing without. Reason: {e}")
            benchmark_gdf = None

    # Projection for local meter-based calculations (hub ignore radius, clustering, etc.)
    utm = _utm_crs_from_lonlat(float(aoi_poly.centroid.x), float(aoi_poly.centroid.y))
    fwd = Transformer.from_crs("EPSG:4326", utm, always_xy=True)
    inv = Transformer.from_crs(utm, "EPSG:4326", always_xy=True)
    hub_xy = fwd.transform(float(settings.main_hub_lon), float(settings.main_hub_lat))

    # Benchmark optimization (geometry-only) - cached by inputs
    if benchmark_gdf is not None and len(benchmark_gdf):
        try:
            bkey = hash_obj({
                "benchmark_fingerprint": int(len(benchmark_gdf)),
                "benchmark_wkb": benchmark_gdf.geometry.unary_union.wkb_hex,
                "aoi_wkb": aoi_poly.wkb_hex,
                "merge_pct": float(settings.benchmark_merge_pct),
                "hole_thr": float(settings.benchmark_hole_fill_threshold_m2),
                "grid": float(settings.grid_resolution_m),
            })
            if settings.enable_cache and cache.exists(bkey, "benchmark_optimized", "joblib"):
                benchmark_opt_gdf = cache.load_joblib(bkey, "benchmark_optimized")
                logger.info(f"Loaded cached benchmark optimized geometry: {len(benchmark_opt_gdf)}")
                cache_stats["hits"] += 1
                cache_stats["notes"].append("benchmark_optimized")
            else:
                benchmark_opt_gdf = optimize_benchmark(
                    benchmark_gdf,
                    aoi_poly=aoi_poly,
                    utm_crs=utm,
                    grid_resolution_m=float(settings.grid_resolution_m),
                    settings=BenchmarkOptimizeSettings(
                        hole_fill_threshold_m2=float(settings.benchmark_hole_fill_threshold_m2),
                        tiny_polygon_merge_pct=float(settings.benchmark_merge_pct),
                    ),
                    logger=logger,
                )
                if settings.enable_cache:
                    cache.save_joblib(bkey, "benchmark_optimized", benchmark_opt_gdf)
                    cache_stats["saves"] += 1
                    cache_stats["notes"].append("benchmark_optimized")

            # Export geometry artifacts (once per run)
            try:
                if export_tables_flag:
                    export_benchmark_ring_csv(benchmark_opt_gdf, outdir / "benchmarkoptimized.csv", id_col="polygon_id")
                else:
                    logger.info("Skipping benchmarkoptimized.csv export (export_tables disabled).")
                if export_geo_flag:
                    benchmark_opt_gdf.to_file(outdir / "benchmark_optimized.geojson", driver="GeoJSON")
                else:
                    logger.info("Skipping benchmark_optimized.geojson export (export_geojson disabled).")
                    file_stats['visits_out'] = int(len(df_file2))

                mode_report['per_file'].append(file_stats)
            except Exception as e:
                logger.warn(f"Failed exporting benchmark optimized geometry; continuing. Reason: {e}")
        except Exception as e:
            logger.warn(f"Benchmark optimization failed; continuing with original benchmark only. Reason: {e}")
            benchmark_opt_gdf = None

    set_step(0, "done")

    # ---------- Step 1: Scan folders ----------
    set_step(1)
    del_csv_files, del_non_csv = scan_folder_files(settings.delivery_folder) if settings.delivery_folder else ([], [])
    pup_csv_files, pup_non_csv = scan_folder_files(settings.pickup_folder) if settings.pickup_folder else ([], [])
    if del_non_csv:
        logger.warn(f"Delivery folder: skipped {len(del_non_csv)} non-CSV files.")
    if pup_non_csv:
        logger.warn(f"Pickup folder: skipped {len(pup_non_csv)} non-CSV files.")
    logger.info(f"Delivery CSVs: {len(del_csv_files)} | Pickup CSVs: {len(pup_csv_files)}")
    try:
        _inputs_ctx.update({
            "delivery_csv_files": int(len(del_csv_files)),
            "pickup_csv_files": int(len(pup_csv_files)),
        })
    except Exception:
        pass
    if not del_csv_files and not pup_csv_files:
        raise RuntimeError("No CSV files found in either selected folder.")
    set_step(1, "done")

    # ---------- Step 1.5: Dedicated-client geofences + Parquet DB ----------
    # These are used by the Step 2 ingestion stage, but we resolve them once here.

    def _infer_app_root() -> Path:
        """Best-effort guess of the app root folder.

        Preference order:
          1) If Area.csv is under Inputs/Configuration/, use its grand-parent.
          2) If delivery/pickup folder is under Inputs/Historical_*/, use its parent.
          3) Else, use Area.csv parent.
        """
        try:
            a = Path(settings.area_csv).resolve()
            parts = [p.name.lower() for p in a.parents]
            # .../Inputs/Configuration/Area.csv
            if a.parent.name.lower() == "configuration" and a.parent.parent.name.lower() == "inputs":
                return a.parent.parent.parent
        except Exception:
            pass
        for f in (settings.delivery_folder, settings.pickup_folder):
            try:
                fp = Path(f).resolve()
                if fp.parent.name.lower() in ("historical_deliveries", "historical_pickups") and fp.parent.parent.name.lower() == "inputs":
                    return fp.parent.parent.parent
            except Exception:
                continue
        try:
            return Path(settings.area_csv).resolve().parent
        except Exception:
            return Path(".").resolve()

    app_root = _infer_app_root()

    # Resolve Dedicated_Clients.csv
    dedicated_clients_path = None
    geofences = []
    if getattr(settings, "use_dedicated_clients", True) and load_dedicated_geofences is not None:
        candidates = []
        if getattr(settings, "dedicated_clients_csv", None):
            candidates.append(Path(settings.dedicated_clients_csv))
        candidates.extend([
            app_root / "Inputs" / "Configuration" / "Dedicated_Clients.csv",
            app_root / "Dedicated_Clients.csv",
            Path(settings.area_csv).resolve().parent / "Dedicated_Clients.csv",
        ])
        for c in candidates:
            try:
                if c and c.exists():
                    dedicated_clients_path = c
                    break
            except Exception:
                continue
        if dedicated_clients_path:
            try:
                geofences = load_dedicated_geofences(dedicated_clients_path)
                logger.info(f"Dedicated-client geofences loaded: {len(geofences)} polygon(s) from {dedicated_clients_path.name}")
            except Exception as e:
                logger.warn(f"Failed loading Dedicated_Clients.csv; continuing without exclusions. Reason: {e}")
                geofences = []

    # Step 5: record dedicated clients path for ingestion report
    ingestion_report['dedicated_clients_csv'] = str(dedicated_clients_path) if dedicated_clients_path else None

    # Step 4: snapshot and record dedicated-client exclusion configuration
    try:
        dc_hash = (hash_file_bytes(dedicated_clients_path) if dedicated_clients_path and Path(dedicated_clients_path).exists() else "")
        _exclusions_ctx.update({
            "use_dedicated_clients": bool(getattr(settings, "use_dedicated_clients", True)),
            "dedicated_clients_csv": str(dedicated_clients_path) if dedicated_clients_path else None,
            "dedicated_clients_hash": dc_hash,
            "geofences_count": int(len(geofences or [])),
        })
        if dedicated_clients_path and Path(dedicated_clients_path).exists():
            try:
                shutil.copy2(str(dedicated_clients_path), str(outdir / 'Dedicated_Clients_snapshot.csv'))
            except Exception:
                pass
        if geofences:
            try:
                _gf = gpd.GeoDataFrame(
                    [{"name": g.name, "delivery": bool(g.delivery_flag), "pickup": bool(g.pickup_flag), "geometry": g.polygon} for g in geofences],
                    geometry='geometry', crs='EPSG:4326'
                )
                _gf.to_file(outdir / 'Dedicated_Geofences.geojson', driver='GeoJSON')
            except Exception:
                pass
    except Exception:
        pass

    # Resolve Parquet DB
    parquet_db = None
    if getattr(settings, "use_parquet_db", True) and ParquetDB is not None:
        pdb_dir = getattr(settings, "parquet_db_dir", None)
        if pdb_dir is None:
            pdb_dir = app_root / "parquet_db"
        try:
            parquet_db = ParquetDB(Path(pdb_dir), logger=logger)
            if not parquet_db.can_use:
                logger.warn("pyarrow not available; Parquet DB disabled (CSV parsing will be used).")
                parquet_db = None
            else:
                logger.info(f"Parquet DB folder: {Path(pdb_dir).resolve()}")
                ingestion_report['parquet_db_dir'] = str(Path(pdb_dir).resolve())
        except Exception as e:
            logger.warn(f"Parquet DB init failed; continuing without. Reason: {e}")
            parquet_db = None

    # ---------- Ingest helper ----------
    def ingest_mode(name: str, csv_files: List[Path], years_months: Dict[int, List[int]], mode: ModeSettings):
        mode_report: Dict[str, Any] = {
            'mode': str(name),
            'source': None,
            'csv_files_count': int(len(csv_files or [])),
            'csv_folder': str(csv_files[0].parent) if csv_files else None,
            'years_months_filter': years_months,
            'group_mode': getattr(mode, 'group_mode', None),
            'ignore_hub_radius_m': float(getattr(settings, 'ignore_hub_radius_m', 0.0)),
            'dedicated_geofences_count': int(len(geofences or [])),
            'dedicated_clients_csv': str(dedicated_clients_path) if dedicated_clients_path else None,
            'totals': {},
            'per_file': [],
            'warnings': [],
            'errors': [],
        }
        ingestion_report['modes'][str(name)] = mode_report

        # returns: (agg_gdf, speed_df_sample)
        # Helper: filter a (Geo)DataFrame by selected years/months.
        def _filter_year_month(df: pd.DataFrame) -> pd.DataFrame:
            if df is None or df.empty or not years_months:
                return df
            if "year" not in df.columns or "month" not in df.columns:
                return df
            mask = pd.Series(False, index=df.index)
            for y, ms in years_months.items():
                ms_set = set(ms or [])
                mask |= ((df["year"] == int(y)) & (df["month"].isin(ms_set)))
            return df.loc[mask]

        # Prefer Parquet DB when enabled. This avoids re-reading CSVs on each run.
        if parquet_db is not None:
            speed_cap = max(50_000, int(settings.speed_learning_max_points // 2))
            expected = parquet_db.compute_manifest(
                mode=name,
                csv_files=csv_files,
                aoi_poly=aoi_poly,
                hub_lat=float(settings.main_hub_lat),
                hub_lon=float(settings.main_hub_lon),
                ignore_hub_radius_m=float(settings.ignore_hub_radius_m),
                group_mode=mode.group_mode,
                dedicated_clients_csv=dedicated_clients_path,
            )

            try:
                if parquet_db.is_up_to_date(name, expected, csv_files):
                    df_agg, speed_df = parquet_db.load(name)
                    logger.info(f"{name}: loaded from Parquet DB.")
                    mode_report['source'] = 'parquet_loaded'
                    mode_report['totals'].update({
                        'visits_in_parquet': int(len(df_agg) if df_agg is not None else 0),
                        'speed_in_parquet': int(len(speed_df) if speed_df is not None else 0),
                    })
                    try:
                        _man_path = Path(parquet_db.db_dir) / f"{name}.manifest.json"
                        _man = json.loads(_man_path.read_text(encoding="utf-8")) if _man_path.exists() else expected
                    except Exception:
                        _man_path = None
                        _man = expected
                    _parquet_ctx[name] = {"action": "loaded", "manifest_path": str(_man_path) if _man_path else None, "manifest": _man}
                else:
                    if not csv_files:
                        logger.warn(f"{name}: Parquet DB missing or outdated, and no CSVs found to rebuild.")
                        df_agg = pd.DataFrame()
                        speed_df = pd.DataFrame(columns=["ruta","lat","lon","fecha_dt","ts","hm_norm","year","month","day"])
                    else:
                        logger.info(f"{name}: building Parquet DB (one-time). This will speed up future runs.")
                        df_agg, speed_df, _manifest_used, _ing_rep = parquet_db.rebuild(
                            mode=name,
                            csv_files=csv_files,
                            aoi_poly=aoi_poly,
                            hub_lat=float(settings.main_hub_lat),
                            hub_lon=float(settings.main_hub_lon),
                            ignore_hub_radius_m=float(settings.ignore_hub_radius_m),
                            group_mode=mode.group_mode,
                            chunksize=int(settings.csv_chunksize),
                            speed_cap=int(speed_cap),
                            merge_batch_files=int(getattr(settings, "parquet_merge_batch_files", 10) or 10),
                            keep_parts=bool(getattr(settings, "parquet_keep_parts", False)),
                            dedicated_clients_csv=dedicated_clients_path,
                            fences=geofences,
                            exclude_cb=exclude_points_by_geofence,
                            cancel_cb=cancel_flag,
                            fwd_transformer=fwd,
                            hub_xy=hub_xy,
                            aoi_bounds=aoi_poly.bounds,
                            iter_csv_fn=iter_csv_best_effort,
                        )
                        _parquet_ctx[name] = {"action": "rebuilt", "manifest_path": str(Path(parquet_db.db_dir) / f"{name}.manifest.json"), "manifest": _manifest_used}
                        mode_report['source'] = 'parquet_rebuilt'
                        try:
                            if isinstance(_ing_rep, dict):
                                mode_report['per_file'] = _ing_rep.get('per_file', [])
                                mode_report['totals'].update(_ing_rep.get('totals', {}))
                                mode_report['totals']['speed_sample_written'] = int(_ing_rep.get('speed_sample_written', 0))
                        except Exception:
                            pass

                df_agg = _filter_year_month(df_agg)
                try:
                    mode_report['totals']['visits_after_filter'] = int(len(df_agg) if df_agg is not None else 0)
                except Exception:
                    pass
                speed_df = _filter_year_month(speed_df)
                try:
                    mode_report['totals']['speed_after_filter'] = int(len(speed_df) if speed_df is not None else 0)
                except Exception:
                    pass
                df_agg = df_agg.copy() if df_agg is not None else pd.DataFrame()
                if df_agg is None or df_agg.empty:
                    empty = gpd.GeoDataFrame(columns=["lat","lon","ts","year","month","day","hm_norm","stops","piezas","pieces","fecha_key","geometry"], geometry="geometry", crs="EPSG:4326")
                    return empty, speed_df
                agg_gdf = gpd.GeoDataFrame(df_agg, geometry=gpd.points_from_xy(df_agg["lon"], df_agg["lat"]), crs="EPSG:4326")
                return agg_gdf, speed_df
            except Exception as e:
                logger.warn(f"{name}: Parquet DB failed; falling back to CSV ingestion. Reason: {e}")
                try:
                    mode_report['errors'].append({'stage':'parquet_db','error': str(e)})
                except Exception:
                    pass

        if not csv_files:
            empty = gpd.GeoDataFrame(columns=["lat","lon","ts","year","month","day","hm_norm","stops","piezas","pieces","fecha_key","geometry"], geometry="geometry", crs="EPSG:4326")
            return empty, pd.DataFrame(columns=["ruta","lat","lon","fecha_dt","ts","hm_norm","year","month","day"])

        cache_key = hash_obj({
            "code_version": "fix10",
            "name": name,
            "folder": str(csv_files[0].parent) if csv_files else "",
            "fingerprint": fingerprint_files(csv_files),
            "years_months": years_months,
            "group_mode": mode.group_mode,
            "dedicated_clients_hash": (hash_file_bytes(dedicated_clients_path) if dedicated_clients_path and Path(dedicated_clients_path).exists() else ""),
            "ignore_hub_radius_m": float(settings.ignore_hub_radius_m),
            "hub": (float(settings.main_hub_lat), float(settings.main_hub_lon)),
            "aoi_wkb": aoi_poly.wkb_hex,
            "chunksize": int(settings.csv_chunksize),
        })

        agg_name = f"{name}_agg"
        speed_name = f"{name}_speed_sample"
        if settings.enable_cache and cache.exists(cache_key, agg_name, "joblib") and cache.exists(cache_key, speed_name, "joblib"):
            logger.info(f"{name}: using cached parsed+aggregated dataset.")
            cache_stats["hits"] += 1
            cache_stats["notes"].append(f"{name}_dataset")
            return cache.load_joblib(cache_key, agg_name), cache.load_joblib(cache_key, speed_name)

        logger.info(f"{name}: ingesting CSVs in chunks...")
        aoi_minx, aoi_miny, aoi_maxx, aoi_maxy = aoi_poly.bounds
        ignore_r2 = float(settings.ignore_hub_radius_m) ** 2

        visit_parts: List[pd.DataFrame] = []
        speed_parts: List[pd.DataFrame] = []
        speed_keep = 0
        speed_cap = max(50_000, int(settings.speed_learning_max_points // 2))  # per-mode cap
        rows_in = 0
        rows_kept = 0

        rows_missing_latlon = 0
        rows_missing_time = 0
        rows_after_year_month = 0
        rows_after_bbox = 0
        rows_in_aoi = 0
        rows_removed_hub = 0
        rows_removed_geofence = 0
        files_skipped = 0

        for p in csv_files:
            file_stats = {
                'file': p.name,
                'rows_in': 0,
                'rows_missing_latlon': 0,
                'rows_missing_time': 0,
                'rows_after_dropna': 0,
                'rows_after_year_month': 0,
                'rows_after_bbox': 0,
                'rows_in_aoi': 0,
                'rows_removed_hub': 0,
                'rows_removed_geofence': 0,
                'rows_kept_final': 0,
                'speed_sample_added': 0,
                'visits_out': 0,
                'skipped': False,
                'skip_reason': None,
                'warnings': [],
            }
            visit_parts_file: List[pd.DataFrame] = []
            warned_missing_cols = False
            warned_missing_ruta = False
            warned_missing_time = False
            try:
                for chunk in iter_csv_best_effort(p, chunksize=int(settings.csv_chunksize)):
                    _check_cancel()
                    rows_in += len(chunk)
                    file_stats['rows_in'] += int(len(chunk))
                    if "lat" not in chunk.columns or "lon" not in chunk.columns:
                        logger.warn(f"{name}: {p.name}: missing lat/lon columns after parsing; skipped chunk.")
                        continue

                    # ensure parsed time fields exist
                    for _c in ("ts", "year", "month", "day"):
                        if _c not in chunk.columns:
                            if not warned_missing_cols:
                                logger.warn(f"{name}: {p.name}: missing critical time field(s) after parsing; skipping file.")
                                warned_missing_cols = True
                            chunk = None
                            break
                    if chunk is None:
                        break

                    if "ruta" not in chunk.columns:
                        if not warned_missing_ruta:
                            logger.warn(f"{name}: {p.name}: missing Ruta column; using UNKNOWN.")
                            warned_missing_ruta = True
                        chunk["ruta"] = "UNKNOWN"

                    if hasattr(chunk, "__len__") and len(chunk) and chunk["ts"].isna().mean() > 0.8 and not warned_missing_time:
                        logger.warn(f"{name}: {p.name}: many rows missing valid fecha/hora; they will be dropped.")
                        warned_missing_time = True

                    # numeric coords
                    chunk["lat"] = pd.to_numeric(chunk["lat"], errors="coerce")
                    chunk["lon"] = pd.to_numeric(chunk["lon"], errors="coerce")
                    try:
                        _mll = chunk['lat'].isna() | chunk['lon'].isna()
                        rows_missing_latlon += int(_mll.sum())
                        file_stats['rows_missing_latlon'] += int(_mll.sum())
                    except Exception:
                        pass
                    try:
                        _mt = chunk['ts'].isna() | chunk['year'].isna() | chunk['month'].isna() | chunk['day'].isna()
                        rows_missing_time += int(_mt.sum())
                        file_stats['rows_missing_time'] += int(_mt.sum())
                    except Exception:
                        pass
                    chunk = chunk.dropna(subset=["lat","lon","ts","year","month","day"])
                    file_stats['rows_after_dropna'] += int(len(chunk))
                    if chunk.empty:
                        continue

                    # year/month filter
                    if years_months:
                        mask = pd.Series(False, index=chunk.index)
                        for y, ms in years_months.items():
                            ms_set = set(ms or [])
                            mask |= ((chunk["year"] == int(y)) & (chunk["month"].isin(ms_set)))
                        chunk = chunk.loc[mask]
                        rows_after_year_month += int(len(chunk))
                        file_stats['rows_after_year_month'] += int(len(chunk))
                        if chunk.empty:
                            continue

                    # bbox prefilter
                    _before_bbox = int(len(chunk))
                    chunk = chunk.loc[
                        (chunk["lon"] >= aoi_minx) & (chunk["lon"] <= aoi_maxx) &
                        (chunk["lat"] >= aoi_miny) & (chunk["lat"] <= aoi_maxy)
                    ]
                    rows_after_bbox += int(len(chunk))
                    file_stats['rows_after_bbox'] += int(len(chunk))
                    if chunk.empty:
                        continue

                    # AOI + ignore-radius filter
                    gdf = gpd.GeoDataFrame(chunk, geometry=gpd.points_from_xy(chunk["lon"], chunk["lat"]), crs="EPSG:4326")
                    gdf = gdf[gdf.geometry.within(aoi_poly)]
                    rows_in_aoi += int(len(gdf))
                    file_stats['rows_in_aoi'] += int(len(gdf))
                    if gdf.empty:
                        continue

                    # ignore hub radius
                    if ignore_r2 > 0:
                        xs, ys = fwd.transform(gdf["lon"].to_numpy(), gdf["lat"].to_numpy())
                        dx = xs - hub_xy[0]; dy = ys - hub_xy[1]
                        _before_hub = int(len(gdf))
                        keep = (dx*dx + dy*dy) > ignore_r2
                        gdf = gdf.loc[keep]
                        _removed_hub = max(0, _before_hub - int(len(gdf)))
                        rows_removed_hub += int(_removed_hub)
                        file_stats['rows_removed_hub'] += int(_removed_hub)
                        if gdf.empty:
                            continue

                    # Dedicated-client geofence exclusion (optional)
                    if geofences and exclude_points_by_geofence is not None:
                        try:
                            gdf, removed = exclude_points_by_geofence(gdf, geofences, name)
                            rows_removed_geofence += int(removed or 0)
                            file_stats['rows_removed_geofence'] += int(removed or 0)
                            if removed:
                                # Do not spam logs per chunk; just count via rows_kept.
                                pass
                            if gdf.empty:
                                continue
                        except Exception:
                            # Never fail ingestion due to exclusions
                            pass

                    rows_kept += len(gdf)
                    file_stats['rows_kept_final'] += int(len(gdf))

                    # speed-learning sample (keep raw-ish rows)
                    if speed_keep < speed_cap:
                        take = min(len(gdf), speed_cap - speed_keep)
                        # sample if chunk is big to avoid bias toward early files
                        sub = gdf.sample(n=take, random_state=42) if len(gdf) > take else gdf
                        speed_parts.append(sub[["ruta","lat","lon","fecha_dt","ts","hm_norm","year","month","day"]].copy())
                        speed_keep += take
                        file_stats['speed_sample_added'] += int(take)

                    # chunk-level physical visit aggregation (reduces size early)
                    gdf["lat_r"] = gdf["lat"].round(6)
                    gdf["lon_r"] = gdf["lon"].round(6)

                    # route id (needed for benchmark leakage). Not part of physical-visit key per spec,
                    # but we keep a representative route label for each visit.
                    if "ruta" in gdf.columns:
                        gdf["_ruta"] = gdf["ruta"].astype(str).fillna("UNKNOWN")
                    else:
                        gdf["_ruta"] = "UNKNOWN"

                    # pieces handling
                    if "piezas" in gdf.columns:
                        gdf["_p"] = pd.to_numeric(gdf["piezas"], errors="coerce").fillna(0.0)
                    else:
                        gdf["_p"] = 0.0

                    # Fix10: Servicio/Tarifa/TipoCodigo informational metrics (per-row -> per-visit aggregation)
                    svc_allowed = {"SC","CD","SE","SS","CE"}
                    if "servicio" in gdf.columns:
                        _svc = gdf["servicio"].astype(str).fillna("NA").str.strip().str.upper()
                        _svc = _svc.where(_svc.isin(svc_allowed), "NA")
                    else:
                        _svc = pd.Series("NA", index=gdf.index)
                    gdf["_svc"] = _svc

                    # tarifa (already includes piezas per user note)
                    if "tarifa" in gdf.columns:
                        s = gdf["tarifa"].astype(str).str.strip()
                        s = s.str.replace(r"[^0-9,\.\-]", "", regex=True)
                        mask_both = s.str.contains(",") & s.str.contains("\.")
                        s = s.where(~mask_both, s.str.replace(",", "", regex=False))
                        mask_comma_only = s.str.contains(",") & ~s.str.contains("\.")
                        s = s.where(~mask_comma_only, s.str.replace(",", ".", regex=False))
                        s = s.str.replace(",", "", regex=False)
                        gdf["_t"] = pd.to_numeric(s, errors="coerce").fillna(0.0)
                    else:
                        gdf["_t"] = 0.0

                    # sender type buckets (TipoCodigo)
                    if "tipocodigo" in gdf.columns:
                        tc = gdf["tipocodigo"].astype(str).fillna("").str.strip().str.lower()
                    else:
                        tc = pd.Series("", index=gdf.index)
                    is_cash = tc.eq("contado")
                    is_credit = tc.eq("credito") | tc.eq("crédito")
                    is_prepaid = tc.eq("prepago")

                    gdf["_p_cash"] = np.where(is_cash, gdf["_p"].to_numpy(), 0.0)
                    gdf["_p_credit"] = np.where(is_credit, gdf["_p"].to_numpy(), 0.0)
                    gdf["_p_prepaid"] = np.where(is_prepaid, gdf["_p"].to_numpy(), 0.0)

                    # servicio buckets (piezas + tarifa)
                    for _code in ["SC","CD","SE","SS","CE","NA"]:
                        _m = gdf["_svc"].eq(_code)
                        gdf[f"_p_srv_{_code}"] = np.where(_m, gdf["_p"].to_numpy(), 0.0)
                        gdf[f"_t_srv_{_code}"] = np.where(_m, gdf["_t"].to_numpy(), 0.0)

                    keys = ["year","month","day","hm_norm","lat_r","lon_r"]
                    if mode.group_mode == "visit_sum_pieces":
                        pieces_agg = "sum"
                        tarifa_agg = "sum"
                    else:
                        # "visit": keep a conservative representative value (max)
                        pieces_agg = "max"
                        tarifa_agg = "max"

                    agg = gdf.groupby(keys, as_index=False).agg(
                        lat=("lat","mean"),
                        lon=("lon","mean"),
                        ts=("ts","min"),
                        piezas=("_p", pieces_agg),
                        tarifa=("_t", tarifa_agg),
                        ruta=("_ruta", "first"),
                        pieces_sender_cash=("_p_cash", pieces_agg),
                        pieces_sender_credit=("_p_credit", pieces_agg),
                        pieces_sender_prepaid=("_p_prepaid", pieces_agg),
                        pieces_srv_SC=("_p_srv_SC", pieces_agg),
                        pieces_srv_CD=("_p_srv_CD", pieces_agg),
                        pieces_srv_SE=("_p_srv_SE", pieces_agg),
                        pieces_srv_SS=("_p_srv_SS", pieces_agg),
                        pieces_srv_CE=("_p_srv_CE", pieces_agg),
                        pieces_srv_NA=("_p_srv_NA", pieces_agg),
                        tarifa_srv_SC=("_t_srv_SC", tarifa_agg),
                        tarifa_srv_CD=("_t_srv_CD", tarifa_agg),
                        tarifa_srv_SE=("_t_srv_SE", tarifa_agg),
                        tarifa_srv_SS=("_t_srv_SS", tarifa_agg),
                        tarifa_srv_CE=("_t_srv_CE", tarifa_agg),
                        tarifa_srv_NA=("_t_srv_NA", tarifa_agg),
                    )
                    agg["stops"] = 1.0
                    agg["fecha_key"] = (agg["year"].astype(int).astype(str).str.zfill(4) + "-" +
                                        agg["month"].astype(int).astype(str).str.zfill(2) + "-" +
                                        agg["day"].astype(int).astype(str).str.zfill(2))
                    visit_parts_file.append(agg)

                # end-of-file: collapse to exact per-file visit rows (reduces RAM)
                if warned_missing_cols:
                    file_stats['skipped'] = True
                    file_stats['skip_reason'] = 'missing critical time field(s) after parsing'
                    files_skipped += 1

                if visit_parts_file:
                    df_file = pd.concat(visit_parts_file, ignore_index=True)
                    if 'ruta' not in df_file.columns:
                        df_file['ruta'] = 'UNKNOWN'
                    # keys are already present as columns from chunk aggregation
                    keys = ['year','month','day','hm_norm','lat_r','lon_r']
                    if mode.group_mode == 'visit_sum_pieces':
                        piezas_agg = 'sum'
                        tarifa_agg = 'sum'
                    else:
                        piezas_agg = 'max'
                        tarifa_agg = 'max'

                    df_file2 = df_file.groupby(keys, as_index=False).agg(
                        lat=('lat','mean'),
                        lon=('lon','mean'),
                        ts=('ts','min'),
                        piezas=('piezas', piezas_agg),
                        tarifa=('tarifa', tarifa_agg),
                        pieces_sender_cash=('pieces_sender_cash', piezas_agg),
                        pieces_sender_credit=('pieces_sender_credit', piezas_agg),
                        pieces_sender_prepaid=('pieces_sender_prepaid', piezas_agg),
                        pieces_srv_SC=('pieces_srv_SC', piezas_agg),
                        pieces_srv_CD=('pieces_srv_CD', piezas_agg),
                        pieces_srv_SE=('pieces_srv_SE', piezas_agg),
                        pieces_srv_SS=('pieces_srv_SS', piezas_agg),
                        pieces_srv_CE=('pieces_srv_CE', piezas_agg),
                        pieces_srv_NA=('pieces_srv_NA', piezas_agg),
                        tarifa_srv_SC=('tarifa_srv_SC', tarifa_agg),
                        tarifa_srv_CD=('tarifa_srv_CD', tarifa_agg),
                        tarifa_srv_SE=('tarifa_srv_SE', tarifa_agg),
                        tarifa_srv_SS=('tarifa_srv_SS', tarifa_agg),
                        tarifa_srv_CE=('tarifa_srv_CE', tarifa_agg),
                        tarifa_srv_NA=('tarifa_srv_NA', tarifa_agg),
                        fecha_key=('fecha_key','first'),
                        ruta=('ruta','first'),
                    )
                    df_file2['stops'] = 1.0
                    df_file2['pieces'] = pd.to_numeric(df_file2.get('piezas', 0.0), errors='coerce').fillna(0.0)
                    visit_parts.append(df_file2)
                    file_stats['visits_out'] = int(len(df_file2))

                # Always record file-level stats
                mode_report['per_file'].append(file_stats)

            except Exception as e:
                logger.warn(f"{name}: failed reading {p.name}; skipped file. Reason: {e}")
                files_skipped += 1
                file_stats['skipped'] = True
                file_stats['skip_reason'] = str(e)
                mode_report['per_file'].append(file_stats)
        if not visit_parts:
            out = gpd.GeoDataFrame(columns=["lat","lon","ts","year","month","day","hm_norm","stops","piezas","pieces","fecha_key","geometry"], geometry="geometry", crs="EPSG:4326")
            speed_df = pd.concat(speed_parts, ignore_index=True) if speed_parts else pd.DataFrame(columns=["ruta","lat","lon","fecha_dt","ts","hm_norm","year","month","day"])
            if settings.enable_cache:
                cache.save_joblib(cache_key, agg_name, out)
                cache.save_joblib(cache_key, speed_name, speed_df)
                cache_stats["saves"] += 1
                cache_stats["notes"].append(f"{name}_dataset")
            return out, speed_df

        visits = pd.concat(visit_parts, ignore_index=True)
        if "ruta" not in visits.columns:
            visits["ruta"] = "UNKNOWN"
        # final collapse across chunks/files
        keys = ["year","month","day","hm_norm","lat_r","lon_r"]
        if mode.group_mode == "visit_sum_pieces":
            piezas_agg = "sum"
            tarifa_agg = "sum"
        else:
            piezas_agg = "max"
            tarifa_agg = "max"
        final = visits.groupby(keys, as_index=False).agg(
            lat=("lat","mean"),
            lon=("lon","mean"),
            ts=("ts","min"),
            piezas=("piezas", piezas_agg),
            tarifa=("tarifa", tarifa_agg),
            pieces_sender_cash=("pieces_sender_cash", piezas_agg),
            pieces_sender_credit=("pieces_sender_credit", piezas_agg),
            pieces_sender_prepaid=("pieces_sender_prepaid", piezas_agg),
            pieces_srv_SC=("pieces_srv_SC", piezas_agg),
            pieces_srv_CD=("pieces_srv_CD", piezas_agg),
            pieces_srv_SE=("pieces_srv_SE", piezas_agg),
            pieces_srv_SS=("pieces_srv_SS", piezas_agg),
            pieces_srv_CE=("pieces_srv_CE", piezas_agg),
            pieces_srv_NA=("pieces_srv_NA", piezas_agg),
            tarifa_srv_SC=("tarifa_srv_SC", tarifa_agg),
            tarifa_srv_CD=("tarifa_srv_CD", tarifa_agg),
            tarifa_srv_SE=("tarifa_srv_SE", tarifa_agg),
            tarifa_srv_SS=("tarifa_srv_SS", tarifa_agg),
            tarifa_srv_CE=("tarifa_srv_CE", tarifa_agg),
            tarifa_srv_NA=("tarifa_srv_NA", tarifa_agg),
            fecha_key=("fecha_key", "first"),
            ruta=("ruta", "first"),
        )
        if "ruta" not in final.columns:
            final["ruta"] = "UNKNOWN"
        final["stops"] = 1.0
        final["pieces"] = final["piezas"].astype(float)

        agg_gdf = gpd.GeoDataFrame(final, geometry=gpd.points_from_xy(final["lon"], final["lat"]), crs="EPSG:4326")
        speed_df = pd.concat(speed_parts, ignore_index=True) if speed_parts else pd.DataFrame(columns=["ruta","lat","lon","fecha_dt","ts","hm_norm","year","month","day"])

        mode_report['source'] = 'csv_ingestion'
        mode_report['totals'].update({
            'rows_in': int(rows_in),
            'rows_missing_latlon': int(rows_missing_latlon),
            'rows_missing_time': int(rows_missing_time),
            'rows_after_year_month': int(rows_after_year_month),
            'rows_after_bbox': int(rows_after_bbox),
            'rows_in_aoi': int(rows_in_aoi),
            'rows_removed_hub': int(rows_removed_hub),
            'rows_removed_geofence': int(rows_removed_geofence),
            'rows_kept_final': int(rows_kept),
            'visits_out': int(len(agg_gdf)),
            'speed_sample_out': int(len(speed_df)),
            'files_skipped': int(files_skipped),
        })
        logger.info(f"{name}: rows_in={rows_in:,} | rows_kept_in_aoi={rows_kept:,} | visits={len(agg_gdf):,} | speed_sample={len(speed_df):,}")
        if settings.enable_cache:
            cache.save_joblib(cache_key, agg_name, agg_gdf)
            cache.save_joblib(cache_key, speed_name, speed_df)
            cache_stats["saves"] += 1
            cache_stats["notes"].append(f"{name}_dataset")

        return agg_gdf, speed_df

    # ---------- Steps 2-5: Parse, filter, AOI/ignore-radius, aggregate ----------
    set_step(2)
    del_ag, del_speed = ingest_mode("delivery", del_csv_files, settings.years_months_delivery, settings.mode_delivery)
    pup_ag, pup_speed = ingest_mode("pickup", pup_csv_files, settings.years_months_pickup, settings.mode_pickup)
    set_step(2, "done")
    set_step(3, "done")
    set_step(4, "done")
    set_step(5, "done")

    # Step 5: write ingestion validation report
    try:
        write_json(ingestion_report_path, json_safe(ingestion_report))
        logger.info(f"Wrote ingestion_report.json: {ingestion_report_path}")
    except Exception as e:
        logger.warn(f"Failed writing ingestion_report.json; continuing. Reason: {e}")


    # Build Mixed aggregated visits as union of Delivery + Pickup within selected timeframes

    def _union_visits(a: gpd.GeoDataFrame, b: gpd.GeoDataFrame, mode: ModeSettings) -> gpd.GeoDataFrame:
        """Union two aggregated visit datasets into a Mixed dataset, preserving Fix10 informational columns."""
        if (a is None or a.empty) and (b is None or b.empty):
            return gpd.GeoDataFrame(columns=["lat","lon","ts","year","month","day","hm_norm","stops","piezas","pieces","fecha_key","geometry"], geometry="geometry", crs="EPSG:4326")
        parts = []
        if a is not None and not a.empty:
            parts.append(a.drop(columns=[c for c in ["index_right"] if c in a.columns], errors="ignore"))
        if b is not None and not b.empty:
            parts.append(b.drop(columns=[c for c in ["index_right"] if c in b.columns], errors="ignore"))
        df = pd.concat(parts, ignore_index=True)
        if "ruta" not in df.columns:
            df["ruta"] = "UNKNOWN"
        # ensure key columns exist
        if "lat_r" not in df.columns:
            df["lat_r"] = df["lat"].round(6)
        if "lon_r" not in df.columns:
            df["lon_r"] = df["lon"].round(6)
        df["pieces"] = pd.to_numeric(df.get("pieces", df.get("piezas", 0.0)), errors="coerce").fillna(0.0)

        # ensure Fix10 columns exist
        svc_codes = ["SC","CD","SE","SS","CE","NA"]
        for code in svc_codes:
            for c in (f"pieces_srv_{code}", f"tarifa_srv_{code}"):
                if c not in df.columns:
                    df[c] = 0.0
        for c in ("tarifa","pieces_sender_cash","pieces_sender_credit","pieces_sender_prepaid"):
            if c not in df.columns:
                df[c] = 0.0

        # numeric coercion
        num_cols = ["pieces","tarifa","pieces_sender_cash","pieces_sender_credit","pieces_sender_prepaid"]
        num_cols += [f"pieces_srv_{c}" for c in svc_codes] + [f"tarifa_srv_{c}" for c in svc_codes]
        for c in num_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

        keys = ["year","month","day","hm_norm","lat_r","lon_r"]
        if mode.group_mode == "visit_sum_pieces":
            piezas_agg = "sum"
            tarifa_agg = "sum"
        else:
            piezas_agg = "max"
            tarifa_agg = "max"

        agg_kwargs = dict(
            lat=("lat","mean"),
            lon=("lon","mean"),
            ts=("ts","min"),
            piezas=("pieces", piezas_agg),
            tarifa=("tarifa", tarifa_agg),
            fecha_key=("fecha_key","first"),
            ruta=("ruta", "first"),
            pieces_sender_cash=("pieces_sender_cash", piezas_agg),
            pieces_sender_credit=("pieces_sender_credit", piezas_agg),
            pieces_sender_prepaid=("pieces_sender_prepaid", piezas_agg),
        )
        for code in svc_codes:
            agg_kwargs[f"pieces_srv_{code}"] = (f"pieces_srv_{code}", piezas_agg)
            agg_kwargs[f"tarifa_srv_{code}"] = (f"tarifa_srv_{code}", tarifa_agg)

        out = df.groupby(keys, as_index=False).agg(**agg_kwargs)
        out["stops"] = 1.0
        out["pieces"] = out["piezas"].astype(float)
        return gpd.GeoDataFrame(out, geometry=gpd.points_from_xy(out["lon"], out["lat"]), crs="EPSG:4326")


    mix_ag = _union_visits(del_ag, pup_ag, settings.mode_mixed)

    # ---------- Step 6: OSM network + barriers ----------
    set_step(6)
    osm_key = hash_obj({"aoi_wkb": aoi_poly.wkb_hex, "network": "drive"})
    osm_res = build_osm_graph(aoi_poly, logger=logger, cache_mgr=cache, cache_key=osm_key)
    G = osm_res.graph
    barriers_gdf = osm_res.barriers_gdf
    streets_gdf = getattr(osm_res, 'streets_gdf', None)
    streets_utm = None
    streets_sindex = None
    if streets_gdf is not None and len(streets_gdf) > 0:
        try:
            streets_utm = streets_gdf.to_crs(utm)
            streets_sindex = streets_utm.sindex
        except Exception as e:
            logger.warn(f'Could not project streets for Area/Streets metric: {e}')
            streets_utm = None
            streets_sindex = None
    set_step(6, "done")

    # Precompute graph node coordinates in Web Mercator (EPSG:3857).
    # Used as a fallback to split overloaded polygons even when demand points are sparse.
    node_x_3857 = None
    node_y_3857 = None
    try:
        # NOTE: Do NOT import `Transformer` here without aliasing.
        # `run_polygon_generator()` uses the module-level `Transformer` earlier (UTM projection).
        # A local import like `from pyproj import Transformer` would make `Transformer` a local
        # variable in this function and can trigger an `UnboundLocalError` above.
        from pyproj import Transformer as _Transformer

        tx_4326_3857 = _Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
        # OSMnx graphs store lon/lat as node attributes x/y.
        _lon = np.array([float(d.get("x")) for _, d in G.nodes(data=True) if d.get("x") is not None], dtype=float)
        _lat = np.array([float(d.get("y")) for _, d in G.nodes(data=True) if d.get("y") is not None], dtype=float)
        if len(_lon) and len(_lat) and len(_lon) == len(_lat):
            node_x_3857, node_y_3857 = tx_4326_3857.transform(_lon, _lat)
    except Exception as e:
        logger.warn(f"Could not precompute graph node coords for overload splitting. Reason: {e}")

    # ---------- Steps 7-9: Speed learning ----------
    # Supports "overall" (single model) or "per_scenario" (delivery/pickup/mixed models).
    set_step(7)
    scope = str(getattr(settings, "speed_learning_scope", "overall") or "overall").lower().strip()
    if scope not in ("overall", "per_scenario"):
        scope = "overall"

    legs_by_key: Dict[str, pd.DataFrame] = {}
    if scope == "per_scenario":
        legs_by_key["delivery"] = _build_legs_for_speed_learning([del_speed], aoi_poly, int(settings.time_gap_minutes), logger,
                                                                  max_points=int(settings.speed_learning_max_points))
        legs_by_key["pickup"] = _build_legs_for_speed_learning([pup_speed], aoi_poly, int(settings.time_gap_minutes), logger,
                                                                max_points=int(settings.speed_learning_max_points))
        legs_by_key["mixed"] = _build_legs_for_speed_learning([del_speed, pup_speed], aoi_poly, int(settings.time_gap_minutes), logger,
                                                               max_points=int(settings.speed_learning_max_points))
    else:
        legs_by_key["overall"] = _build_legs_for_speed_learning([del_speed, pup_speed], aoi_poly, int(settings.time_gap_minutes), logger,
                                                                 max_points=int(settings.speed_learning_max_points))
    set_step(7, "done")

    set_step(8)
    max_legs = int(getattr(settings, "speed_learning_max_legs", 5000) or 5000)
    for k, df_legs in list(legs_by_key.items()):
        legs_by_key[k] = _leg_lengths_from_osm(df_legs, G, logger=logger, max_legs=max_legs)
    set_step(8, "done")

    set_step(9)
    legs_fingerprint = {k: int(len(v)) for k, v in legs_by_key.items()}
    speed_cache_key = hash_obj({
        "osm_key": osm_key,
        "scope": scope,
        "legs_fingerprint": legs_fingerprint,
        "time_gap": int(settings.time_gap_minutes),
        "max_legs": max_legs,
        "use_manual": bool(settings.use_manual_speeds),
        "manual": settings.manual_speeds_kmh if settings.use_manual_speeds else None,
    })

    speed_models: Dict[str, Any] = {}
    if settings.enable_cache and cache.exists(speed_cache_key, "speed_models", "joblib"):
        speed_models = cache.load_joblib(speed_cache_key, "speed_models")
        logger.info(f"Loaded cached speed models: keys={list(speed_models.keys())}")
        cache_stats["hits"] += 1
        cache_stats["notes"].append("speed_models")
    else:
        if settings.use_manual_speeds:
            # Manual models are identical across scenarios.
            sm_manual = manual_speed_model(settings.manual_speeds_kmh or {}, logger=logger)
            if scope == "per_scenario":
                speed_models = {"delivery": sm_manual, "pickup": sm_manual, "mixed": sm_manual}
            else:
                speed_models = {"overall": sm_manual}
        else:
            # Learn from legs (already capped).
            # Note: event timestamps include stop handling time (delivery/pickup), so
            # we subtract an approximate service-time constant per leg before learning
            # speeds. This prevents systematically under-estimating speeds and over-
            # inflating travel-time (stem/step) and utilization.
            for k, df_legs in legs_by_key.items():
                if k == "delivery":
                    svc = float(settings.service_time_delivery_min)
                elif k == "pickup":
                    svc = float(settings.service_time_pickup_min)
                else:
                    svc = 0.5 * (
                        float(settings.service_time_delivery_min)
                        + float(settings.service_time_pickup_min)
                    )
                speed_models[k] = learn_hourly_speeds_from_legs(
                    df_legs,
                    logger=logger,
                    service_time_min=svc,
                )
        if settings.enable_cache:
            cache.save_joblib(speed_cache_key, "speed_models", speed_models)
            cache_stats["saves"] += 1
            cache_stats["notes"].append("speed_models")

    # Convenience: map speed model per polygon scenario.
    if scope == "per_scenario":
        sm_by_scenario = {
            "delivery": speed_models.get("delivery"),
            "pickup": speed_models.get("pickup"),
            "mixed": speed_models.get("mixed"),
        }
        sm = sm_by_scenario.get("mixed") or next(iter(speed_models.values()))
    else:
        sm = speed_models.get("overall") or next(iter(speed_models.values()))
        sm_by_scenario = {"delivery": sm, "pickup": sm, "mixed": sm}

    # apply edge travel times
    depart_hour = int(settings.hub_departure_hour or 7)
    med_speed = float(np.median([sm.speed(h) for h in HOURS])) if sm else 20.0
    depart_speed = float(sm.speed(depart_hour)) if sm else 20.0
    major_highway_types = {"motorway","trunk","primary","secondary","motorway_link","trunk_link","primary_link","secondary_link"}
    use_bias = bool(getattr(settings, "use_boundary_bias", False))
    major_pen = float(getattr(settings, "major_road_penalty_pct", 0.0) or 0.0)
    bridge_pen = float(getattr(settings, "bridge_penalty_pct", 0.0) or 0.0)

    for u, v, k, data in G.edges(keys=True, data=True):
        L = float(data.get("length", 0.0))
        data["travel_time"] = (L * 3.6) / max(med_speed, 1e-6)  # seconds
        data["travel_time_depart"] = (L * 3.6) / max(depart_speed, 1e-6)

        # Phase 6: barrier-aware discouragement (assignment-only weight)
        mult = 1.0
        if use_bias:
            hw = data.get("highway")
            hw_list = []
            if isinstance(hw, (list, tuple, set)):
                hw_list = [str(x) for x in hw]
            elif hw is not None:
                hw_list = [str(hw)]
            is_major = any(h in major_highway_types for h in hw_list)
            if is_major and major_pen > 0:
                mult *= (1.0 + major_pen)
            br = data.get("bridge")
            if br not in (None, False, 0, "no") and bridge_pen > 0:
                mult *= (1.0 + bridge_pen)
        data["travel_time_bias"] = float(data["travel_time"]) * float(mult)

    # Precompute main-hub distance map (departure hour) for quick stem-time estimates.
    main_hub_dist_depart: Dict[int, float] = {}
    try:
        main_node = int(ox.distance.nearest_nodes(G, X=[float(settings.main_hub_lon)], Y=[float(settings.main_hub_lat)])[0])
        main_hub_dist_depart = nx.single_source_dijkstra_path_length(G, main_node, weight="travel_time_depart")
    except Exception as e:
        logger.warn(f"Main-hub distance precompute failed: {e}")
    set_step(9, "done")

    # ---------- Step 10: Parameter suggestion ----------
    set_step(10)
    if settings.suggest_mode:
        try:
            budget_min = float(settings.shift_hours * 60.0 - settings.overhead_minutes)
            radius_min, cap_stops, mega_min = _suggest_params(mix_ag, sm, budget_min, logger=logger)

            # Apply only if unset
            if settings.mode_delivery.cog_radius_min is None:
                settings.mode_delivery.cog_radius_min = float(radius_min)
            if settings.mode_pickup.cog_radius_min is None:
                settings.mode_pickup.cog_radius_min = float(radius_min)
            if settings.mode_mixed.cog_radius_min is None:
                settings.mode_mixed.cog_radius_min = float(radius_min)

            if settings.mode_delivery.cog_capacity is None:
                settings.mode_delivery.cog_capacity = float(cap_stops)
            if settings.mode_pickup.cog_capacity is None:
                settings.mode_pickup.cog_capacity = float(cap_stops)
            if settings.mode_mixed.cog_capacity is None:
                settings.mode_mixed.cog_capacity = float(cap_stops)

            if settings.mode_delivery.megacog_radius_min is None:
                settings.mode_delivery.megacog_radius_min = float(mega_min)
            if settings.mode_pickup.megacog_radius_min is None:
                settings.mode_pickup.megacog_radius_min = float(mega_min)
            if settings.mode_mixed.megacog_radius_min is None:
                settings.mode_mixed.megacog_radius_min = float(mega_min)

            logger.info(
                f"Suggested params: cog_radius_min={radius_min:.1f} min, cap_stops={cap_stops:.1f}, "
                f"megacog_radius_min={mega_min:.1f} min"
            )
        except Exception as e:
            logger.warn(f"Suggest-params failed; continuing. Reason: {e}")
    set_step(10, "done")



    # ---------- Helpers for polygons ----------
    k_explain_logged = set()

    warned_pieces_context = set()

    # ---------- Winsorization helpers (per timeframe, used across K logic) ----------
    def _winsor_clip(vals: np.ndarray, p_lo: float = 10.0, p_hi: float = 90.0) -> Tuple[np.ndarray, float, float]:
        """Winsorize by clipping to percentile bounds.

        Used to reduce weekend/vacation/outlier distortion for daily averages and route-productivity.
        """
        vals = np.asarray(vals, dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            return vals, 0.0, 0.0
        if len(vals) < 8:
            return vals, float(np.min(vals)), float(np.max(vals))
        lo = float(np.percentile(vals, p_lo))
        hi = float(np.percentile(vals, p_hi))
        if hi < lo:
            lo, hi = hi, lo
        return np.clip(vals, lo, hi), lo, hi

    def _winsor_mean(vals: np.ndarray, p_lo: float = 10.0, p_hi: float = 90.0) -> Tuple[float, float, float, float, float]:
        """Return winsorized mean plus diagnostics: (mean, lo, hi, raw_mean, raw_median)."""
        vals = np.asarray(vals, dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            return 0.0, 0.0, 0.0, 0.0, 0.0
        raw_mean = float(np.mean(vals))
        raw_median = float(np.median(vals))
        clipped, lo, hi = _winsor_clip(vals, p_lo=p_lo, p_hi=p_hi)
        m = float(np.mean(clipped)) if len(clipped) else 0.0
        return m, lo, hi, raw_mean, raw_median

    def _daily_series(points: Optional[gpd.GeoDataFrame], metric: str) -> pd.Series:
        if points is None or points.empty or "fecha_key" not in points.columns:
            return pd.Series(dtype=float)
        if metric == "pieces":
            s = pd.to_numeric(points.get("pieces", points.get("piezas", 0.0)), errors="coerce").fillna(0.0)
            return s.groupby(points["fecha_key"]).sum()
        # stops
        if "stops" in points.columns:
            return pd.to_numeric(points["stops"], errors="coerce").fillna(0.0).groupby(points["fecha_key"]).sum()
        return points.groupby("fecha_key").size().astype(float)

    def _effective_metric(points: gpd.GeoDataFrame, desired: str, context: str) -> str:
        """Return an effective capacity metric; fallback to stops if pieces are unavailable."""
        d = (desired or 'stops').lower()
        if d != 'pieces':
            return 'stops'
        if points is None or points.empty:
            return 'pieces'
        if 'pieces' not in points.columns:
            if context not in warned_pieces_context:
                logger.warn(f"{context}: pieces metric selected but no pieces column found; falling back to stops.")
                warned_pieces_context.add(context)
            return 'stops'
        try:
            total = float(pd.to_numeric(points['pieces'], errors='coerce').fillna(0.0).sum())
        except Exception:
            total = 0.0
        if total <= 0.0 and len(points) > 0:
            if context not in warned_pieces_context:
                logger.warn(f"{context}: pieces metric selected but pieces sum is zero; falling back to stops.")
                warned_pieces_context.add(context)
            return 'stops'
        return 'pieces'
    def _route_productivity_stats(mixed_points: gpd.GeoDataFrame) -> Dict[str, Dict[str, float]]:
        """Compute *visits* per route-day (inside AOI) and summarize robustly.

        Fix7 improvements:
          - Still based on **unique stops** (visits), not pieces.
          - Filters route-days to those in the "general demand area" by using a coarse
            MegaCOG-like clustering (DBSCAN) and keeping route-day centroids near any cluster.
          - Uses winsorization + IQR-based bounds so weekends/vacation days and extreme
            routes don't distort the productivity reference.

        Output:
          out['stops']['avg'|'min'|'max'] -> robust reference values (stops/route-day)
        """
        if mixed_points is None or mixed_points.empty:
            return {}
        if "ruta" not in mixed_points.columns or "fecha_key" not in mixed_points.columns:
            return {}

        df = mixed_points[["ruta", "fecha_key"]].copy()
        if "lat_r" in mixed_points.columns and "lon_r" in mixed_points.columns:
            df["lat_r"] = pd.to_numeric(mixed_points["lat_r"], errors="coerce")
            df["lon_r"] = pd.to_numeric(mixed_points["lon_r"], errors="coerce")
        else:
            df["lat_r"] = pd.to_numeric(mixed_points.get("lat"), errors="coerce").round(6)
            df["lon_r"] = pd.to_numeric(mixed_points.get("lon"), errors="coerce").round(6)
        df = df.dropna(subset=["ruta", "fecha_key", "lat_r", "lon_r"])
        if df.empty:
            return {"stops": {"avg": 0.0, "min": 0.0, "max": 0.0}}

        # --- Coarse "demand area" filter via MegaCOG-like clustering ---
        keep_route_days = None
        try:
            # sample unique stop coords for clustering
            uniq_xy = df.drop_duplicates(["lat_r", "lon_r"])[["lon_r", "lat_r"]]
            if len(uniq_xy) > 6000:
                uniq_xy = uniq_xy.sample(n=6000, random_state=42)
            xs, ys = fwd.transform(uniq_xy["lon_r"].to_numpy(dtype=float), uniq_xy["lat_r"].to_numpy(dtype=float))
            coords = np.column_stack([xs, ys])

            med_speed_kmh = float(np.median([sm.speed(h) for h in HOURS])) if sm else 20.0
            mega_min = float(getattr(settings.mode_mixed, "megacog_radius_min", 10.0) or 10.0)
            eps_m = max(300.0, (mega_min * med_speed_kmh * 1000.0 / 60.0))
            if len(coords) >= 250:
                min_samples = int(max(20, min(60, round(len(coords) * 0.004))))
                labs = DBSCAN(eps=float(eps_m), min_samples=min_samples).fit_predict(coords)
                clusts = [int(x) for x in sorted(set(labs)) if int(x) >= 0]
                if clusts:
                    c_idx = {lab: np.where(labs == lab)[0] for lab in clusts}
                    centroids = np.vstack([coords[idx].mean(axis=0) for idx in c_idx.values()])
                    nn = NearestNeighbors(n_neighbors=1, algorithm="ball_tree")
                    nn.fit(centroids)

                    rd = df.drop_duplicates(["ruta", "fecha_key", "lat_r", "lon_r"]).groupby(["ruta", "fecha_key"], as_index=False).agg(
                        lat=("lat_r", "mean"),
                        lon=("lon_r", "mean"),
                    )
                    xs2, ys2 = fwd.transform(rd["lon"].to_numpy(dtype=float), rd["lat"].to_numpy(dtype=float))
                    d, _ = nn.kneighbors(np.column_stack([xs2, ys2]))
                    d = d.reshape(-1)
                    keep = d <= (2.0 * eps_m)
                    keep_route_days = set(zip(rd.loc[keep, "ruta"].astype(str), rd.loc[keep, "fecha_key"].astype(str)))
        except Exception:
            keep_route_days = None

        if keep_route_days is not None and len(keep_route_days) > 0:
            # Vectorized filter (avoid per-row apply)
            keep_keys = {f"{r}|||{d}" for (r, d) in keep_route_days}
            keys = df["ruta"].astype(str) + "|||" + df["fecha_key"].astype(str)
            df = df[keys.isin(keep_keys)]
            if df.empty:
                return {"stops": {"avg": 0.0, "min": 0.0, "max": 0.0}}

        # Unique stops per route-day (dedupe by coordinate)
        uniq = df.drop_duplicates(["ruta", "fecha_key", "lat_r", "lon_r"]).groupby(["ruta", "fecha_key"]).size()
        if uniq.empty:
            return {"stops": {"avg": 0.0, "min": 0.0, "max": 0.0}}

        vals = uniq.astype(float).to_numpy()
        p10 = float(np.percentile(vals, 10)) if len(vals) >= 20 else float(np.min(vals))
        p90 = float(np.percentile(vals, 90)) if len(vals) >= 20 else float(np.max(vals))
        p25 = float(np.percentile(vals, 25))
        p50 = float(np.percentile(vals, 50))
        p75 = float(np.percentile(vals, 75))
        iqr = float(max(p75 - p25, 1.0))
        robust_lo = float(p50 - 1.5 * iqr)
        robust_hi = float(p50 + 1.5 * iqr)

        lo = float(max(4.0, max(p10, robust_lo)))
        hi = float(min(150.0, min(p90, robust_hi)))
        if hi < lo:
            hi = float(max(lo, p90))

        # Winsorize route-day counts and aggregate robustly per route
        w = uniq.clip(lower=lo, upper=hi)
        per_route = w.groupby(level=0).median()  # robust to weekend/vacation days
        pr = per_route.astype(float).to_numpy()
        if len(pr) >= 10:
            ref_min = float(np.percentile(pr, 25))
            ref_avg = float(np.percentile(pr, 50))
            ref_max = float(np.percentile(pr, 85))
        else:
            ref_min = float(np.min(pr))
            ref_avg = float(np.mean(pr))
            ref_max = float(np.max(pr))

        ref_min = float(max(lo, min(ref_min, hi)))
        ref_avg = float(max(lo, min(ref_avg, hi)))
        ref_max = float(max(lo, min(ref_max, hi)))

        return {
            "stops": {
                "avg": ref_avg,
                "min": ref_min,
                "max": ref_max,
                "_trim_lo": float(lo),
                "_trim_hi": float(hi),
                "_n_route_days": int(len(uniq)),
                "_n_routes": int(len(per_route)),
                "_filtered_to_demand_area": bool(keep_route_days is not None),
            }
        }

    def _choose_k(
        points: gpd.GeoDataFrame,
        mode: ModeSettings,
        service_time_min: float,
        route_stats: Optional[Dict[str, Dict[str, float]]] = None,
        log_label: Optional[str] = None,
    ) -> int:
        """Choose K (number of territories) for a scenario/timeframe.

        Priority:
          1) manual override
          2) benchmark count mode
          3) route productivity mode (avg/min/max visits per route-day inside AOI)
          4) explicit capacity value (cog_capacity)
          5) heuristic fallback
        """
        if settings.k_manual_enabled:
            k = int(max(1, settings.k_manual_value))
            if log_label and (log_label not in k_explain_logged):
                logger.info(f"K selection ({log_label}): manual override -> K={k}")
                k_explain_logged.add(log_label)
            return k

        if settings.k_mode == "benchmark" and benchmark_gdf is not None and len(benchmark_gdf):
            k = int(len(benchmark_gdf))
            if log_label and (log_label not in k_explain_logged):
                logger.info(f"K selection ({log_label}): benchmark count -> K={k}")
                k_explain_logged.add(log_label)
            return k

        if points is None or points.empty:
            return 1

        metric = _effective_metric(points, mode.capacity_metric or "stops", "choose_k")
        if str(settings.k_mode).lower() == "route_productivity":
            metric = "stops"

        # Typical-day average (winsorized) so weekends/vacations/outlier days don't distort K.
        daily = _daily_series(points, metric)
        if len(daily):
            avg_d, win_lo, win_hi, raw_mean, raw_med = _winsor_mean(daily.values)
        else:
            avg_d, win_lo, win_hi, raw_mean, raw_med = (0.0, 0.0, 0.0, 0.0, 0.0)

        # 1) Route productivity reference (preferred)
        cap = 0.0
        cap_source = None
        cap_raw = None
        cap_time_capped = None
        ref_key_used = None
        if settings.k_mode == "route_productivity" and route_stats:
            ref_key = (settings.route_productivity_ref or "avg").lower()
            # accept common synonyms
            if ref_key in ("average", "mean"):
                ref_key = "avg"
            elif ref_key in ("minimum",):
                ref_key = "min"
            elif ref_key in ("maximum",):
                ref_key = "max"
            ref_key_used = ref_key

            cap_raw = float(route_stats.get(metric, {}).get(ref_key, 0.0) or 0.0)
            cap = cap_raw

            # Enforce a workday-based upper bound (e.g., 12h) so we don't end up with 60h territories.
            # We approximate per-stop time as service + small intra-stop allowance.
            budget_min = max(60.0, float(settings.shift_hours) * 60.0 - float(settings.overhead_minutes))
            per_stop_min = max(0.1, float(service_time_min)) + 0.5
            max_by_time = max(1.0, budget_min / per_stop_min)
            if cap > 0:
                cap = min(cap, max_by_time)
                cap_time_capped = cap
                cap_source = "route_productivity"

        # 2) Explicit capacity (if set)
        if cap <= 0.0:
            cap = float(mode.cog_capacity) if mode.cog_capacity else 0.0
            if cap > 0.0:
                cap_source = "explicit_capacity"

        if cap > 0.0:
            k = max(1, int(math.ceil(avg_d / cap)))
            k = int(min(max(k, 1), 400))
            if log_label and (log_label not in k_explain_logged):
                if cap_source == "route_productivity":
                    logger.info(
                        f"K selection ({log_label}): route productivity ({ref_key_used}) -> "
                        f"avg_daily_{metric}={avg_d:.1f}, ref_{ref_key_used}_per_route_day={cap_raw:.1f}, "
                        f"time_capped={cap:.1f} (shift_hours={float(settings.shift_hours):.1f}, overhead={float(settings.overhead_minutes):.0f}m) => K={k}. "
                        "Note: benchmark count and speed learning do NOT affect K in this mode."
                    )
                elif cap_source == "explicit_capacity":
                    logger.info(
                        f"K selection ({log_label}): explicit capacity -> "
                        f"avg_daily_{metric}={avg_d:.1f}, capacity={cap:.1f} => K={k}. "
                        "Note: benchmark count does not apply unless K mode is Benchmark."
                    )
                else:
                    logger.info(f"K selection ({log_label}): capacity-derived -> avg_daily_{metric}={avg_d:.1f}, cap={cap:.1f} => K={k}")
                k_explain_logged.add(log_label)
            return k

        # 3) Heuristic fallback (rare): if no benchmark / no route productivity / no explicit capacity
        # Use a conservative default of ~60 stops/day per territory.
        try:
            k = int(max(1, min(400, math.ceil(avg_d / 60.0))))
        except Exception:
            k = 1
        if log_label and (log_label not in k_explain_logged):
            logger.info(
                f"K selection ({log_label}): heuristic fallback -> avg_daily_{metric}={avg_d:.1f} => K={k}"
            )
            k_explain_logged.add(log_label)
        return k

    def _make_seeds(points: gpd.GeoDataFrame, k_target: int, mode: ModeSettings, clip_poly=None) -> gpd.GeoDataFrame:
        """Create MegaCOG seeds from the point cloud.

        We use a daily-COG -> MegaCOG consolidation to produce stable seeds. The
        configured radii/capacity are applied where available.

        Fix5: If there are no points for a scenario/timeframe, still generate a
        single seed at the AOI centroid so the output polygons fully cover the AOI.
        """
        if points is None or points.empty:
            try:
                c = aoi_poly.representative_point()
            except Exception:
                c = aoi_poly.centroid
            return gpd.GeoDataFrame({"seed_id": ["SEED1"], "geometry": [c]}, crs="EPSG:4326")
        # Representative speed (productive hours) to convert minutes->meters.
        med_speed_kmh = float(np.median([sm.speed(h) for h in HOURS])) if sm else 20.0
        use_km = bool(getattr(settings, "radii_in_km", False))
        params = MegaCOGParams(
            k_target=int(max(1, min(k_target, len(points)))),
            capacity_value=float(mode.cog_capacity) if mode.cog_capacity else 0.0,
            radius_min=float(mode.cog_radius_min) if mode.cog_radius_min else 0.0,
            megacog_radius_min=float(mode.megacog_radius_min) if mode.megacog_radius_min else 0.0,
            radius_km=float(mode.cog_radius_km) if (use_km and getattr(mode, "cog_radius_km", None)) else 0.0,
            megacog_radius_km=float(mode.megacog_radius_km) if (use_km and getattr(mode, "megacog_radius_km", None)) else 0.0,
            metric=_effective_metric(points, mode.capacity_metric or "stops", "megacogs"),
            med_speed_kmh=med_speed_kmh,
        )
        seeds = build_megacog_seeds(points, params)
        # ProtoPolygon construction: proto region is formed from MegaCOG centers + their reference points.
        # We attach proto polygons to the seed GeoDataFrame so later steps can clip territories to proto-regions.
        try:
            proto_centers_xy = getattr(seeds, "attrs", {}).get("proto_centers_xy")
            if proto_centers_xy is not None and len(proto_centers_xy) >= 1:
                clip_for_proto = clip_poly if clip_poly is not None else aoi_poly
                proto_polys = build_proto_polygons(
                    points,
                    proto_centers_xy=proto_centers_xy,
                    clip_poly=clip_for_proto,
                    radius_m=float(max(600.0, getattr(params, "megacog_radius_m", 1200.0))),
                    buffer_m=float(max(150.0, getattr(params, "megacog_radius_m", 1200.0) * 0.15)),
                    logger=logger,
                )
                seeds.attrs["proto_polys"] = proto_polys
                try:
                    if "proto_id" in seeds.columns:
                        logger.info(
                            f"{log_prefix} Proto assignment: seeds={len(seeds)} unique_proto_ids={int(seeds['proto_id'].nunique())}"
                        )
                except Exception:
                    pass
        except Exception:
            logger.warning("Proto polygon construction failed; continuing without proto clipping.", exc_info=True)
        return seeds

    def _make_demand_based_seeds(points: gpd.GeoDataFrame, mode: ModeSettings, clip_poly=None) -> gpd.GeoDataFrame:
        """Demand-based MegaCOG seeds (one polygon per MegaCOG).

        This implements the logic requested:
          1) Daily demand points are the basis.
          2) Build *daily* COGs using a hard capacity cap (<= cog_capacity points per COG)
             and a hard spatial constraint (points must be within cog_radius_km of the COG seed).
          3) Build MegaCOGs for the timeframe by covering daily COG centers with a mega radius
             (no transitive chaining / no DBSCAN percolation).
          4) One polygon per MegaCOG (proto polygons are built later from these MegaCOG centers).

        Notes:
          - This function derives K from the data (K == number of MegaCOGs).
          - Speed/step/stem/overhead are NOT used here (only later for metrics).
        """
        if points is None or points.empty:
            # fall back to a single territory centered on the AOI
            center = aoi_poly.representative_point()
            seeds = gpd.GeoDataFrame({"seed_id": ["T1"], "proto_id": [0]}, geometry=[center], crs="EPSG:4326")
            seeds.attrs = {
                "proto_centers_xy": np.array([[0.0, 0.0]]),
                "proto_polys": gpd.GeoDataFrame({"proto_id": [0]}, geometry=[aoi_poly], crs="EPSG:4326"),
            }
            return seeds

        # Inputs (km)
        cog_radius_km = float(getattr(mode, "cog_radius_km", None) or 6.0)
        megacog_radius_km = float(getattr(mode, "megacog_radius_km", None) or 1.2)

        # Capacity metric controls whether we cap by stops or by pieces.
        metric = _effective_metric(points, getattr(mode, "capacity_metric", "stops"), context="demand_based_seeds")
        cog_capacity = float(getattr(mode, "cog_capacity", None) or 80.0)
        cog_capacity = max(1.0, float(cog_capacity))

        cog_radius_m = max(50.0, cog_radius_km * 1000.0)
        megacog_radius_m = max(50.0, megacog_radius_km * 1000.0)

        # Project demand points to meters for clustering.
        # IMPORTANT: keep demand weights (stops/pieces). Prior builds dropped these
        # columns, which caused K to collapse to the *row count* instead of true demand.
        keep_cols = ["fecha_key", "geometry"]
        if "stops" in points.columns:
            keep_cols.append("stops")
        if "pieces" in points.columns:
            keep_cols.append("pieces")
        pts_m = points[keep_cols].copy()
        if "fecha_key" not in pts_m.columns:
            pts_m["fecha_key"] = "all"
        pts_m = pts_m.to_crs(epsg=3857).reset_index(drop=True)
        pts_m["x"] = pts_m.geometry.x.astype(float)
        pts_m["y"] = pts_m.geometry.y.astype(float)

        from sklearn.neighbors import BallTree
        from pyproj import Transformer

        rng = np.random.default_rng(42)

        # ------------------------------------------------------------------
        # 1) Daily COGs (capacity + radius)
        # ------------------------------------------------------------------

        # We treat capacity as a **route-day demand cap** (e.g., 80 deliveries/day),
        # so we use the point weight (stops) instead of the count of aggregated rows.
        # Each demand-unit is assigned exactly once (no double counting). If a single
        # location has demand > cap, its demand is split across multiple COGs at the
        # same coordinate (partial assignment via remaining-weight).

        # ------------------------------------------------------------------
        # 1) Daily COGs (capacity + radius)  [WEIGHTED]
        # ------------------------------------------------------------------
        daily_centers = []   # list[np.ndarray(2,)] in EPSG:3857
        daily_demand  = []   # list[float] total demand assigned to that daily COG (<= cap)
        daily_daykey  = []   # list[str]

        n_days = 0
        total_demand = 0.0

        rng = np.random.default_rng(42)

        def _select_with_capacity(order_idx, dists, w_rem, cap):
            """Select indices in the given distance-sorted order until cap is reached.

            Returns (sel_idx, sel_w) where sel_w are the demand-units consumed from each index.
            Updates w_rem in-place (subtracts consumed demand).
            """
            sel_idx = []
            sel_w = []
            cap_left = float(cap)
            for idx in order_idx:
                if cap_left <= 1e-9:
                    break
                ww = float(w_rem[idx])
                if ww <= 1e-9:
                    continue
                take = ww if ww <= cap_left else cap_left
                if take <= 1e-9:
                    continue
                sel_idx.append(int(idx))
                sel_w.append(float(take))
                w_rem[idx] = ww - take
                cap_left -= take
            return sel_idx, sel_w

        for day_key, grp in pts_m.groupby("fecha_key", sort=False):
            n_days += 1
            X = grp[["x", "y"]].to_numpy(dtype=float, copy=False)            # demand weight per aggregated point. Use chosen capacity metric (stops or pieces).
            if metric == "pieces" and "pieces" in grp.columns:
                w0 = pd.to_numeric(grp["pieces"], errors="coerce").fillna(0.0).astype(float).to_numpy(copy=False)
            elif "stops" in grp.columns:
                w0 = pd.to_numeric(grp["stops"], errors="coerce").fillna(0.0).astype(float).to_numpy(copy=False)
            else:
                w0 = np.ones(len(grp), dtype=float)

            w0 = np.clip(w0, 0.0, None)
            day_total = float(w0.sum())
            total_demand += day_total

            n = int(X.shape[0])
            if n == 0 or day_total <= 1e-9:
                continue

            # If the whole day fits in one route cap, keep a single COG.
            if day_total <= float(cog_capacity) + 1e-9:
                try:
                    c = np.average(X, axis=0, weights=w0)
                except Exception:
                    c = np.nanmean(X, axis=0)
                daily_centers.append(c)
                daily_demand.append(day_total)
                daily_daykey.append(str(day_key))
                continue

            # Greedy covering: pick a seed, take nearest neighbors within radius until demand-cap is reached.
            tree = BallTree(X, leaf_size=40, metric="euclidean")
            w_rem = w0.copy()

            while True:
                rem = np.where(w_rem > 1e-9)[0]
                if rem.size == 0:
                    break

                # Choose a seed with a simple density+weight heuristic (cheap):
                # score ~ remaining_weight * (neighbor_count_in_radius + 1)
                if rem.size > 256:
                    sample = rng.choice(rem, size=256, replace=False)
                else:
                    sample = rem
                try:
                    counts = tree.query_radius(X[sample], r=cog_radius_m, count_only=True).astype(float)
                    scores = (counts + 1.0) * np.clip(w_rem[sample], 0.0, None)
                    seed_local = int(sample[int(np.argmax(scores))])
                except Exception:
                    # fallback: max remaining weight
                    seed_local = int(rem[int(np.argmax(w_rem[rem]))])

                # Candidate neighbors within radius (use only those with remaining demand)
                neigh_idx, neigh_dist = tree.query_radius(
                    X[seed_local : seed_local + 1], r=cog_radius_m, return_distance=True
                )
                neigh_idx = neigh_idx[0]
                neigh_dist = neigh_dist[0]

                # filter to remaining-demand
                mask = w_rem[neigh_idx] > 1e-9
                cand = neigh_idx[mask]
                cand_dist = neigh_dist[mask]

                if cand.size == 0:
                    cand = np.array([seed_local], dtype=int)
                    cand_dist = np.array([0.0], dtype=float)

                order = cand[np.argsort(cand_dist)]

                # First selection around the seed
                # (we will undo and reselect once around the weighted centroid)
                w_before = w_rem.copy()
                sel_idx, sel_w = _select_with_capacity(order, cand_dist, w_rem, cog_capacity)
                if len(sel_idx) == 0:
                    # should not happen, but keep progress
                    w_rem[seed_local] = 0.0
                    continue

                # Weighted centroid
                try:
                    c = np.average(X[sel_idx], axis=0, weights=sel_w)
                except Exception:
                    c = np.nanmean(X[sel_idx], axis=0)

                # Undo and reselect around centroid (one refinement step)
                w_rem = w_before
                neigh2_idx, neigh2_dist = tree.query_radius(c.reshape(1, 2), r=cog_radius_m, return_distance=True)
                neigh2_idx = neigh2_idx[0]
                neigh2_dist = neigh2_dist[0]
                mask2 = w_rem[neigh2_idx] > 1e-9
                cand2 = neigh2_idx[mask2]
                dist2 = neigh2_dist[mask2]
                if cand2.size == 0:
                    cand2 = np.array([seed_local], dtype=int)
                    dist2 = np.array([0.0], dtype=float)
                order2 = cand2[np.argsort(dist2)]
                sel_idx2, sel_w2 = _select_with_capacity(order2, dist2, w_rem, cog_capacity)

                if len(sel_idx2) == 0:
                    # safety fallback
                    sel_idx2 = [seed_local]
                    sel_w2 = [min(float(w_rem[seed_local]), float(cog_capacity))]
                    w_rem[seed_local] = max(0.0, float(w_rem[seed_local]) - float(sel_w2[0]))

                try:
                    c = np.average(X[sel_idx2], axis=0, weights=sel_w2)
                except Exception:
                    c = np.nanmean(X[sel_idx2], axis=0)

                demand_assigned = float(sum(sel_w2))
                daily_centers.append(c)
                daily_demand.append(demand_assigned)
                daily_daykey.append(str(day_key))

        if not daily_centers:
            center = aoi_poly.representative_point()
            seeds = gpd.GeoDataFrame({"seed_id": ["T1"], "proto_id": [0]}, geometry=[center], crs="EPSG:4326")
            seeds.attrs = {"proto_centers_xy": np.array([[0.0, 0.0]])}
            return seeds

        cogs_xy = np.vstack(daily_centers).astype(float)
        cogs_w = np.asarray(daily_demand, dtype=float)

        # K sanity: estimate expected territories from avg daily demand and cap
        avg_demand_day = float(total_demand) / float(max(n_days, 1))
        est_k = float(avg_demand_day) / float(cog_capacity)
        avg_daily_cogs = float(len(cogs_xy)) / float(max(n_days, 1))

        try:
            logger.info(
                f"Demand sanity: days={n_days} total_demand={total_demand:,.1f} avg_demand/day={avg_demand_day:,.1f} "
                f"cap={cog_capacity} estK≈{est_k:,.1f} daily_cogs_total={len(cogs_xy):,} avg_daily_cogs={avg_daily_cogs:,.1f} "
                f"(cog_radius_km={cog_radius_km:g})"
            )
        except Exception:
            pass

        # Debug layer: daily COG centers (cap to keep map usable)
        debug_cogs_gdf = None
        try:
            from pyproj import Transformer
            tfm_c = Transformer.from_crs(3857, 4326, always_xy=True)
            lons_c, lats_c = tfm_c.transform(cogs_xy[:, 0].tolist(), cogs_xy[:, 1].tolist())
            debug_cogs_gdf = gpd.GeoDataFrame(
                {"day": daily_daykey, "demand": cogs_w.tolist()},
                geometry=[Point(lon, lat) for lon, lat in zip(lons_c, lats_c)],
                crs="EPSG:4326",
            )
            max_debug = int(getattr(settings, 'map_max_cog_points', 50000) or 50000)
            if len(debug_cogs_gdf) > max_debug:
                debug_cogs_gdf = debug_cogs_gdf.sample(n=max_debug, random_state=42)
                logger.info(f"Demand-based: debug COG layer capped to {max_debug:,} points for map rendering.")
        except Exception:
            debug_cogs_gdf = None

        # ------------------------------------------------------------------
        # 2) MegaCOGs (cover daily COGs by radius; avoids DBSCAN chaining)
        # ------------------------------------------------------------------
        tree_cog = BallTree(cogs_xy, leaf_size=40, metric="euclidean")
        unassigned_cog = np.ones(len(cogs_xy), dtype=bool)
        mega_centers_xy = []

        while unassigned_cog.any():
            rem = np.where(unassigned_cog)[0]
            if len(rem) > 512:
                sample = rng.choice(rem, size=512, replace=False)
            else:
                sample = rem
            try:
                counts = tree_cog.query_radius(cogs_xy[sample], r=megacog_radius_m, count_only=True)
                seed_idx = int(sample[int(np.argmax(counts))])
            except Exception:
                seed_idx = int(rem[0])

            members = tree_cog.query_radius(cogs_xy[seed_idx : seed_idx + 1], r=megacog_radius_m, return_distance=False)[0]
            members = members[unassigned_cog[members]]
            if members.size == 0:
                members = np.array([seed_idx], dtype=int)

            # weighted center (weights = points-per-COG)
            w = cogs_w[members]
            try:
                c = np.average(cogs_xy[members], axis=0, weights=w)
            except Exception:
                c = np.nanmean(cogs_xy[members], axis=0)

            # one refinement expansion
            members2 = tree_cog.query_radius(c.reshape(1, 2), r=megacog_radius_m, return_distance=False)[0]
            members2 = members2[unassigned_cog[members2]]
            if members2.size > members.size:
                members = members2
                w = cogs_w[members]
                try:
                    c = np.average(cogs_xy[members], axis=0, weights=w)
                except Exception:
                    c = np.nanmean(cogs_xy[members], axis=0)

            mega_centers_xy.append(c)
            unassigned_cog[members] = False

        mega_centers_xy = np.vstack(mega_centers_xy).astype(float)
        K = int(mega_centers_xy.shape[0])

        try:
            logger.info(
                f"Demand-based: MegaCOGs built: K={K} (megacog_radius_km={megacog_radius_km:g})"
            )
        except Exception:
            pass

        # K sanity check: compare derived K to a rough capacity-based expectation.
        # This is intentionally a WARN (not an error) to flag likely configuration/data issues
        # such as using point-count instead of demand weights.
        try:
            min_ok = max(3, int(math.ceil(float(est_k) * 0.35))) if float(est_k) > 0 else 3
            if K < min_ok and float(est_k) >= 5.0:
                logger.warning(
                    f"Demand-based WARNING: derived K={K} looks low vs capacity expectation ~{est_k:.1f} (min_ok~{min_ok}). "
                    f"Check that capacity uses demand weights (stops) and that cog/mega radii are reasonable."
                )
        except Exception:
            pass

        # Build GeoDataFrame seeds in EPSG:4326
        tfm = Transformer.from_crs(3857, 4326, always_xy=True)
        lons, lats = tfm.transform(mega_centers_xy[:, 0].tolist(), mega_centers_xy[:, 1].tolist())
        seeds = gpd.GeoDataFrame(
            {
                "seed_id": [f"T{i+1}" for i in range(K)],
                "proto_id": list(range(K)),
            },
            geometry=[Point(lon, lat) for lon, lat in zip(lons, lats)],
            crs="EPSG:4326",
        )

        # Attach proto centers (meters) so the wrapper can build proto polygons from points + MegaCOGs
        seeds.attrs = {
            "proto_centers_xy": mega_centers_xy,
            "demand_params": {
                "cog_radius_km": cog_radius_km,
                "cog_capacity": cog_capacity,
                "megacog_radius_km": megacog_radius_km,
            },
        }
        return seeds


    def _make_polys(seeds: gpd.GeoDataFrame, clip_poly=None) -> gpd.GeoDataFrame:
        if seeds is None or seeds.empty:
            return gpd.GeoDataFrame({"seed_id": [], "geometry": []}, crs="EPSG:4326")
        clip = clip_poly if clip_poly is not None else aoi_poly
        try:
            # Polygon creation is geometry-only: use edge length (meters) as the cost.
            # Speed, stem, step and time budgets are computed later as metrics only.
            vor_weight = "length"
            proto_polys = getattr(seeds, "attrs", {}).get("proto_polys")
            if proto_polys is not None and ("proto_id" in seeds.columns) and (not proto_polys.empty):
                parts = []
                for pid, geom in zip(proto_polys["proto_id"].tolist(), proto_polys.geometry.tolist()):
                    seeds_pid = seeds[seeds["proto_id"] == pid].copy()
                    if seeds_pid.empty:
                        continue
                    p = network_voronoi_polygons(
                        G,
                        seeds_pid,
                        geom,
                        weight=vor_weight,
                        grid_resolution_m=float(settings.grid_resolution_m),
                        method=str(getattr(settings, "territory_boundary_method", "grid")),
                        alpha_radius_m=float(getattr(settings, "alpha_shape_radius_m", 600.0)),
                        logger=logger,
                    )
                    p["proto_id"] = int(pid)
                    parts.append(p)
                # Any seeds that are missing/invalid proto_id fall back to the global clip.
                seeds_rest = seeds[~seeds["proto_id"].isin(proto_polys["proto_id"])].copy()
                if not seeds_rest.empty:
                    p = network_voronoi_polygons(
                        G,
                        seeds_rest,
                        clip,
                        weight=vor_weight,
                        grid_resolution_m=float(settings.grid_resolution_m),
                        method=str(getattr(settings, "territory_boundary_method", "grid")),
                        alpha_radius_m=float(getattr(settings, "alpha_shape_radius_m", 600.0)),
                        logger=logger,
                    )
                    p["proto_id"] = -1
                    parts.append(p)
                poly = pd.concat(parts, ignore_index=True) if parts else network_voronoi_polygons(
                    G,
                    seeds,
                    clip,
                    weight=vor_weight,
                    grid_resolution_m=float(settings.grid_resolution_m),
                    method=str(getattr(settings, "territory_boundary_method", "grid")),
                    alpha_radius_m=float(getattr(settings, "alpha_shape_radius_m", 600.0)),
                    logger=logger,
                )
            else:
                poly = network_voronoi_polygons(
                    G,
                    seeds,
                    clip,
                    weight=vor_weight,
                    grid_resolution_m=float(settings.grid_resolution_m),
                    method=str(getattr(settings, "territory_boundary_method", "grid")),
                    alpha_radius_m=float(getattr(settings, "alpha_shape_radius_m", 600.0)),
                    logger=logger,
                )
        except Exception as e:
            logger.warn(f"Network Voronoi failed; falling back to planar. Reason: {e}")
            poly = planar_voronoi_polygons(seeds, clip)
        return add_colors(poly)

    def _heat_from(points: gpd.GeoDataFrame, mode: ModeSettings, max_points: int = 5000) -> List[List[float]]:
        if points is None or points.empty:
            return []
        metric = _effective_metric(points, mode.capacity_metric or "stops", "heat")
        sub = points
        if len(sub) > max_points:
            sub = sub.sample(n=max_points, random_state=42)
        if metric == "pieces" and "pieces" in sub.columns:
            w = sub["pieces"].astype(float).clip(lower=1.0).values
        else:
            w = np.ones(len(sub), dtype=float)
        out = []
        for p, ww in zip(sub.geometry, w):
            out.append([float(p.y), float(p.x), float(ww)])
        return out

    def _cluster_from(points: gpd.GeoDataFrame, mode: ModeSettings, max_points: int = 20000) -> List[List[float]]:
        """Return sampled point list for marker clustering: [[lat, lon, weight], ...]."""
        if points is None or points.empty:
            return []
        metric = _effective_metric(points, mode.capacity_metric or "stops", "cluster")
        sub = points
        if max_points > 0 and len(sub) > max_points:
            sub = sub.sample(n=max_points, random_state=42)
        if metric == "pieces" and "pieces" in sub.columns:
            w = sub["pieces"].astype(float).clip(lower=1.0).values
        else:
            w = np.ones(len(sub), dtype=float)
        out = []
        for p, ww in zip(sub.geometry, w):
            out.append([float(p.y), float(p.x), float(ww)])
        return out

    # ---------- Minihubs ----------
    user_minihubs = getattr(settings, "user_minihubs", []) or []
    extra_hubs = getattr(settings, "additional_hubs", []) or []
    reshape_with_minihubs = bool(getattr(settings, "reshape_polygons_with_user_minihubs", False) and len(user_minihubs) > 0)

    # Precompute hub catchments if planner-mode reshape is on
    hub_polys = None
    if reshape_with_minihubs:
        hub_seed_rows = [{"seed_id":"MAIN", "hub_id":"MAIN", "geometry": Point(float(settings.main_hub_lon), float(settings.main_hub_lat))}]
        for i, (lat, lon, cap) in enumerate(user_minihubs):
            hub_seed_rows.append({"seed_id": f"U{i+1}", "hub_id": f"U{i+1}", "geometry": Point(float(lon), float(lat))})
        hub_seeds = gpd.GeoDataFrame(hub_seed_rows, crs="EPSG:4326")
        try:
            vor_weight = "travel_time_bias" if bool(getattr(settings, "use_boundary_bias", False)) else "travel_time"
            hub_polys = network_voronoi_polygons(
                G,
                hub_seeds,
                aoi_poly,
                weight=vor_weight,
                grid_resolution_m=float(settings.grid_resolution_m),
                method=str(getattr(settings, "territory_boundary_method", "grid")),
                alpha_radius_m=float(getattr(settings, "alpha_shape_radius_m", 600.0)),
                logger=logger,
            )
        except Exception:
            hub_polys = planar_voronoi_polygons(hub_seeds, aoi_poly)
        # attach hub_id based on seed_id
        hub_polys["hub_id"] = hub_polys["seed_id"].map({r["seed_id"]: r["hub_id"] for r in hub_seed_rows})

    def _split_k_by_hub(points_ag: gpd.GeoDataFrame, hub_polys: gpd.GeoDataFrame, k_total: int, mode: ModeSettings) -> Dict[str, int]:
        if k_total <= 1 or hub_polys is None or hub_polys.empty:
            return {str(hub_polys.iloc[0]["hub_id"]): int(k_total)} if hub_polys is not None and not hub_polys.empty else {}
        metric = _effective_metric(points_ag, mode.capacity_metric or "stops", "split_k_by_hub")
        if points_ag is None or points_ag.empty:
            areas = hub_polys.to_crs(3857).area.values
            shares = areas / max(areas.sum(), 1e-9)
        else:
            join = gpd.sjoin(points_ag, hub_polys[["hub_id","geometry"]], how="left", predicate="within")
            if metric == "pieces" and "pieces" in join.columns:
                join["_d"] = join["pieces"].astype(float)
            else:
                join["_d"] = 1.0
            sums = join.groupby("hub_id")["_d"].sum()
            shares = np.array([float(sums.get(h, 0.0)) for h in hub_polys["hub_id"].tolist()])
            shares = shares / max(shares.sum(), 1e-9)

        ks = np.maximum(1, np.round(shares * k_total).astype(int))
        diff = int(k_total - ks.sum())
        order = np.argsort(-shares)
        i = 0
        while diff != 0 and i < len(order) * 5:
            j = order[i % len(order)]
            if diff > 0:
                ks[j] += 1
                diff -= 1
            else:
                if ks[j] > 1:
                    ks[j] -= 1
                    diff += 1
            i += 1
        return {str(hub_polys.iloc[i]["hub_id"]): int(ks[i]) for i in range(len(hub_polys))}

    def _territories_within_hubs(points_ag: gpd.GeoDataFrame, k_total: int, mode: ModeSettings) -> gpd.GeoDataFrame:
        if hub_polys is None or hub_polys.empty:
            seeds = _make_seeds(points_ag, k_total, mode, clip_poly=aoi_poly)
            return _make_polys(seeds, clip_poly=aoi_poly)
        ks = _split_k_by_hub(points_ag, hub_polys, k_total, mode)
        out_parts = []
        for hub_id, kh in ks.items():
            clip = hub_polys.loc[hub_polys["hub_id"] == hub_id].geometry.iloc[0]
            pts_clip = points_ag
            if pts_clip is not None and not pts_clip.empty:
                pts_clip = pts_clip[pts_clip.geometry.within(clip)]
            seeds = _make_seeds(pts_clip, kh, mode, clip_poly=clip)
            polys = _make_polys(seeds, clip_poly=clip)
            polys["hub_id"] = hub_id
            out_parts.append(polys)
        if not out_parts:
            return gpd.GeoDataFrame({"seed_id": [], "geometry": []}, crs="EPSG:4326")
        merged = pd.concat(out_parts, ignore_index=True)
        return add_colors(merged)

    def _suggest_minihubs(points_ag: gpd.GeoDataFrame, mode: ModeSettings, k_suggest: int) -> List[Tuple[float, float, float]]:
        """Return list of (lat, lon, capacity_est_avg_per_day)."""
        if k_suggest <= 0 or points_ag is None or points_ag.empty:
            return []
        try:
            pts_m = points_ag.to_crs(3857)
            X = np.vstack([pts_m.geometry.x.values, pts_m.geometry.y.values]).T
            if mode.capacity_metric == "pieces" and "pieces" in points_ag.columns:
                w = points_ag["pieces"].astype(float).clip(lower=1.0).values
                demand_series = points_ag["pieces"].astype(float)
            else:
                w = np.ones(len(points_ag), dtype=float)
                demand_series = pd.Series(1.0, index=points_ag.index)

            km = KMeans(n_clusters=min(k_suggest, len(points_ag)), random_state=0, n_init=10)
            km.fit(X, sample_weight=w)
            centers = km.cluster_centers_
            centers_gdf = gpd.GeoDataFrame(geometry=gpd.points_from_xy(centers[:,0], centers[:,1]), crs="EPSG:3857").to_crs(4326)
            centers_latlon = [(float(p.y), float(p.x)) for p in centers_gdf.geometry]

            # snap to nearest road node
            snapped = []
            for lat, lon in centers_latlon:
                try:
                    n = int(ox.distance.nearest_nodes(G, X=[lon], Y=[lat])[0])
                    lon2 = float(G.nodes[n].get('x', lon))
                    lat2 = float(G.nodes[n].get('y', lat))
                    snapped.append((lat2, lon2))
                except Exception:
                    snapped.append((lat, lon))

            # estimate avg daily demand using hub catchments (main + suggested)
            hub_seed_rows = [{"seed_id":"MAIN", "geometry": Point(float(settings.main_hub_lon), float(settings.main_hub_lat))}]
            for i,(lat,lon) in enumerate(snapped):
                hub_seed_rows.append({"seed_id": f"SUG{i+1}", "geometry": Point(float(lon), float(lat))})
            hub_seeds = gpd.GeoDataFrame(hub_seed_rows, crs="EPSG:4326")
            try:
                vor_weight = "length"
                hp = network_voronoi_polygons(
                    G,
                    hub_seeds,
                    aoi_poly,
                    weight=vor_weight,
                    grid_resolution_m=float(settings.grid_resolution_m),
                    method=str(getattr(settings, "territory_boundary_method", "grid")),
                    alpha_radius_m=float(getattr(settings, "alpha_shape_radius_m", 600.0)),
                    logger=logger,
                )
            except Exception:
                hp = planar_voronoi_polygons(hub_seeds, aoi_poly)

            join = gpd.sjoin(points_ag.assign(_d=demand_series.values), hp[["seed_id","geometry"]], how="left", predicate="within")
            days = points_ag["fecha_key"].nunique() if "fecha_key" in points_ag.columns else 1
            caps = (join.groupby("seed_id")["_d"].sum() / max(days, 1)).to_dict()

            out = []
            for i, (lat, lon) in enumerate(snapped):
                cap = float(caps.get(f"SUG{i+1}", 0.0))
                out.append((float(lat), float(lon), cap))
            return out
        except Exception as e:
            logger.warn(f"Failed to compute suggested minihubs: {e}")
            return []

    # ---------- Scoring (avg/day metrics) ----------
    # Precompute hub distance maps for main hub and user-entered minihubs + additional hubs (fixed set)
    fixed_hubs_rows = [{"hub_id": "MAIN", "name":"Main Hub", "kind":"main", "lat": float(settings.main_hub_lat), "lon": float(settings.main_hub_lon), "capacity": 0.0}]
    for i,(lat,lon,cap) in enumerate(user_minihubs):
        fixed_hubs_rows.append({"hub_id": f"U{i+1}", "name": f"User Minihub {i+1}", "kind":"user", "lat": float(lat), "lon": float(lon), "capacity": float(cap)})
    for i,(lat,lon) in enumerate(extra_hubs):
        fixed_hubs_rows.append({"hub_id": f"X{i+1}", "name": f"Extra Hub {i+1}", "kind":"additional", "lat": float(lat), "lon": float(lon), "capacity": 0.0})

    hub_dists: Dict[str, Dict[int, float]] = {}
    hub_len_dists: Dict[str, Dict[int, float]] = {}
    for hr in fixed_hubs_rows:
        try:
            n = int(ox.distance.nearest_nodes(G, X=[hr["lon"]], Y=[hr["lat"]])[0])
            hub_dists[hr["hub_id"]] = nx.single_source_dijkstra_path_length(G, n, weight="travel_time_depart")
            hub_len_dists[hr["hub_id"]] = nx.single_source_dijkstra_path_length(G, n, weight="length")
        except Exception as e:
            logger.warn(f"Hub distance precompute failed for {hr['name']}: {e}")

    hub_id_to_name = {r["hub_id"]: r["name"] for r in fixed_hubs_rows}

    def _choose_k_time_based_network(
        del_pts: gpd.GeoDataFrame,
        pup_pts: gpd.GeoDataFrame,
        mix_pts: gpd.GeoDataFrame,
        service_del_min: float,
        service_pup_min: float,
        log_label: Optional[str] = None,
    ) -> int:
        """Dispatch Time-based Cap (Network aware) K selection.

        UI option:
          - typical route (fast)
          - demand regions (MegaCOGs) (region-aware)
        """
        variant = str(getattr(settings, "time_based_network_variant", "typical") or "typical").lower()
        if variant in ("megacog_regions", "demand_regions", "regions", "region"):
            return _choose_k_time_based_network_regions(
                del_pts, pup_pts, mix_pts,
                service_del_min, service_pup_min,
                log_label=log_label,
            )
        return _choose_k_time_based_network_typical(
            del_pts, pup_pts, mix_pts,
            service_del_min, service_pup_min,
            log_label=log_label,
        )


    def _choose_k_time_based_network_typical(
        del_pts: gpd.GeoDataFrame,
        pup_pts: gpd.GeoDataFrame,
        mix_pts: gpd.GeoDataFrame,
        service_del_min: float,
        service_pup_min: float,
        log_label: Optional[str] = None,
    ) -> int:
        """Estimate K using a simple time budget model that is hub + network aware.

        Fix5: This replaces the old Density/Workload mode.

        Model (per average route):
            total_min = 2 * stem_min + overhead_min + service_min_per_stop * stops + step_min * (stops-1)

        Where:
          - stem_min is estimated from hubs to nearby demand (network travel time)
          - step_min is the median network time between nearby demand points (nearest-neighbor)
          - service_min_per_stop uses Delivery/Pickup service times with the observed mix

        We estimate hub shares from a sampled set of demand points and sum K across hubs.
        User minihubs 'Cap' (if >0) is treated as a **max routes** constraint for that hub.
        """
        if mix_pts is None or mix_pts.empty:
            return 1

        # Daily averages (winsorized) so weekends/vacations/outlier days don't distort K.
        del_daily = _daily_series(del_pts, "stops")
        pup_daily = _daily_series(pup_pts, "stops")
        if len(del_daily) and len(pup_daily):
            all_days = del_daily.index.union(pup_daily.index)
        elif len(del_daily):
            all_days = del_daily.index
        elif len(pup_daily):
            all_days = pup_daily.index
        else:
            all_days = pd.Index(mix_pts["fecha_key"].dropna().unique()) if (mix_pts is not None and (not mix_pts.empty) and "fecha_key" in mix_pts.columns) else pd.Index([])

        del_vals = del_daily.reindex(all_days, fill_value=0).to_numpy(dtype=float) if len(all_days) else del_daily.to_numpy(dtype=float)
        pup_vals = pup_daily.reindex(all_days, fill_value=0).to_numpy(dtype=float) if len(all_days) else pup_daily.to_numpy(dtype=float)
        avg_del, d_lo, d_hi, d_raw_mean, d_raw_med = _winsor_mean(del_vals)
        avg_pup, p_lo, p_hi, p_raw_mean, p_raw_med = _winsor_mean(pup_vals)
        avg_mix = float(avg_del + avg_pup)

        if avg_mix <= 0.0:
            return 1

        # Sample demand points for hub share + travel estimates
        max_sample = int(max(2000, min(20000, getattr(settings, "speed_learning_max_points", 5000) or 5000)))
        try:
            sample = mix_pts.sample(n=min(len(mix_pts), max_sample), random_state=42) if len(mix_pts) > max_sample else mix_pts
        except Exception:
            sample = mix_pts.head(min(len(mix_pts), max_sample))

        # Nearest network nodes for sample
        try:
            nodes = ox.distance.nearest_nodes(G, X=sample.geometry.x.values, Y=sample.geometry.y.values)
            nodes = np.asarray(nodes, dtype=int)
        except Exception as e:
            logger.warn(f"Time-based K: failed to snap demand points to OSM graph; falling back to heuristic. Reason: {e}")
            return int(max(1, min(400, math.ceil(avg_mix / 60.0))))

        # Build hub list (main + user + additional) with route caps
        hubs = []
        for hr in fixed_hubs_rows:
            cap_routes = None
            if str(hr.get("kind")) == "user":
                try:
                    cap_v = float(hr.get("capacity", 0.0) or 0.0)
                except Exception:
                    cap_v = 0.0
                if cap_v > 0:
                    cap_routes = int(max(0, round(cap_v)))
            hubs.append({"hub_id": str(hr["hub_id"]), "name": str(hr["name"]), "cap_routes": cap_routes})

        # Only hubs with precomputed dist maps can be used
        hubs = [h for h in hubs if h["hub_id"] in hub_dists]
        if not hubs:
            return int(max(1, min(400, math.ceil(avg_mix / 60.0))))

        # For each point, find closest hub by travel_time_depart (seconds)
        hub_ids = [h["hub_id"] for h in hubs]
        dist_maps = [hub_dists[h] for h in hub_ids]
        # matrix-free argmin
        assigned = []
        for n in nodes:
            best_h = 0
            best_t = None
            for i, dm in enumerate(dist_maps):
                t = dm.get(int(n), None)
                if t is None:
                    continue
                t = float(t)
                if best_t is None or t < best_t:
                    best_t = t
                    best_h = i
            assigned.append(best_h)
        assigned = np.asarray(assigned, dtype=int)

        total_pts = float(len(nodes))
        counts = {hid: int(np.sum(assigned == i)) for i, hid in enumerate(hub_ids)}
        shares = {hid: (counts.get(hid, 0) / total_pts if total_pts else 0.0) for hid in hub_ids}

        # Median speed for fallback (km/h)
        med_speed_kmh = float(np.median([sm.speed(h) for h in HOURS])) if sm else 20.0

        # Pair-time cache
        pair_cache = {}

        def _pair_time_min(n1: int, n2: int, fallback_m: float) -> float:
            a, b = (int(n1), int(n2))
            if a == b:
                return 0.0
            key = (a, b) if a < b else (b, a)
            if key in pair_cache:
                return pair_cache[key]
            try:
                sec = nx.shortest_path_length(G, a, b, weight="travel_time")
                m = float(sec) / 60.0
            except Exception:
                km = float(fallback_m) / 1000.0
                m = (km / max(med_speed_kmh, 1e-6)) * 60.0
            if m < 0 or m > 120:
                m = 0.0
            pair_cache[key] = m
            return m

        def _stem_quantile(nodes_arr: np.ndarray, dist_map: dict, q: float = 60.0) -> float:
            """Robust one-way stem time (minutes) from hub to demand.

            Fix7: previous builds used the *5 closest* demand nodes, which can
            produce unrealistically small stem times (even ~0m) and inflate
            route capacity. We now use a percentile of the hub→demand travel-time
            distribution to represent a "typical" stem.
            """
            vals = []
            for n in nodes_arr:
                t = dist_map.get(int(n), None)
                if t is None:
                    continue
                t = float(t)
                if not np.isfinite(t):
                    continue
                # ignore exact zeros (can happen if demand node == hub node)
                if t <= 0:
                    continue
                vals.append(t)
            if not vals:
                return 0.0
            arr = np.asarray(vals, dtype=float) / 60.0
            return float(np.percentile(arr, q))
        overhead = float(getattr(settings, "overhead_minutes", 0) or 0)
        budget = max(60.0, float(settings.shift_hours) * 60.0)

        stem_cap_pct = float(getattr(settings, 'stem_cap_pct', 12.5) or 12.5)
        stem_cap_min = max(0.0, budget * (stem_cap_pct / 100.0))



        # Per hub travel estimates
        hub_step = {}
        hub_stem = {}
        for i, hid in enumerate(hub_ids):
            idx = np.where(assigned == i)[0]
            if len(idx) == 0:
                hub_step[hid] = 0.0
                hub_stem[hid] = 0.0
                continue
            h_nodes = nodes[idx]
            hub_stem[hid] = min(_stem_quantile(h_nodes, dist_maps[i], q=60.0), stem_cap_min) if stem_cap_min > 0.0 else _stem_quantile(h_nodes, dist_maps[i], q=60.0)

            # step time: sample up to N points and compute NN network time
            n_step = min(len(idx), 600)
            try:
                sub = sample.iloc[idx]
                if len(sub) > n_step:
                    sub = sub.sample(n=n_step, random_state=42)
                xs, ys = fwd.transform(sub.geometry.x.to_numpy(), sub.geometry.y.to_numpy())
                coords = np.column_stack([xs, ys])
                # Fix7: nearest-neighbor underestimates the true between-stop travel.
                # Use a slightly farther neighbor (3rd) as a more realistic "step" proxy.
                n_neighbors = 5 if len(coords) >= 5 else 2
                nbrs = NearestNeighbors(n_neighbors=n_neighbors, algorithm="ball_tree")
                nbrs.fit(coords)
                dists, nbr_idx = nbrs.kneighbors(coords)
                sub_nodes = nodes[idx][:len(sub)]
                # If sampling changed row order, align nodes by snapping again (safe and still limited)
                try:
                    sub_nodes = ox.distance.nearest_nodes(G, X=sub.geometry.x.values, Y=sub.geometry.y.values)
                    sub_nodes = np.asarray(sub_nodes, dtype=int)
                except Exception:
                    sub_nodes = np.asarray(sub_nodes, dtype=int)
                times = []
                pick_col = 3 if n_neighbors >= 4 else 1
                for ii in range(len(sub_nodes)):
                    jj = int(nbr_idx[ii, pick_col])
                    tmin = _pair_time_min(int(sub_nodes[ii]), int(sub_nodes[jj]), float(dists[ii, pick_col]))
                    if tmin > 0:
                        times.append(float(tmin))
                hub_step[hid] = float(np.median(times)) if times else 0.0
            except Exception:
                hub_step[hid] = 0.0
        # Compute K per hub, then apply user hub caps by overflowing to MAIN.
        k_by_hub = {hid: 0 for hid in hub_ids}
        mix_by_hub = {hid: shares.get(hid, 0.0) * avg_mix for hid in hub_ids}
        del_by_hub = {hid: shares.get(hid, 0.0) * avg_del for hid in hub_ids}
        pup_by_hub = {hid: shares.get(hid, 0.0) * avg_pup for hid in hub_ids}

        def _capacity_stops_per_route(stem_min: float, step_min: float, svc_per_stop: float) -> int:
            denom = max(0.1, svc_per_stop + max(step_min, 0.0))
            stem = max(stem_min, 0.0)
            if stem_cap_min > 0.0:
                stem = min(stem, stem_cap_min)
            num = budget - 2.0 * stem - overhead + max(step_min, 0.0)
            cap = int(math.floor(num / denom)) if num > 0 else 1
            return int(max(1, min(300, cap)))

        # First pass (no caps)
        cap_stops = {}
        for hid in hub_ids:
            total = float(mix_by_hub.get(hid, 0.0))
            if total <= 0:
                cap_stops[hid] = 1
                k_by_hub[hid] = 0
                continue
            svc = (float(del_by_hub.get(hid, 0.0)) * float(service_del_min) + float(pup_by_hub.get(hid, 0.0)) * float(service_pup_min)) / max(total, 1e-9)
            cap_s = _capacity_stops_per_route(hub_stem.get(hid, 0.0), hub_step.get(hid, 0.0), svc)
            cap_stops[hid] = cap_s
            k_by_hub[hid] = int(max(1, math.ceil(total / max(cap_s, 1))))

        # Apply user hub caps: overflow extra stops to MAIN
        main_id = "MAIN" if "MAIN" in hub_ids else hub_ids[0]
        for h in hubs:
            hid = h["hub_id"]
            cap_r = h.get("cap_routes", None)
            if cap_r is None or cap_r <= 0:
                continue
            need = int(k_by_hub.get(hid, 0) or 0)
            if need <= cap_r:
                continue
            # max stops that hub can serve under time constraint
            max_stops = float(cap_r) * float(cap_stops.get(hid, 1))
            overflow = max(0.0, float(mix_by_hub.get(hid, 0.0)) - max_stops)
            if overflow <= 0.0:
                k_by_hub[hid] = cap_r
                continue
            # Keep only what the hub can serve
            scale = max_stops / max(float(mix_by_hub.get(hid, 0.0)), 1e-9)
            mix_by_hub[hid] = max_stops
            del_by_hub[hid] = float(del_by_hub.get(hid, 0.0)) * scale
            pup_by_hub[hid] = float(pup_by_hub.get(hid, 0.0)) * scale
            k_by_hub[hid] = cap_r
            # Overflow to MAIN
            mix_by_hub[main_id] = float(mix_by_hub.get(main_id, 0.0)) + overflow
            # preserve del/pup mix
            del_over = float(avg_del) / max(avg_mix, 1e-9) * overflow
            pup_over = float(avg_pup) / max(avg_mix, 1e-9) * overflow
            del_by_hub[main_id] = float(del_by_hub.get(main_id, 0.0)) + del_over
            pup_by_hub[main_id] = float(pup_by_hub.get(main_id, 0.0)) + pup_over

        # Recompute MAIN K after overflow
        total_main = float(mix_by_hub.get(main_id, 0.0))
        if total_main > 0:
            svc_main = (float(del_by_hub.get(main_id, 0.0)) * float(service_del_min) + float(pup_by_hub.get(main_id, 0.0)) * float(service_pup_min)) / max(total_main, 1e-9)
            cap_main = _capacity_stops_per_route(hub_stem.get(main_id, 0.0), hub_step.get(main_id, 0.0), svc_main)
            cap_stops[main_id] = cap_main
            k_by_hub[main_id] = int(max(1, math.ceil(total_main / max(cap_main, 1))))

        k_total = int(max(1, min(400, sum(int(v) for v in k_by_hub.values() if int(v) > 0))))

        if log_label and (log_label not in k_explain_logged):
            parts = []
            for hid in hub_ids:
                s = float(mix_by_hub.get(hid, 0.0))
                if s <= 0:
                    continue
                parts.append(
                    f"{hid}:{k_by_hub.get(hid,0)} routes (avgStops={s:.1f}/d, stem={hub_stem.get(hid,0.0):.1f}m, step={hub_step.get(hid,0.0):.1f}m)"
                )
            logger.info(
                f"K selection ({log_label}): Time-based Cap (Network aware) -> "
                f"avg_del={avg_del:.1f}/d, avg_pup={avg_pup:.1f}/d, avg_mix={avg_mix:.1f}/d, "
                f"budget={budget:.0f}m, overhead={overhead:.0f}m, svc_del={service_del_min:.1f}m, svc_pup={service_pup_min:.1f}m; "
                f"hubs: " + ", ".join(parts) + f" => K={k_total}."
            )
            k_explain_logged.add(log_label)

        return k_total


    def _choose_k_time_based_network_regions(
        del_pts: gpd.GeoDataFrame,
        pup_pts: gpd.GeoDataFrame,
        mix_pts: gpd.GeoDataFrame,
        service_del_min: float,
        service_pup_min: float,
        log_label: Optional[str] = None,
    ) -> int:
        """Estimate K using **MegaCOG-defined demand regions**.

        Fix11 insight: DBSCAN-based regioning was too sensitive to eps (and with a
        large/complex AOI could collapse to only a couple of regions). That causes
        stem/step to become misleading and can explode K.

        New approach:
          1) Create a *small* set of region seeds using the same MegaCOG builder used
             elsewhere (respects user radii + cog capacity).
          2) Compute region-specific stem as hub→MegaCOG travel time (network), and
             step as a within-region between-stop proxy.
          3) Convert daily demand into a region-specific route count and sum.

        This is still an *estimator* for K (not a hard per-territory 720m cap), but
        it avoids the runaway behavior and keeps the signal aligned with the MegaCOG
        concept you described.
        """
        if mix_pts is None or mix_pts.empty:
            return 1

        # Winsorized daily averages (stops/day)
        del_daily = _daily_series(del_pts, "stops")
        pup_daily = _daily_series(pup_pts, "stops")
        if len(del_daily) and len(pup_daily):
            all_days = del_daily.index.union(pup_daily.index)
        elif len(del_daily):
            all_days = del_daily.index
        elif len(pup_daily):
            all_days = pup_daily.index
        else:
            all_days = pd.Index(mix_pts["fecha_key"].dropna().unique()) if ("fecha_key" in mix_pts.columns) else pd.Index([])

        del_vals = del_daily.reindex(all_days, fill_value=0).to_numpy(dtype=float) if len(all_days) else del_daily.to_numpy(dtype=float)
        pup_vals = pup_daily.reindex(all_days, fill_value=0).to_numpy(dtype=float) if len(all_days) else pup_daily.to_numpy(dtype=float)
        avg_del, _, _, _, _ = _winsor_mean(del_vals)
        avg_pup, _, _, _, _ = _winsor_mean(pup_vals)
        avg_mix = float(avg_del + avg_pup)
        if avg_mix <= 0.0:
            return 1

        # Representative speed (productive hours)
        med_speed_kmh = float(np.median([sm.speed(h) for h in HOURS])) if sm else 20.0
        use_km = bool(getattr(settings, "radii_in_km", False))

        # Choose a coarse number of "regions" based on daily demand. This is NOT K.
        # (K will be computed by summing per-region route counts.)
        k_regions = int(max(4, min(60, round(avg_mix / 250.0))))
        if len(mix_pts) < 1500:
            k_regions = int(max(2, min(k_regions, max(2, len(mix_pts) // 250))))
        if k_regions < 2:
            return _choose_k_time_based_network_typical(
                del_pts, pup_pts, mix_pts, service_del_min, service_pup_min, log_label=log_label
            )

        # Build region seeds using MegaCOG logic (stable, demand-driven)
        try:
            params = MegaCOGParams(
                k_target=k_regions,
                capacity_value=float(settings.mode_mixed.cog_capacity or 60.0),
                radius_min=float(settings.mode_mixed.cog_radius_min or 0.0),
                megacog_radius_min=float(settings.mode_mixed.megacog_radius_min or 0.0),
                radius_km=float(getattr(settings.mode_mixed, "cog_radius_km", 0.0) or 0.0) if use_km else 0.0,
                megacog_radius_km=float(getattr(settings.mode_mixed, "megacog_radius_km", 0.0) or 0.0) if use_km else 0.0,
                metric="stops",
                med_speed_kmh=med_speed_kmh,
                total_point_cap=100_000,
            )
            region_seeds = build_megacog_seeds(mix_pts, params)
        except Exception as e:
            logger.warn(f"Time-based K (regions): MegaCOG region seeding failed; falling back to typical. Reason: {e}")
            return _choose_k_time_based_network_typical(
                del_pts, pup_pts, mix_pts, service_del_min, service_pup_min, log_label=log_label
            )

        if region_seeds is None or len(region_seeds) < 2:
            return _choose_k_time_based_network_typical(
                del_pts, pup_pts, mix_pts, service_del_min, service_pup_min, log_label=log_label
            )

        # Project seed centers to meters and prep nearest-center assigner
        sx, sy = fwd.transform(region_seeds.geometry.x.to_numpy(), region_seeds.geometry.y.to_numpy())
        centers_m = np.column_stack([sx, sy])
        nn_cent = NearestNeighbors(n_neighbors=1, algorithm="ball_tree").fit(centers_m)

        # Precompute a "share" vector for a point set by nearest region seed
        def _share_by_region(pts: Optional[gpd.GeoDataFrame], max_n: int = 20000) -> np.ndarray:
            if pts is None or pts.empty:
                return np.zeros(len(region_seeds), dtype=float)
            try:
                sp = pts.sample(n=min(len(pts), max_n), random_state=42) if len(pts) > max_n else pts
            except Exception:
                sp = pts.head(min(len(pts), max_n))
            x2, y2 = fwd.transform(sp.geometry.x.to_numpy(), sp.geometry.y.to_numpy())
            c2 = np.column_stack([x2, y2])
            _, idx = nn_cent.kneighbors(c2)
            idx = idx.reshape(-1)
            counts = np.bincount(idx, minlength=len(region_seeds)).astype(float)
            if counts.sum() <= 0:
                return np.zeros(len(region_seeds), dtype=float)
            return counts / counts.sum()

        share_mix = _share_by_region(mix_pts, max_n=25000)
        share_del = _share_by_region(del_pts, max_n=25000)
        share_pup = _share_by_region(pup_pts, max_n=25000)
        if float(share_del.sum()) <= 0 and avg_del > 0:
            share_del = share_mix.copy()
        if float(share_pup.sum()) <= 0 and avg_pup > 0:
            share_pup = share_mix.copy()

        # Build hub list (main + user + additional) with route caps
        hubs = []
        for hr in fixed_hubs_rows:
            cap_routes = None
            if str(hr.get("kind")) == "user":
                try:
                    cap_v = float(hr.get("capacity", 0.0) or 0.0)
                except Exception:
                    cap_v = 0.0
                if cap_v > 0:
                    cap_routes = int(max(0, round(cap_v)))
            hubs.append({"hub_id": str(hr["hub_id"]), "name": str(hr["name"]), "cap_routes": cap_routes})
        hubs = [h for h in hubs if h["hub_id"] in hub_dists]
        if not hubs:
            return _choose_k_time_based_network_typical(
                del_pts, pup_pts, mix_pts, service_del_min, service_pup_min, log_label=log_label
            )
        main_id = "MAIN" if "MAIN" in hub_dists else hubs[0]["hub_id"]

        overhead = float(getattr(settings, "overhead_minutes", 0) or 0)
        budget = max(60.0, float(settings.shift_hours) * 60.0)

        stem_cap_pct = float(getattr(settings, 'stem_cap_pct', 12.5) or 12.5)
        stem_cap_min = max(0.0, budget * (stem_cap_pct / 100.0))

        pair_cache: Dict[Tuple[int, int], float] = {}

        def _pair_time_min(a: int, b: int, fallback_m: float) -> float:
            if a == b:
                return 0.0
            key = (a, b) if a < b else (b, a)
            if key in pair_cache:
                return pair_cache[key]
            try:
                sec = nx.shortest_path_length(G, a, b, weight="travel_time")
                m = float(sec) / 60.0
            except Exception:
                km = float(fallback_m) / 1000.0
                m = (km / max(med_speed_kmh, 1e-6)) * 60.0
            if m < 0 or m > 180:
                m = 0.0
            pair_cache[key] = m
            return m

        def _capacity_stops_per_route(stem_min: float, step_min: float, svc_per_stop: float) -> int:
            denom = max(0.1, svc_per_stop + max(step_min, 0.0))
            stem = max(stem_min, 0.0)
            if stem_cap_min > 0.0:
                stem = min(stem, stem_cap_min)
            num = budget - 2.0 * stem - overhead + max(step_min, 0.0)
            cap = int(math.floor(num / denom)) if num > 0 else 1
            return int(max(1, min(300, cap)))

        # Pre-sample mix for step estimation and for region membership
        max_sample_mix = int(max(5000, min(30000, getattr(settings, "speed_learning_max_points", 12000) or 12000)))
        try:
            mix_sample = mix_pts.sample(n=min(len(mix_pts), max_sample_mix), random_state=42) if len(mix_pts) > max_sample_mix else mix_pts
        except Exception:
            mix_sample = mix_pts.head(min(len(mix_pts), max_sample_mix))
        mx, my = fwd.transform(mix_sample.geometry.x.to_numpy(), mix_sample.geometry.y.to_numpy())
        mcoords = np.column_stack([mx, my])
        _, m_idx = nn_cent.kneighbors(mcoords)
        m_idx = m_idx.reshape(-1)

        # Compute per-region stem/step/service and convert to per-region k
        regions: List[dict] = []
        for i in range(len(region_seeds)):
            avg_del_r = float(avg_del) * float(share_del[i])
            avg_pup_r = float(avg_pup) * float(share_pup[i])
            avg_mix_r = avg_del_r + avg_pup_r
            if avg_mix_r <= 0:
                continue

            # Stem: hub -> region MegaCOG (one-way)
            try:
                seed_node = int(ox.distance.nearest_nodes(G, X=[float(region_seeds.geometry.iloc[i].x)], Y=[float(region_seeds.geometry.iloc[i].y)])[0])
            except Exception:
                seed_node = None

            best_h = main_id
            best_stem = 0.0
            if seed_node is not None:
                best_stem = None
                for h in hubs:
                    hid = h["hub_id"]
                    sec = hub_dists.get(hid, {}).get(int(seed_node), None)
                    if sec is None or not np.isfinite(sec):
                        continue
                    m = float(sec) / 60.0
                    if best_stem is None or m < best_stem:
                        best_stem = m
                        best_h = hid
                if best_stem is None:
                    best_stem = 0.0
                if stem_cap_min > 0.0:
                    best_stem = min(float(best_stem), float(stem_cap_min))

            # Step: within-region between-stop proxy
            step_min = 0.0
            try:
                ridx = np.where(m_idx == i)[0]
                if len(ridx) >= 30:
                    if len(ridx) > 600:
                        ridx = np.random.RandomState(42).choice(ridx, size=600, replace=False)
                    sub_pts = mix_sample.iloc[ridx]
                    xs3, ys3 = fwd.transform(sub_pts.geometry.x.to_numpy(), sub_pts.geometry.y.to_numpy())
                    c3 = np.column_stack([xs3, ys3])
                    n_neighbors = 5 if len(c3) >= 5 else 2
                    nbrs = NearestNeighbors(n_neighbors=n_neighbors, algorithm="ball_tree")
                    nbrs.fit(c3)
                    d3, j3 = nbrs.kneighbors(c3)
                    pick_col = 3 if n_neighbors >= 4 else 1
                    try:
                        sub_nodes = ox.distance.nearest_nodes(G, X=sub_pts.geometry.x.values, Y=sub_pts.geometry.y.values)
                        sub_nodes = np.asarray(sub_nodes, dtype=int)
                    except Exception:
                        sub_nodes = None
                    tt = []
                    for ii in range(len(sub_pts)):
                        jj = int(j3[ii, pick_col])
                        if sub_nodes is None:
                            continue
                        tmin = _pair_time_min(int(sub_nodes[ii]), int(sub_nodes[jj]), float(d3[ii, pick_col]))
                        if tmin > 0:
                            tt.append(float(tmin))
                    step_min = float(np.median(tt)) if tt else 0.0
            except Exception:
                step_min = 0.0

            svc_r = (avg_del_r * float(service_del_min) + avg_pup_r * float(service_pup_min)) / max(avg_mix_r, 1e-9)
            cap_r = _capacity_stops_per_route(float(best_stem or 0.0), float(step_min or 0.0), float(svc_r))
            k_r = int(max(1, math.ceil(avg_mix_r / max(cap_r, 1))))

            # MAIN fallback (hub caps overflow)
            stem_main = float(hub_dists.get(main_id, {}).get(int(seed_node), 0.0) / 60.0) if (seed_node is not None and main_id in hub_dists) else float(best_stem or 0.0)
            if stem_cap_min > 0.0:
                stem_main = min(float(stem_main), float(stem_cap_min))
            cap_main = _capacity_stops_per_route(stem_main, float(step_min or 0.0), float(svc_r))
            k_main = int(max(1, math.ceil(avg_mix_r / max(cap_main, 1))))

            regions.append({
                "region": int(i + 1),
                "hub_id": best_h,
                "avg_mix": float(avg_mix_r),
                "stem": float(best_stem or 0.0),
                "step": float(step_min or 0.0),
                "cap": int(cap_r),
                "k": int(k_r),
                "stem_main": float(stem_main),
                "cap_main": int(cap_main),
                "k_main": int(k_main),
            })

        if not regions:
            return _choose_k_time_based_network_typical(
                del_pts, pup_pts, mix_pts, service_del_min, service_pup_min, log_label=log_label
            )

        # Apply hub caps by reassigning far regions to MAIN
        hub_caps = {h["hub_id"]: h.get("cap_routes", None) for h in hubs}
        by_hub: Dict[str, List[dict]] = {}
        for r in regions:
            by_hub.setdefault(r["hub_id"], []).append(r)

        for hid, reg_list in by_hub.items():
            cap_r = hub_caps.get(hid, None)
            if cap_r is None or cap_r <= 0:
                continue
            total_k = sum(int(r["k"]) for r in reg_list)
            if total_k <= cap_r:
                continue
            reg_list_sorted = sorted(reg_list, key=lambda r: float(r.get("stem", 0.0)), reverse=True)
            for r in reg_list_sorted:
                if total_k <= cap_r:
                    break
                if hid == main_id:
                    break
                total_k -= int(r["k"])
                r["hub_id"] = main_id
                r["stem"] = float(r.get("stem_main", 0.0))
                r["cap"] = int(r.get("cap_main", 1))
                r["k"] = int(r.get("k_main", 1))
                total_k += int(r["k"])

        k_total = int(max(1, min(400, sum(int(r["k"]) for r in regions))))

        # Guardrail: if a benchmark is provided, prevent runaway K in the regions model.
        try:
            if benchmark_gdf is not None and len(benchmark_gdf):
                bench_k = int(len(benchmark_gdf))
                max_factor = 3.0
                k_cap = int(max(10, round(bench_k * max_factor)))
                if k_total > k_cap:
                    logger.warn(
                        f"Time-based K (regions): clamping K from {k_total} to {k_cap} based on benchmark count={bench_k} (factor={max_factor:.1f})."
                    )
                    k_total = k_cap
        except Exception:
            pass

        if log_label and (log_label not in k_explain_logged):
            hub_summary = {}
            for r in regions:
                h = r["hub_id"]
                hub_summary.setdefault(h, {"k": 0, "mix": 0.0, "stem": [], "step": []})
                hub_summary[h]["k"] += int(r["k"])
                hub_summary[h]["mix"] += float(r["avg_mix"])
                hub_summary[h]["stem"].append(float(r["stem"]))
                hub_summary[h]["step"].append(float(r["step"]))
            parts = []
            for h, s in hub_summary.items():
                parts.append(
                    f"{h}:{s['k']} routes (avgStops={s['mix']:.1f}/d, stem~{np.median(s['stem']):.1f}m, step~{np.median(s['step']):.1f}m)"
                )
            rad_hint = f"megaR~{params.megacog_radius_m:.0f}m" if 'params' in locals() else ""
            logger.info(
                f"K selection ({log_label}): Time-based Cap (Network aware | demand regions) -> "
                f"avg_del={avg_del:.1f}/d, avg_pup={avg_pup:.1f}/d, avg_mix={avg_mix:.1f}/d, "
                f"budget={budget:.0f}m, overhead={overhead:.0f}m, svc_del={service_del_min:.1f}m, svc_pup={service_pup_min:.1f}m, "
                f"regions={len(regions)} {rad_hint}; hubs: " + ", ".join(parts) + f" => K={k_total}."
            )
            k_explain_logged.add(log_label)

        return k_total


    def _score_polygons(
        polys: gpd.GeoDataFrame,
        points_ag: gpd.GeoDataFrame,
        mode: ModeSettings,
        polygon_set: str,
        tf_id: str,
        tf_label: str,
        service_time_min: float,
        points_ag_delivery: gpd.GeoDataFrame | None = None,
        points_ag_pickup: gpd.GeoDataFrame | None = None,
    ) -> Tuple[gpd.GeoDataFrame, pd.DataFrame]:
        if polys is None or polys.empty:
            return polys, pd.DataFrame()
        polys = polys.copy()
        polys["polygon_set"] = polygon_set
        polys["timeframe"] = tf_label
        polys["timeframe_id"] = tf_id

        if points_ag is None or points_ag.empty:
            polys["days_analyzed"] = 0
            polys["avg_stops_per_day"] = 0.0
            polys["avg_pieces_per_day"] = 0.0
            polys["utilization_pct"] = 0.0
            polys["demand_share_pct"] = 0.0
            polys["budget_min"] = float(settings.shift_hours * 60.0)
            polys["stem_main_min"] = 0.0
            polys["hub_used_id"] = "MAIN"
            polys["hub_used_name"] = "Main Hub"
            polys["stem_used_min"] = 0.0
            polys["stem_by_hub"] = "{}"
            polys["service_min"] = 0.0
            polys["avg_step_min"] = 0.0
            polys["intra_min"] = 0.0
            polys["overhead_min"] = float(settings.overhead_minutes)
            polys["total_min"] = polys["overhead_min"]
            return polys, polys.drop(columns="geometry").copy()

        pts = points_ag.copy()
        pts["pieces"] = pd.to_numeric(pts.get("pieces", pts.get("piezas", 0.0)), errors="coerce").fillna(0.0)
        days_total = int(pts["fecha_key"].nunique()) if "fecha_key" in pts.columns else 1

        # utilization baseline (avg/day) by selected metric
        # Fix9: winsorize daily demand within the timeframe to reduce weekend/vacation bias.
        metric = _effective_metric(pts, mode.capacity_metric or "stops", f"score:{polygon_set}:{tf_id}")
        if "fecha_key" in pts.columns and len(pts):
            if metric == "pieces":
                d = pts.groupby("fecha_key")["pieces"].sum().values
            else:
                d = pts.groupby("fecha_key")["stops"].sum().values
            try:
                total_avg = float(_winsor_mean(np.asarray(d, dtype=float))[0])
            except Exception:
                total_avg = float(np.mean(d)) if len(d) else 0.0
        else:
            # Fallback: no fecha_key present (or empty).
            total_avg = float(pts["pieces"].sum()) if metric == "pieces" else float(len(pts))

        # join points -> polygons
        join = gpd.sjoin(pts, polys[["seed_id","geometry"]], how="left", predicate="within")
        join = join.dropna(subset=["seed_id"])
        if join.empty:
            polys["days_analyzed"] = days_total
            polys["avg_stops_per_day"] = 0.0
            polys["avg_pieces_per_day"] = 0.0
            polys["utilization_pct"] = 0.0
            polys["demand_share_pct"] = 0.0
            polys["budget_min"] = float(settings.shift_hours * 60.0)
            polys["stem_main_min"] = 0.0
            polys["hub_used_id"] = "MAIN"
            polys["hub_used_name"] = "Main Hub"
            polys["stem_used_min"] = 0.0
            polys["stem_by_hub"] = "{}"
            polys["service_min"] = 0.0
            polys["avg_step_min"] = 0.0
            polys["intra_min"] = 0.0
            polys["overhead_min"] = float(settings.overhead_minutes)
            polys["total_min"] = polys["overhead_min"]
            return polys, polys.drop(columns="geometry").copy()

        # Fix10: informational metrics per polygon/timeframe (Servicio %, Tarifa totals by Servicio, Sender %, Area/Streets)
        svc_codes = ["SC","CD","SE","SS","CE","NA"]
        svc_piece_cols = [f"pieces_srv_{c}" for c in svc_codes]
        svc_tar_cols = [f"tarifa_srv_{c}" for c in svc_codes]
        sender_cols = ["pieces_sender_cash","pieces_sender_credit","pieces_sender_prepaid"]

        def _ensure_metric_cols(df: pd.DataFrame) -> pd.DataFrame:
            for c in svc_piece_cols + svc_tar_cols + sender_cols + ["tarifa"]:
                if c not in df.columns:
                    df[c] = 0.0
            for c in svc_piece_cols + svc_tar_cols + sender_cols + ["tarifa","pieces"]:
                df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
            return df

        def _fmt_pct(num: float, denom: float) -> str:
            if denom <= 0:
                return "0%"
            try:
                return f"{int(round(100.0 * float(num) / float(denom)))}%"
            except Exception:
                return "0%"

        def _fmt_money(v: float) -> str:
            try:
                return "Q" + format(float(v), ",.2f")
            except Exception:
                return "Q0.00"

        def _sum_by_seed(join_df: gpd.GeoDataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
            if join_df is None or len(join_df) == 0:
                empty = pd.DataFrame(index=pd.Index([], name="seed_id"))
                return empty, empty, empty
            j = _ensure_metric_cols(join_df.copy())
            # seed_id may be numeric or string (e.g., "T57"). Treat as string to avoid casting failures.
            if "seed_id" in j.columns:
                j["seed_id"] = j["seed_id"].astype(str)
            svc_sum = j.groupby("seed_id")[svc_piece_cols].sum(min_count=1)
            tar_sum = j.groupby("seed_id")[svc_tar_cols].sum(min_count=1)
            snd_sum = j.groupby("seed_id")[sender_cols].sum(min_count=1)
            return svc_sum, tar_sum, snd_sum

        # Base dataset (single scenario) metrics
        join = _ensure_metric_cols(join)
        svc_sum_base, tar_sum_base, snd_sum_base = _sum_by_seed(join)

        # Mixed scenario needs Delivery/Pickup split (D/P) for Servicio/Tarifa/Sender
        if polygon_set == "mixed" and points_ag_delivery is not None and points_ag_pickup is not None:
            try:
                j_del = gpd.sjoin(points_ag_delivery.copy(), polys[["seed_id","geometry"]], how="left", predicate="within")
                j_del = j_del.dropna(subset=["seed_id"]).copy()
                j_del["seed_id"] = j_del["seed_id"].astype(str)
            except Exception:
                j_del = gpd.GeoDataFrame()
            try:
                j_pup = gpd.sjoin(points_ag_pickup.copy(), polys[["seed_id","geometry"]], how="left", predicate="within")
                j_pup = j_pup.dropna(subset=["seed_id"]).copy()
                j_pup["seed_id"] = j_pup["seed_id"].astype(str)
            except Exception:
                j_pup = gpd.GeoDataFrame()
            svc_sum_del, tar_sum_del, snd_sum_del = _sum_by_seed(j_del)
            svc_sum_pup, tar_sum_pup, snd_sum_pup = _sum_by_seed(j_pup)

            servicio_map = {}
            tarifa_map = {}
            sender_map = {}
            for sid in polys["seed_id"].astype(str).tolist():
                # Servicio % (per dataset)
                den_d = float(svc_sum_del.loc[sid].sum()) if sid in svc_sum_del.index else 0.0
                den_p = float(svc_sum_pup.loc[sid].sum()) if sid in svc_sum_pup.index else 0.0
                parts = []
                for code in svc_codes:
                    vd = float(svc_sum_del.loc[sid, f"pieces_srv_{code}"]) if (sid in svc_sum_del.index and f"pieces_srv_{code}" in svc_sum_del.columns) else 0.0
                    vp = float(svc_sum_pup.loc[sid, f"pieces_srv_{code}"]) if (sid in svc_sum_pup.index and f"pieces_srv_{code}" in svc_sum_pup.columns) else 0.0
                    parts.append(f"{code}={_fmt_pct(vd, den_d)}/{_fmt_pct(vp, den_p)}")
                servicio_map[sid] = "Servicio % (D/P): " + ", ".join(parts)

                # Tarifa totals by Servicio (per dataset)
                parts_t = []
                for code in svc_codes:
                    td = float(tar_sum_del.loc[sid, f"tarifa_srv_{code}"]) if (sid in tar_sum_del.index and f"tarifa_srv_{code}" in tar_sum_del.columns) else 0.0
                    tp = float(tar_sum_pup.loc[sid, f"tarifa_srv_{code}"]) if (sid in tar_sum_pup.index and f"tarifa_srv_{code}" in tar_sum_pup.columns) else 0.0
                    parts_t.append(f"{code}={_fmt_money(td)}/{_fmt_money(tp)}")
                tarifa_map[sid] = "Tarifa by Servicio (D/P): " + ", ".join(parts_t)

                # Sender mix (Cash/Credit/Prepaid) (per dataset)
                den_sd = float(snd_sum_del.loc[sid].sum()) if sid in snd_sum_del.index else 0.0
                den_sp = float(snd_sum_pup.loc[sid].sum()) if sid in snd_sum_pup.index else 0.0
                cash_d = float(snd_sum_del.loc[sid, "pieces_sender_cash"]) if sid in snd_sum_del.index else 0.0
                cred_d = float(snd_sum_del.loc[sid, "pieces_sender_credit"]) if sid in snd_sum_del.index else 0.0
                pre_d = float(snd_sum_del.loc[sid, "pieces_sender_prepaid"]) if sid in snd_sum_del.index else 0.0
                cash_p = float(snd_sum_pup.loc[sid, "pieces_sender_cash"]) if sid in snd_sum_pup.index else 0.0
                cred_p = float(snd_sum_pup.loc[sid, "pieces_sender_credit"]) if sid in snd_sum_pup.index else 0.0
                pre_p = float(snd_sum_pup.loc[sid, "pieces_sender_prepaid"]) if sid in snd_sum_pup.index else 0.0
                sender_map[sid] = (
                    f"Sender (Cash/Credit/Prepaid) D/P: "
                    f"{_fmt_pct(cash_d, den_sd)}/{_fmt_pct(cred_d, den_sd)}/{_fmt_pct(pre_d, den_sd)}"
                    f" / {_fmt_pct(cash_p, den_sp)}/{_fmt_pct(cred_p, den_sp)}/{_fmt_pct(pre_p, den_sp)}"
                )

            polys["servicio_pct_str"] = polys["seed_id"].astype(str).map(servicio_map).fillna("")
            polys["tarifa_by_servicio_str"] = polys["seed_id"].astype(str).map(tarifa_map).fillna("")
            polys["sender_pct_str"] = polys["seed_id"].astype(str).map(sender_map).fillna("")
        else:
            # Single scenario strings
            servicio_map = {}
            tarifa_map = {}
            sender_map = {}
            for sid in polys["seed_id"].astype(str).tolist():
                den = float(svc_sum_base.loc[sid].sum()) if sid in svc_sum_base.index else 0.0
                parts = []
                for code in svc_codes:
                    v = float(svc_sum_base.loc[sid, f"pieces_srv_{code}"]) if (sid in svc_sum_base.index and f"pieces_srv_{code}" in svc_sum_base.columns) else 0.0
                    parts.append(f"{code}={_fmt_pct(v, den)}")
                servicio_map[sid] = "Servicio %: " + ", ".join(parts)

                parts_t = []
                for code in svc_codes:
                    v = float(tar_sum_base.loc[sid, f"tarifa_srv_{code}"]) if (sid in tar_sum_base.index and f"tarifa_srv_{code}" in tar_sum_base.columns) else 0.0
                    parts_t.append(f"{code}={_fmt_money(v)}")
                tarifa_map[sid] = "Tarifa by Servicio: " + ", ".join(parts_t)

                den_s = float(snd_sum_base.loc[sid].sum()) if sid in snd_sum_base.index else 0.0
                cash = float(snd_sum_base.loc[sid, "pieces_sender_cash"]) if sid in snd_sum_base.index else 0.0
                cred = float(snd_sum_base.loc[sid, "pieces_sender_credit"]) if sid in snd_sum_base.index else 0.0
                pre = float(snd_sum_base.loc[sid, "pieces_sender_prepaid"]) if sid in snd_sum_base.index else 0.0
                sender_map[sid] = f"Sender (Cash/Credit/Prepaid): {_fmt_pct(cash, den_s)}/{_fmt_pct(cred, den_s)}/{_fmt_pct(pre, den_s)}"

            polys["servicio_pct_str"] = polys["seed_id"].astype(str).map(servicio_map).fillna("")
            polys["tarifa_by_servicio_str"] = polys["seed_id"].astype(str).map(tarifa_map).fillna("")
            polys["sender_pct_str"] = polys["seed_id"].astype(str).map(sender_map).fillna("")

        # Area/Streets metric (approximate: sum of intersecting street segment lengths)
        try:
            p_utm = polys.to_crs(utm)
            polys["area_km2"] = (p_utm.area / 1e6).astype(float)
            streets_km = []
            if streets_utm is not None and streets_sindex is not None:
                for geom in p_utm.geometry:
                    try:
                        idx = list(streets_sindex.query(geom, predicate="intersects"))
                    except Exception:
                        idx = []
                    if idx:
                        streets_km.append(float(streets_utm.iloc[idx].geometry.length.sum() / 1000.0))
                    else:
                        streets_km.append(0.0)
            else:
                streets_km = [0.0] * len(p_utm)
            polys["streets_km"] = streets_km
            polys["km_area_streets_str"] = polys.apply(lambda r: f"Km (Area/Streets): {r['area_km2']:,.0f}km2/{r['streets_km']:,.0f}km", axis=1)
        except Exception:
            polys["area_km2"] = 0.0
            polys["streets_km"] = 0.0
            polys["km_area_streets_str"] = ""

        daily = join.groupby(["seed_id","fecha_key"], as_index=False).agg(
            stops=("stops","sum"),
            pieces=("pieces","sum"),
        )

        # Fix9: winsorized mean per territory (per-seed) to avoid outlier days dominating.
        def _winsor_mean_safe(values: np.ndarray) -> float:
            try:
                a = np.asarray(values, dtype=float)
                a = a[np.isfinite(a)]
                if a.size == 0:
                    return 0.0
                # Only winsorize when we have enough days; otherwise raw mean.
                if a.size < 8:
                    return float(np.mean(a))
                return float(_winsor_mean(a)[0])
            except Exception:
                try:
                    return float(np.mean(values))
                except Exception:
                    return 0.0

        avg_rows: List[Dict[str, Any]] = []
        for sid, g in daily.groupby("seed_id"):
            avg_rows.append({
                "seed_id": sid,
                "avg_stops_per_day": _winsor_mean_safe(g["stops"].values),
                "avg_pieces_per_day": _winsor_mean_safe(g["pieces"].values),
            })
        avg = pd.DataFrame(avg_rows)
        avg["days_analyzed"] = days_total

        # Map each point to nearest network node once (used for stem + intra travel)
        try:
            join["_node"] = ox.distance.nearest_nodes(G, X=join.geometry.x.values, Y=join.geometry.y.values)
        except Exception:
            join["_node"] = None

        # Fix9: Stem time must be robust and realistic for remote territories.
        # Use a percentile across all demand nodes in the territory rather than "5 closest".
        # (Otherwise stem can collapse to ~0 for many polygons, and remote clusters get split.)
        def _stem_quantile_min(nodes: np.ndarray, dist_map: Dict[int, float], q: float = 60.0) -> float:
            vals: List[float] = []
            for n in nodes:
                try:
                    t = dist_map.get(int(n), None)
                except Exception:
                    t = None
                if t is None:
                    continue
                try:
                    t = float(t)
                except Exception:
                    continue
                if not math.isfinite(t):
                    continue
                vals.append(t / 60.0)  # minutes
            if not vals:
                return 0.0
            arr = np.asarray(vals, dtype=float)
            arr = arr[np.isfinite(arr)]
            if arr.size == 0:
                return 0.0
            # Prefer positive times; fall back to including zeros if needed.
            pos = arr[arr > 0]
            use = pos if pos.size >= 5 else arr
            try:
                return float(np.percentile(use, q))
            except Exception:
                return float(np.median(use))

        # Fix12: Stem-time cap per leg (applies to all hubs).
        stem_cap_pct = float(getattr(settings, 'stem_cap_pct', 12.5) or 12.5)
        stem_cap_min = max(0.0, float(settings.shift_hours) * 60.0 * (stem_cap_pct / 100.0))

        stem_main: Dict[str, float] = {}
        stem_used: Dict[str, float] = {}
        stem_main_km: Dict[str, float] = {}
        stem_used_km: Dict[str, float] = {}
        stem_used_speed_kmh: Dict[str, float] = {}
        stem_by_hub_json: Dict[str, str] = {}
        hub_used_id_by_seed: Dict[str, str] = {}

        # Determine which hub should be used for totals (main unless polygons carry hub_id from reshaping).
        if "hub_id" in polys.columns:
            _hub_map = polys.set_index("seed_id")["hub_id"].astype(str).to_dict()
        else:
            _hub_map = {}

        def _stem_quantile_km(nodes: np.ndarray, dist_map_m: Dict[int, float], q: float = 60.0) -> float:
            vals: List[float] = []
            for n in nodes:
                try:
                    d = dist_map_m.get(int(n), None)
                except Exception:
                    d = None
                if d is None:
                    continue
                try:
                    d = float(d)
                except Exception:
                    continue
                if not math.isfinite(d):
                    continue
                vals.append(d / 1000.0)
            if not vals:
                return 0.0
            arr = np.asarray(vals, dtype=float)
            arr = arr[np.isfinite(arr)]
            if arr.size == 0:
                return 0.0
            pos = arr[arr > 0]
            use = pos if pos.size >= 5 else arr
            try:
                return float(np.percentile(use, q))
            except Exception:
                return float(np.median(use))

        if join["_node"].notna().any() and hub_dists:
            for sid, sub in join.groupby("seed_id"):
                sid_s = str(sid)
                nodes = pd.unique(sub["_node"].dropna().astype(int).values)
                hub_stems: Dict[str, float] = {}
                hub_stem_km: Dict[str, float] = {}
                for hub_id, dist_map in hub_dists.items():
                    val = _stem_quantile_min(nodes, dist_map)
                    if stem_cap_min > 0.0:
                        val = min(float(val), float(stem_cap_min))
                    hub_stems[str(hub_id)] = float(val)
                    try:
                        dist_map_m = hub_len_dists.get(str(hub_id), {})
                        hub_stem_km[str(hub_id)] = float(_stem_quantile_km(nodes, dist_map_m))
                    except Exception:
                        hub_stem_km[str(hub_id)] = 0.0
                stem_main[sid_s] = float(hub_stems.get("MAIN", 0.0))
                stem_main_km[sid_s] = float(hub_stem_km.get("MAIN", 0.0))

                used_id = str(_hub_map.get(sid, "MAIN"))
                if used_id not in hub_stems:
                    used_id = "MAIN"
                hub_used_id_by_seed[sid_s] = used_id
                stem_used[sid_s] = float(hub_stems.get(used_id, 0.0))
                stem_used_km[sid_s] = float(hub_stem_km.get(used_id, 0.0))
                try:
                    tmin = float(stem_used[sid_s])
                    dkm = float(stem_used_km[sid_s])
                    stem_used_speed_kmh[sid_s] = (dkm / (tmin / 60.0)) if (tmin > 0.0) else 0.0
                except Exception:
                    stem_used_speed_kmh[sid_s] = 0.0

                # Store a compact JSON dict keyed by hub name for downstream tools.
                named = {hub_id_to_name.get(hid, hid): float(val) for hid, val in hub_stems.items()}
                stem_by_hub_json[sid_s] = json.dumps(named, ensure_ascii=False)

        avg["stem_main_min"] = avg["seed_id"].astype(str).map(stem_main).fillna(0.0)
        avg["stem_main_km"] = avg["seed_id"].astype(str).map(stem_main_km).fillna(0.0)
        avg["hub_used_id"] = avg["seed_id"].astype(str).map(hub_used_id_by_seed).fillna("MAIN")
        avg["hub_used_name"] = avg["hub_used_id"].map(hub_id_to_name).fillna("Main Hub")
        avg["stem_used_min"] = avg["seed_id"].astype(str).map(stem_used).fillna(avg["stem_main_min"]) 
        avg["stem_used_km"] = avg["seed_id"].astype(str).map(stem_used_km).fillna(avg["stem_main_km"]) 
        avg["stem_used_speed_kmh"] = avg["seed_id"].astype(str).map(stem_used_speed_kmh).fillna(0.0)
        avg["stem_by_hub"] = avg["seed_id"].astype(str).map(stem_by_hub_json).fillna("{}")
        avg["budget_min"] = float(settings.shift_hours * 60.0)
        avg["overhead_min"] = float(settings.overhead_minutes)
        avg["service_min"] = avg["avg_stops_per_day"] * float(service_time_min)

        # Intra travel estimate (avg/day): network-aware nearest-neighbor step time * (stops/day-1)
        # We sample a limited number of historical points per polygon to keep this fast on huge datasets.
        avg_step_by_poly: Dict[str, float] = {}
        avg_step_km_by_poly: Dict[str, float] = {}
        avg_step_speed_kmh_by_poly: Dict[str, float] = {}
        if bool(getattr(settings, "intra_network_enabled", True)) and join["_node"].notna().any():
            # Cache both time (min) and distance (km) for node pairs
            pair_cache: Dict[Tuple[int, int], Tuple[float, float]] = {}
            med_speed_kmh = float(np.median([sm.speed(h) for h in HOURS])) if sm else 20.0
            max_n = int(getattr(settings, "intra_sample_points", 60) or 60)
            max_n = max(20, min(max_n, 200))

            def _pair_time_dist(n1: int, n2: int, fallback_m: Optional[float] = None) -> Optional[Tuple[float, float]]:
                a, b = (int(n1), int(n2))
                if a == b:
                    return (0.0, 0.0)
                key = (a, b) if a < b else (b, a)
                if key in pair_cache:
                    return pair_cache[key]
                try:
                    sec = nx.shortest_path_length(G, a, b, weight="travel_time")
                    m = float(sec) / 60.0
                    dist_m = nx.shortest_path_length(G, a, b, weight="length")
                    dkm = float(dist_m) / 1000.0
                except Exception:
                    if fallback_m is None:
                        return None
                    # Fallback: euclidean distance with median speed
                    km = float(fallback_m) / 1000.0
                    m = (km / max(med_speed_kmh, 1e-6)) * 60.0
                    dkm = float(km)
                if m < 0 or m > 120:
                    return None
                pair_cache[key] = (float(m), float(dkm))
                return pair_cache[key]

            # compute per polygon
            for sid, sub in join.groupby("seed_id"):
                sub = sub.dropna(subset=["_node"]).copy()
                if len(sub) < 2:
                    avg_step_by_poly[str(sid)] = 0.0
                    continue
                n = min(len(sub), max_n)
                try:
                    sub_s = sub.sample(n=n, random_state=42) if len(sub) > n else sub
                except Exception:
                    sub_s = sub.head(n)

                try:
                    xs, ys = fwd.transform(sub_s.geometry.x.to_numpy(), sub_s.geometry.y.to_numpy())
                    coords = np.column_stack([xs, ys])
                    nbrs = NearestNeighbors(n_neighbors=2, algorithm="ball_tree")
                    nbrs.fit(coords)
                    knn_dists, idxs = nbrs.kneighbors(coords)
                except Exception:
                    avg_step_by_poly[str(sid)] = 0.0
                    continue

                nodes = sub_s["_node"].astype(int).to_numpy()
                times: List[float] = []
                distkms: List[float] = []
                for i in range(len(nodes)):
                    j = int(idxs[i, 1])  # nearest neighbor (excluding self)
                    fallback_m = float(knn_dists[i, 1])
                    td = _pair_time_dist(int(nodes[i]), int(nodes[j]), fallback_m=fallback_m)
                    if td is None:
                        continue
                    tmin, dkm = td
                    times.append(float(tmin))
                    distkms.append(float(dkm))
                if times:
                    # median is robust to outliers and a better proxy than mean
                    avg_step_by_poly[str(sid)] = float(np.median(times))
                    avg_step_km_by_poly[str(sid)] = float(np.median(distkms)) if distkms else 0.0
                    try:
                        tm = float(avg_step_by_poly[str(sid)])
                        km = float(avg_step_km_by_poly[str(sid)])
                        avg_step_speed_kmh_by_poly[str(sid)] = (km / (tm / 60.0)) if tm > 0 else 0.0
                    except Exception:
                        avg_step_speed_kmh_by_poly[str(sid)] = 0.0
                else:
                    avg_step_by_poly[str(sid)] = 0.0
                    avg_step_km_by_poly[str(sid)] = 0.0
                    avg_step_speed_kmh_by_poly[str(sid)] = 0.0
        # Fill defaults for polygons without enough points
        for sid in polys["seed_id"].astype(str).tolist():
            if sid not in avg_step_km_by_poly:
                avg_step_km_by_poly[sid] = 0.0
            if sid not in avg_step_speed_kmh_by_poly:
                avg_step_speed_kmh_by_poly[sid] = 0.0

        avg["avg_step_min"] = avg["seed_id"].astype(str).map(avg_step_by_poly).fillna(0.0)
        avg["avg_step_km"] = avg["seed_id"].astype(str).map(avg_step_km_by_poly).fillna(0.0)
        avg["avg_step_speed_kmh"] = avg["seed_id"].astype(str).map(avg_step_speed_kmh_by_poly).fillna(0.0)
        avg["intra_min"] = (avg["avg_stops_per_day"].clip(lower=0.0) - 1.0).clip(lower=0.0) * avg["avg_step_min"].clip(lower=0.0)
        avg["intra_km"] = (avg["avg_stops_per_day"].clip(lower=0.0) - 1.0).clip(lower=0.0) * avg["avg_step_km"].clip(lower=0.0)
        avg["intra_speed_kmh"] = np.where(avg["intra_min"] > 0.0, avg["intra_km"] / (avg["intra_min"] / 60.0), 0.0)

        # Total minutes uses the hub actually serving the polygon (main unless reshaped by user-entered minihubs).
        avg["total_min"] = 2.0 * avg["stem_used_min"] + avg["service_min"] + avg["intra_min"] + avg["overhead_min"]

        # Effective time budget once overhead + stem are deducted (metrics only).
        avg["effective_budget_min"] = (avg["budget_min"] - avg["overhead_min"] - 2.0 * avg["stem_used_min"]).clip(lower=0.0)

        # Fix12: demand share (context) and time-based utilization (operational realism)
        if metric == "pieces":
            avg["demand_share_pct"] = (avg["avg_pieces_per_day"] / max(total_avg, 1e-9)) * 100.0
        else:
            avg["demand_share_pct"] = (avg["avg_stops_per_day"] / max(total_avg, 1e-9)) * 100.0

        denom = avg["budget_min"].replace(0.0, np.nan)
        avg["utilization_pct"] = (avg["total_min"] / denom) * 100.0
        avg["utilization_pct"] = avg["utilization_pct"].replace([np.inf, -np.inf], np.nan).fillna(0.0)

        polys = polys.merge(avg, on="seed_id", how="left")
        polys["days_analyzed"] = polys["days_analyzed"].fillna(days_total).astype(int)
        for c in [
            "avg_stops_per_day","avg_pieces_per_day","demand_share_pct","utilization_pct","budget_min",
            "stem_main_min","stem_main_km","stem_used_min","stem_used_km","stem_used_speed_kmh",
            "service_min","avg_step_min","avg_step_km","avg_step_speed_kmh",
            "intra_min","intra_km","intra_speed_kmh",
            "overhead_min","total_min","effective_budget_min",
        ]:
            polys[c] = pd.to_numeric(polys.get(c, 0.0), errors="coerce").fillna(0.0)

        # return metrics table (no geometry)
        metrics = polys.drop(columns="geometry").copy()
        return polys, metrics


    def _compute_benchmark_leakage(
        bench_polys: gpd.GeoDataFrame,
        visits: gpd.GeoDataFrame,
        value_col: str = "pieces",
        id_col: str = "seed_id",
    ) -> Dict[str, float]:
        """Benchmark leakage metric.

        For each polygon and day:
          1) pick the route (Ruta) with the most *value* inside the polygon
          2) leakage = (that route's value outside polygon) / (route total for the day)

        Returns: {seed_id: avg_leakage_pct}
        """
        if bench_polys is None or bench_polys.empty:
            return {}
        if visits is None or visits.empty:
            return {}
        if "ruta" not in visits.columns:
            logger.warn("Leakage requested but 'ruta' column missing; leakage will be omitted.")
            return {}
        if value_col not in visits.columns:
            return {}

        pts = visits[["ruta", "fecha_key", value_col, "geometry"]].copy()
        pts["ruta"] = pts["ruta"].astype(str).fillna("UNKNOWN")

        # spatial join points->benchmark polygon
        try:
            joined = gpd.sjoin(pts, bench_polys[[id_col, "geometry"]], how="inner", predicate="within")
        except Exception:
            # older geopandas
            joined = gpd.sjoin(pts, bench_polys[[id_col, "geometry"]], how="inner", op="within")  # type: ignore
        if joined.empty:
            return {}

        inside = joined.groupby([id_col, "fecha_key", "ruta"], as_index=False)[value_col].sum()
        route_tot = pts.groupby(["fecha_key", "ruta"], as_index=False)[value_col].sum().rename(columns={value_col: "route_total"})
        inside = inside.merge(route_tot, on=["fecha_key", "ruta"], how="left")
        inside["route_total"] = pd.to_numeric(inside["route_total"], errors="coerce").fillna(0.0)

        # per polygon-day: pick the max-inside route
        try:
            idx = inside.groupby([id_col, "fecha_key"])[value_col].idxmax()
            best = inside.loc[idx].copy()
        except Exception:
            # fallback
            best = inside.sort_values(value_col, ascending=False).drop_duplicates([id_col, "fecha_key"]).copy()

        best[value_col] = pd.to_numeric(best[value_col], errors="coerce").fillna(0.0)
        denom = best["route_total"].replace(0.0, np.nan)
        best["leakage"] = (best["route_total"] - best[value_col]) / denom
        best["leakage"] = best["leakage"].clip(lower=0.0, upper=1.0).fillna(0.0)

        out = best.groupby(id_col)["leakage"].mean().to_dict()
        # convert to percent
        return {str(k): float(v) * 100.0 for k, v in out.items()}

    # ---------- Step 11: placeholder (MegaCOG seeds are produced per timeframe) ----------
    set_step(11, "done")

    # ---------- Step 12-15: Multi-timeframe loop ----------
    # Ensure timeframe plan is not empty
    plan = settings.timeframe_plan or TimeframePlan()
    if not any([plan.include_overall, plan.include_month_avg, plan.include_month, plan.include_quarter_avg, plan.include_quarter, plan.include_semester_avg, plan.include_semester]):
        plan.include_overall = True

    ym_union = union_year_months(settings.years_months_delivery, settings.years_months_pickup)
    tfs = build_timeframes(plan, ym_union)
    if not tfs:
        tfs = build_timeframes(TimeframePlan(include_overall=True), ym_union)

    # output structure
    out_geo = outdir / "geojson"
    out_csv = outdir / "tables"
    out_tf = outdir / "timeframes"
    export_geo = bool(getattr(settings, 'export_geojson', True))
    export_tables = bool(getattr(settings, 'export_tables', True))
    export_point_map = bool(getattr(settings, 'export_point_map', True))

    if export_geo:
        out_geo.mkdir(exist_ok=True, parents=True)
    if export_tables or export_point_map:
        out_csv.mkdir(exist_ok=True, parents=True)
    out_tf.mkdir(exist_ok=True, parents=True)
    # point-to-polygon map (append per timeframe)
    map_csv_path = (out_csv / "points_polygon_map.csv") if export_point_map else None
    if map_csv_path is not None and map_csv_path.exists():
        map_csv_path.unlink()

    # Step 6: Operational metrics (Route Planner-ready)
    operational_metrics_all: List[pd.DataFrame] = []
    operational_metrics_csv = outdir / 'operational_metrics.csv'
    operational_metrics_parquet = outdir / 'operational_metrics.parquet'

    # Step 7: Route Planner base (hub selection + time budget)
    planner_base_all: List[pd.DataFrame] = []
    planner_base_csv = outdir / 'planner_base.csv'
    planner_base_parquet = outdir / 'planner_base.parquet'
    # Step 8: Route Planner load (work content minutes)
    planner_load_all: List[pd.DataFrame] = []
    planner_load_csv = outdir / 'planner_load.csv'
    planner_load_parquet = outdir / 'planner_load.parquet'

    # Step 9: Route Planner balancing recommendations
    planner_recs_all: List[pd.DataFrame] = []
    planner_balance_all: List[pd.DataFrame] = []
    planner_recs_csv = outdir / 'planner_recommendations.csv'
    planner_recs_parquet = outdir / 'planner_recommendations.parquet'
    planner_balance_csv = outdir / 'planner_balance_summary.csv'
    planner_balance_parquet = outdir / 'planner_balance_summary.parquet'


    # Optional: Hubs.csv support (Inputs/Configuration/Hubs.csv)
    config_hubs: List[Tuple[str, float, float]] = []
    try:
        app_dir = Path(__file__).resolve().parent.parent
        hubs_candidates = [
            app_dir / 'Inputs' / 'Configuration' / 'Hubs.csv',
            app_dir / 'Inputs' / 'Hubs.csv',
            app_dir / 'Hubs.csv',
        ]
        hubs_csv_path = next((p for p in hubs_candidates if p.exists()), None)
        if hubs_csv_path is not None:
            hdf = pd.read_csv(hubs_csv_path)
            # Expected columns: HubName, Lat, Lon
            name_col = 'HubName' if 'HubName' in hdf.columns else ('Hub' if 'Hub' in hdf.columns else None)
            lat_col = 'Lat' if 'Lat' in hdf.columns else ('lat' if 'lat' in hdf.columns else None)
            lon_col = 'Lon' if 'Lon' in hdf.columns else ('lon' if 'lon' in hdf.columns else None)
            if name_col and lat_col and lon_col:
                for _, r in hdf.iterrows():
                    config_hubs.append((str(r[name_col]), float(r[lat_col]), float(r[lon_col])))
                logger.info(f"Loaded {len(config_hubs)} hubs from {hubs_csv_path.name}")
            else:
                logger.warn(f"Hubs.csv found at {hubs_csv_path} but missing required columns (HubName/Lat/Lon). Ignoring.")
    except Exception as _eh:
        logger.warn(f"Could not load Hubs.csv; continuing. Reason: {_eh}")

    def _append_point_map(points_ag: gpd.GeoDataFrame, polys: gpd.GeoDataFrame, polygon_set: str, tf_label: str):
        if not export_point_map or map_csv_path is None:
            return
        if points_ag is None or points_ag.empty or polys is None or polys.empty:
            return
        join = gpd.sjoin(points_ag, polys[["seed_id","geometry"]], how="left", predicate="within")
        join = join.dropna(subset=["seed_id"])
        if join.empty:
            return
        out = pd.DataFrame({
            "polygon_set": polygon_set,
            "timeframe": tf_label,
            "polygon_id": join["seed_id"].astype(str).values,
            "lat": join.geometry.y.astype(float).values,
            "lon": join.geometry.x.astype(float).values,
        })
        out.to_csv(map_csv_path, mode="a", header=not map_csv_path.exists(), index=False)

    frames: Dict[str, Any] = {}

    # Step 11: Load priority points (SA/A) from Tomorrow_Deliveries (best-effort)
    try:
        priority_points = load_priority_points(settings=settings, logger=logger)
        if isinstance(priority_points, pd.DataFrame) and len(priority_points):
            logger.info(f'Loaded priority points: {len(priority_points)}')
        else:
            logger.info('Priority points: none found (Tomorrow_Deliveries missing or filtered).')
    except Exception as _pm:
        logger.warn(f'Priority points load failed; continuing. Reason: {_pm}')
        priority_points = pd.DataFrame(columns=['client','guia','predicted_pkgs','lat','lon'])

    tf_meta = [{"id": tf.id, "label": tf.label} for tf in tfs]
    default_tf = tfs[0].id
    # Baseline K targets (used as a stabilizer for sub-timeframes).
    stability = int(getattr(settings, "territories_per_route", 0) or 0)

    # Some modes are intentionally shared across scenarios because operations are mixed.
    # Only two polygon creation modes remain:
    #   - demand_based (default)
    #   - benchmark
    kmode = str(getattr(settings, "k_mode", "demand_based") or "demand_based").lower()
    if kmode in ("density_workload", "density", "workload", "time_based_network", "route_productivity"):
        # Backward-compat: removed modes map to demand_based.
        kmode = "demand_based"
        settings.k_mode = "demand_based"
    if kmode not in ("benchmark", "demand_based"):
        kmode = "demand_based"
        settings.k_mode = "demand_based"

    # --- K selection modes (simplified) ---
    # Only two modes remain:
    #   - benchmark: user-provided benchmark polygon count
    #   - demand_based: K is derived from the MegaCOG clustering (no tuning loops)
    if kmode == "benchmark":
        if benchmark_gdf is None or benchmark_gdf.empty:
            raise ValueError("Benchmark mode selected but no benchmark polygons were provided.")
        k_base_del = k_base_pup = k_base_mix = int(len(benchmark_gdf))
        logger.info(f"Benchmark K={len(benchmark_gdf)} (all scenarios)")
    else:
        # demand_based
        k_base_del = k_base_pup = k_base_mix = None
        logger.info("Demand-based mode: K will be derived from MegaCOG clustering per scenario/timeframe")

    set_step(12)
    for idx, tf in enumerate(tfs):
        _check_cancel()
        logger.info(f"=== Timeframe: {tf.label} ({tf.id}) [{idx+1}/{len(tfs)}] ===")

        # filter per mode
        del_tf = tf.filter_df(del_ag) if del_ag is not None else del_ag
        pup_tf = tf.filter_df(pup_ag) if pup_ag is not None else pup_ag
        mix_tf = _union_visits(del_tf, pup_tf, settings.mode_mixed)

        # K targets per scenario.
        if kmode == "benchmark":
            k_del = k_pup = k_mix = int(k_base_del or 1)
            logger.info(f"K targets (benchmark): delivery={k_del} pickup={k_pup} mixed={k_mix}")
        else:
            # Demand-based: K is derived inside the seed-building step per scenario/timeframe.
            k_del = k_pup = k_mix = 1
            logger.info("K targets (demand-based): will be derived from MegaCOGs")

        # Suggested minihubs (computed per timeframe AND per scenario; never reshapes polygons)
        sug_k = int(getattr(settings, "suggested_minihubs_k", 0) or 0)
        suggested_hubs_by_scenario: Dict[str, List[Tuple[float, float, float]]] = {"delivery": [], "pickup": [], "mixed": []}
        if sug_k > 0:
            suggested_hubs_by_scenario["delivery"] = _suggest_minihubs(del_tf, settings.mode_delivery, sug_k)
            suggested_hubs_by_scenario["pickup"] = _suggest_minihubs(pup_tf, settings.mode_pickup, sug_k)
            suggested_hubs_by_scenario["mixed"] = _suggest_minihubs(mix_tf, settings.mode_mixed, sug_k)

        # Fix9: enforce a shift-capacity band (12h default) by tuning K when allowed.
        target_min = float(getattr(settings, "shift_hours", 12.0) or 12.0) * 60.0
        low_pct = float(getattr(settings, "time_band_low_pct", 90.0) or 90.0) / 100.0
        high_pct = float(getattr(settings, "time_band_high_pct", 110.0) or 110.0) / 100.0
        low_min = target_min * min(low_pct, high_pct)
        high_min = target_min * max(low_pct, high_pct)

        def _propose_k(k_current: int, totals: np.ndarray, fixed: Optional[np.ndarray] = None) -> int:
            """Propose a bounded K adjustment.

            Fix12: previous builds could explode K (e.g., 34→177→400) when a small
            number of territories had very large total_min. We:
              - use p90 instead of max to reduce single-outlier domination
              - ignore territories not fixable by K (fixed_min >= high_min)
              - cap per-iteration growth (<= 1.5x, <= 2x absolute)
            """
            try:
                arr = np.asarray(totals, dtype=float)
                arr = arr[np.isfinite(arr)]
            except Exception:
                return int(k_current)
            if arr.size == 0:
                return int(k_current)

            if fixed is not None:
                try:
                    fx = np.asarray(fixed, dtype=float)
                    fx = fx[:arr.size]
                    msk = np.isfinite(fx) & (fx < float(high_min))
                    if msk.any():
                        arr = arr[msk]
                except Exception:
                    pass

            if arr.size == 0:
                return int(k_current)

            try:
                p90 = float(np.percentile(arr, 90.0))
            except Exception:
                p90 = float(np.max(arr))
            mean_tot = float(np.mean(arr))
            frac_under = float(np.mean(arr < float(low_min)))

            if p90 > float(high_min):
                mult = p90 / max(float(high_min), 1.0)
                desired = int(max(k_current + 1, math.ceil(k_current * mult)))
                desired = min(desired, int(math.ceil(k_current * 1.5)))
                desired = min(desired, int(k_current * 2))
                return int(min(400, max(1, desired)))

            if k_current > 1 and frac_under > 0.35 and mean_tot < float(low_min):
                desired = int(max(1, math.floor(k_current * (max(mean_tot, 1.0) / max(float(target_min), 1.0)))))
                desired = max(desired, k_current - max(1, int(round(k_current * 0.10))))
                return int(max(1, min(k_current - 1, desired)))

            return int(k_current)

        def _build_clean_score(kd: int, kp: int, km: int):
            """Generate seeds + polygons + cleanup + scoring for this timeframe."""
            # MegaCOG seeds (used for display + geojson export)
            if kmode == "demand_based":
                sd = _make_demand_based_seeds(del_tf, settings.mode_delivery, clip_poly=aoi_poly)
                sp = _make_demand_based_seeds(pup_tf, settings.mode_pickup, clip_poly=aoi_poly)
                smx = _make_demand_based_seeds(mix_tf, settings.mode_mixed, clip_poly=aoi_poly)
            else:
                sd = _make_seeds(del_tf, kd, settings.mode_delivery, clip_poly=aoi_poly)
                sp = _make_seeds(pup_tf, kp, settings.mode_pickup, clip_poly=aoi_poly)
                smx = _make_seeds(mix_tf, km, settings.mode_mixed, clip_poly=aoi_poly)

            # Polygons
            if reshape_with_minihubs and kmode != "demand_based":
                pd_ = _territories_within_hubs(del_tf, kd, settings.mode_delivery)
                pp_ = _territories_within_hubs(pup_tf, kp, settings.mode_pickup)
                pm_ = _territories_within_hubs(mix_tf, km, settings.mode_mixed)
            else:
                pd_ = _make_polys(sd, clip_poly=aoi_poly)
                pp_ = _make_polys(sp, clip_poly=aoi_poly)
                pm_ = _make_polys(smx, clip_poly=aoi_poly)

            # Cleanup pipeline (applies to Delivery/Pickup/Mixed)
            try:
                cset = CleanupSettings(
                    mode=str(settings.cleanup_mode or "A&B"),
                    hole_fill_threshold_m2=float(settings.hole_fill_threshold_m2),
                    tiny_polygon_merge_pct=float(settings.tiny_polygon_merge_pct),
                    simplify_tolerance_m=getattr(settings, "simplify_tolerance_m", None),
                    smooth_buffer_m=getattr(settings, "smooth_buffer_m", None),
                    smooth_iterations=int(getattr(settings, "smooth_iterations", 1) or 1),
                )
                pd_ = cleanup_polygons(pd_, aoi_poly, settings=cset, utm_crs=utm, grid_resolution_m=float(settings.grid_resolution_m), logger=logger) if pd_ is not None else pd_
                pp_ = cleanup_polygons(pp_, aoi_poly, settings=cset, utm_crs=utm, grid_resolution_m=float(settings.grid_resolution_m), logger=logger) if pp_ is not None else pp_
                pm_ = cleanup_polygons(pm_, aoi_poly, settings=cset, utm_crs=utm, grid_resolution_m=float(settings.grid_resolution_m), logger=logger) if pm_ is not None else pm_

            except Exception as e:
                logger.warn(f"Cleanup failed for generated polygons; continuing. Reason: {e}")

            # First-pass barrier correction (vertex snapping). Must NOT change K.
            try:
                pd_ = barrier_correct_polygons(pd_, streets_gdf=streets_gdf, barriers_gdf=barriers_gdf, aoi_poly=aoi_poly, logger=logger) if pd_ is not None else pd_
                pp_ = barrier_correct_polygons(pp_, streets_gdf=streets_gdf, barriers_gdf=barriers_gdf, aoi_poly=aoi_poly, logger=logger) if pp_ is not None else pp_
                pm_ = barrier_correct_polygons(pm_, streets_gdf=streets_gdf, barriers_gdf=barriers_gdf, aoi_poly=aoi_poly, logger=logger) if pm_ is not None else pm_

                # Post-barrier cleanup: fix slivers/validity WITHOUT merging polygons.
                cset_post = CleanupSettings(
                    mode=str(settings.cleanup_mode or "A&B"),
                    hole_fill_threshold_m2=float(settings.hole_fill_threshold_m2),
                    tiny_polygon_merge_pct=0.0,
                    simplify_tolerance_m=getattr(settings, "simplify_tolerance_m", None),
                    smooth_buffer_m=getattr(settings, "smooth_buffer_m", None),
                    smooth_iterations=int(getattr(settings, "smooth_iterations", 1) or 1),
                )
                pd_ = cleanup_polygons(pd_, aoi_poly, settings=cset_post, utm_crs=utm, grid_resolution_m=float(settings.grid_resolution_m), logger=logger) if pd_ is not None else pd_
                pp_ = cleanup_polygons(pp_, aoi_poly, settings=cset_post, utm_crs=utm, grid_resolution_m=float(settings.grid_resolution_m), logger=logger) if pp_ is not None else pp_
                pm_ = cleanup_polygons(pm_, aoi_poly, settings=cset_post, utm_crs=utm, grid_resolution_m=float(settings.grid_resolution_m), logger=logger) if pm_ is not None else pm_
            except Exception as e:
                logger.warn(f"Barrier correction failed; continuing without it. Reason: {e}")

            # Score
            set_step(13, "running")
            pd_s, md = _score_polygons(pd_, del_tf, settings.mode_delivery, "delivery", tf.id, tf.label, float(settings.service_time_delivery_min))
            pp_s, mp = _score_polygons(pp_, pup_tf, settings.mode_pickup, "pickup", tf.id, tf.label, float(settings.service_time_pickup_min))
            pm_s, mm = _score_polygons(pm_, mix_tf, settings.mode_mixed, "mixed", tf.id, tf.label, float(max(settings.service_time_delivery_min, settings.service_time_pickup_min)))
            set_step(13, "done")
            return sd, sp, smx, pd_s, pp_s, pm_s, md, mp, mm

        def _post_split_overloaded(
            seeds: gpd.GeoDataFrame,
            scored_polys: gpd.GeoDataFrame,
            points_ag: gpd.GeoDataFrame,
            mode: ModeSettings,
            polygon_set: str,
            service_time_min: float,
            points_ag_delivery: gpd.GeoDataFrame | None = None,
            points_ag_pickup: gpd.GeoDataFrame | None = None,
        ) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, pd.DataFrame]:
            """Hard-split overloaded territories that exceed the shift cap.

            Why: tuning K using p90 can still leave a few extreme outliers (very
            large demand pockets). This pass splits only the worst offenders by
            replacing the seed with multiple demand-weighted seeds inside the
            same geometry, then regenerating polygons.

            This is a pragmatic bridge until the full MegaCOG proto-polygon
            pipeline (Fix12 Phase3+) is in place.
            """
            if reshape_with_minihubs:
                return seeds, scored_polys, pd.DataFrame()
            if seeds is None or seeds.empty or scored_polys is None or scored_polys.empty:
                return seeds, scored_polys, pd.DataFrame()
            if points_ag is None or points_ag.empty:
                return seeds, scored_polys, pd.DataFrame()
            if "total_min" not in scored_polys.columns:
                return seeds, scored_polys, pd.DataFrame()

            # Preserve seed metadata (proto_id, hub_id, etc.) when generating new seeds.
            meta_cols = [c for c in seeds.columns if c not in ("seed_id", "geometry")]
            meta_by_seed: dict[str, dict] = {}
            try:
                for _i, _r in seeds.iterrows():
                    sid = str(_r.get("seed_id"))
                    meta_by_seed[sid] = {c: _r.get(c) for c in meta_cols}
            except Exception:
                meta_by_seed = {}

            # Identify offenders above the hard feasibility cap (shift budget).
            hard_cap = float(settings.shift_hours) * 60.0
            over = scored_polys.loc[scored_polys["total_min"] > hard_cap].copy()
            if over.empty:
                return seeds, scored_polys, pd.DataFrame()
            over = over.sort_values("total_min", ascending=False)
            # Default increased: we want to reliably eliminate any territory above the
            # 12h band, even when a few extreme outliers exist.
            max_fix = int(getattr(settings, "split_overloaded_max_territories", 20) or 20)
            over = over.head(max(1, max_fix))

            # Spatially join only once to get per-offender point subsets.
            try:
                j = gpd.sjoin(points_ag, over[["seed_id", "geometry"]], how="inner", predicate="within")
            except Exception:
                return seeds, scored_polys, pd.DataFrame()
            if j is None or len(j) == 0:
                return seeds, scored_polys, pd.DataFrame()

            # Next seed id (T#) generator.
            import re as _re
            existing_ids = [str(x) for x in list(seeds.get("seed_id", []))]
            nums = []
            for sid in existing_ids:
                m = _re.match(r"^T(\d+)$", str(sid))
                if m:
                    try:
                        nums.append(int(m.group(1)))
                    except Exception:
                        pass
            next_tid = (max(nums) + 1) if nums else (len(existing_ids) + 1)

            # Demand weights for splitting (always stops for stability).
            wcol = "stops" if ("stops" in j.columns) else ("pieces" if "pieces" in j.columns else None)
            if wcol:
                w_all = pd.to_numeric(j[wcol], errors="coerce").fillna(1.0).astype(float).clip(lower=1.0)
            else:
                w_all = pd.Series(1.0, index=j.index)

            # Prepare geometry/coords in meters for KMeans.
            try:
                jm = j.to_crs(3857)
                X_all = np.column_stack([jm.geometry.x.to_numpy(), jm.geometry.y.to_numpy()])
            except Exception:
                return seeds, scored_polys, pd.DataFrame()

            new_seed_rows = []
            remove_ids = set()
            added = 0
            max_added = int(getattr(settings, "split_overloaded_max_added_seeds", 120) or 120)

            # Only split actually-overloaded territories. (The previous behavior iterated all territories and
            # assigned a default "tot=hard_cap" when a match wasn't found, which caused massive over-splitting
            # into many low-utilization polygons while potentially skipping the true monster polygons once the
            # max_added limit was hit.)
            over_ids = set(over["seed_id"].astype(str).tolist())

            for sid, grp in jm.groupby("seed_id"):
                parent_proto_id = 0
                try:
                    sid = str(sid)
                    if sid not in over_ids:
                        continue

                    # Preserve the proto-region assignment so the split stays inside the proto-region.
                    if "proto_id" in seeds.columns:
                        try:
                            parent_proto_id = int(seeds.loc[seeds["seed_id"].astype(str) == sid, "proto_id"].iloc[0])
                        except Exception:
                            parent_proto_id = 0

                    # Find the polygon row for totals.
                    tot = float(over.loc[over["seed_id"].astype(str) == sid, "total_min"].iloc[0])
                except Exception:
                    tot = float(hard_cap)

                # How many parts? (>=2). Cap to avoid runaway.
                # Allow enough split parts to actually bring overloaded territories under the cap.
                # Limiting this too much leaves a few extremely overloaded "monster" polygons.
                max_parts = int(getattr(settings, "split_overloaded_max_parts", 48) or 48)
                max_parts = int(max(2, min(max_parts, 200)))
                # Aim to get below the hard feasibility cap (720m) with a small safety buffer.
                target = max(float(hard_cap) * 0.98, 1.0)
                k_parts = int(max(2, min(max_parts, math.ceil(tot / target))))
                if added + (k_parts - 1) > max_added:
                    break

                # Sample for runtime if huge.
                sub_idx = grp.index
                if len(sub_idx) > 15000:
                    ww = w_all.loc[sub_idx].to_numpy(dtype=float)
                    p = ww / max(float(ww.sum()), 1e-9)
                    choose_n = 15000
                    sub_idx = np.random.RandomState(42).choice(sub_idx.to_numpy(), size=choose_n, replace=False, p=p)
                pos = jm.index.get_indexer(sub_idx)
                pos = pos[pos >= 0]
                X = X_all[pos]
                ww = w_all.loc[sub_idx].to_numpy(dtype=float)
                # For stable seed placement, we always snap final centers to a demand point.
                # Keep a copy before any geometric augmentation.
                X_snap = np.array(X, copy=True)
                sub_idx_arr = np.asarray(sub_idx)
                # Candidates we can snap new seeds to (WGS84 geometries) – starts with demand points.
                geom_snap = list(j.loc[sub_idx_arr].geometry.values)
                n_aug_nodes = 0

                # If demand points are sparse relative to the requested number of split parts,
                # augment with (lightly-weighted) street-network nodes inside the territory.
                # This avoids a common failure mode where a highly-overloaded territory cannot be
                # split because it contains few distinct demand points.
                if len(X) < k_parts * 12 and node_x_3857 is not None and node_y_3857 is not None:
                    try:
                        from shapely.geometry import Point
                        from shapely.prepared import prep

                        poly_geom = over.loc[over["seed_id"].astype(str) == sid].geometry.iloc[0]
                        poly_wm = gpd.GeoSeries([poly_geom], crs=over.crs).to_crs(epsg=3857).iloc[0]
                        try:
                            poly_wm = poly_wm.buffer(0)
                        except Exception:
                            pass

                        if poly_wm is not None and (not poly_wm.is_empty):
                            minx, miny, maxx, maxy = poly_wm.bounds
                            m = (
                                (node_x_3857 >= minx) & (node_x_3857 <= maxx) &
                                (node_y_3857 >= miny) & (node_y_3857 <= maxy)
                            )
                            idx0 = np.where(m)[0]
                            if len(idx0) > 0:
                                need = int(max(0, k_parts * 12 - len(X)))
                                need = int(min(need, 1500))  # safety cap
                                if need > 0:
                                    rng = np.random.RandomState(42)
                                    take = rng.choice(idx0, size=need, replace=(len(idx0) < need))
                                    cand = np.vstack([node_x_3857[take], node_y_3857[take]]).T
                                    pp = prep(poly_wm)
                                    kept = []
                                    for xx, yy in cand:
                                        if pp.contains(Point(float(xx), float(yy))):
                                            kept.append((float(xx), float(yy)))
                                    if len(kept) > 0:
                                        geo = np.asarray(kept, dtype=float)
                                        X = np.vstack([X, geo])
                                        base_w = float(np.median(ww)) if len(ww) else 1.0
                                        base_w = max(1.0, base_w)
                                        ww = np.concatenate([ww, np.full(len(geo), base_w, dtype=float)])
                                        # Also allow snapping to these augmented nodes (prevents centers collapsing
                                        # back onto a tight demand cluster, which recreates a monster polygon).
                                        X_snap = np.vstack([X_snap, geo])
                                        try:
                                            tr_back = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)
                                            lons, lats = tr_back.transform(geo[:, 0].tolist(), geo[:, 1].tolist())
                                            geom_snap.extend([Point(lon, lat) for lon, lat in zip(lons, lats)])
                                            n_aug_nodes += len(geo)
                                        except Exception as _tr_e:
                                            logger.warn(f"Overload-split: couldn't transform augmented nodes back to WGS84: {_tr_e}")

                    except Exception:
                        pass

                # Ensure k_parts is feasible for the number of points.
                if len(X) < k_parts:
                    k_parts = int(max(2, min(k_parts, len(X))))

                # Cluster inside this territory.
                try:
                    km = KMeans(n_clusters=k_parts, n_init=10, random_state=42)
                    km.fit(X, sample_weight=ww)
                    centers = km.cluster_centers_
                except Exception:
                    continue

                # Snap to nearest observed demand point (for stable seed placement).
                # NOTE: we enforce uniqueness to avoid duplicate seed points which later
                # collapse to the same network node (a common cause of "monster" polygons).
                try:
                    n_neighbors = int(max(1, min(10, len(X_snap))))
                    nn = NearestNeighbors(n_neighbors=n_neighbors, algorithm="kd_tree")
                    nn.fit(X_snap)
                    _, idx = nn.kneighbors(centers)

                    used: set[int] = set()
                    chosen_rows = []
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
                        chosen_rows.append(chosen)
                    snapped_pts = [geom_snap[int(i)] for i in chosen_rows]
                    if n_aug_nodes:
                        n_from_nodes = sum(1 for i in chosen_rows if int(i) >= len(sub_idx_arr))
                        if (tot > hard_cap * 2) or (k_parts >= 4):
                            logger.info(
                                f"Overload-split detail seed={sid} tot={tot:.0f}m k_parts={k_parts} demand_pts={len(sub_idx_arr)} aug_nodes={n_aug_nodes} snapped_to_nodes={n_from_nodes}"
                            )
                except Exception:
                    # Fallback: use centers as WGS84 points.
                    gg = gpd.GeoDataFrame(geometry=[Point(float(x), float(y)) for x, y in centers], crs="EPSG:3857").to_crs("EPSG:4326")
                    snapped_pts = gg.geometry

                meta = meta_by_seed.get(str(sid), {})
                remove_ids.add(sid)
                for pt in list(snapped_pts)[:k_parts]:
                    row = {"seed_id": f"T{next_tid}", "geometry": pt, "proto_id": int(parent_proto_id)}
                    row.update(meta)
                    new_seed_rows.append(row)
                    next_tid += 1
                added += (k_parts - 1)

            if not new_seed_rows:
                return seeds, scored_polys, pd.DataFrame()

            seeds2 = seeds.copy()
            try:
                seeds2.attrs = dict(getattr(seeds, "attrs", {}) or {})
            except Exception:
                pass
            seeds2["seed_id"] = seeds2["seed_id"].astype(str)
            seeds2 = seeds2.loc[~seeds2["seed_id"].isin(remove_ids)].copy()
            seeds2 = pd.concat([seeds2, gpd.GeoDataFrame(new_seed_rows, geometry="geometry", crs="EPSG:4326")], ignore_index=True)
            seeds2 = gpd.GeoDataFrame(seeds2, geometry="geometry", crs="EPSG:4326")

            # Rebuild polygons + cleanup + rescore.
            poly2 = _make_polys(seeds2, clip_poly=aoi_poly)
            try:
                cset2 = CleanupSettings(
                    mode=str(settings.cleanup_mode or "A&B"),
                    hole_fill_threshold_m2=float(settings.hole_fill_threshold_m2),
                    tiny_polygon_merge_pct=float(settings.tiny_polygon_merge_pct),
                    simplify_tolerance_m=getattr(settings, "simplify_tolerance_m", None),
                    smooth_buffer_m=getattr(settings, "smooth_buffer_m", None),
                    smooth_iterations=int(getattr(settings, "smooth_iterations", 1) or 1),
                )
                poly2 = cleanup_polygons(poly2, aoi_poly, settings=cset2, utm_crs=utm, grid_resolution_m=float(settings.grid_resolution_m), logger=logger)
            except Exception as e:
                logger.warn(f"Cleanup failed after overload split ({polygon_set}|{tf.id}). Reason: {e}")

            poly2_s, met2 = _score_polygons(
                poly2,
                points_ag,
                mode,
                polygon_set,
                tf.id,
                tf.label,
                float(service_time_min),
                points_ag_delivery=points_ag_delivery,
                points_ag_pickup=points_ag_pickup,
            )

            logger.info(
                f"Overload-split pass ({polygon_set}|{tf.id}): seeds {len(seeds)}->{len(seeds2)} (removed {len(remove_ids)}, added {len(new_seed_rows)})"
            )
            return seeds2, poly2_s, met2

        # Per requirements: disable K tuning loops and overload split passes entirely.
        max_attempts = 1
        seeds_del = seeds_pup = seeds_mix = None
        poly_del_s = poly_pup_s = poly_mix_s = None
        met_del = met_pup = met_mix = pd.DataFrame()

        for _attempt in range(max_attempts):
            _check_cancel()
            seeds_del, seeds_pup, seeds_mix, poly_del_s, poly_pup_s, poly_mix_s, met_del, met_pup, met_mix = _build_clean_score(k_del, k_pup, k_mix)

            # No tuning / splitting passes
            break

        set_step(14, "running")
        # Benchmark polygons (original + optimized) — scored per timeframe (clickable popups)
        bench_geo_original = None
        bench_geo_optimized = None
        bench_scored_original = None
        bench_scored_optimized = None
        bench_met_original = pd.DataFrame()
        bench_met_optimized = pd.DataFrame()

        # apply the same cleanup mode to ALL polygon sets (including benchmarks)
        bench_cleanup = CleanupSettings(
            mode=str(settings.cleanup_mode or "A&B"),
            hole_fill_threshold_m2=float(getattr(settings, "benchmark_hole_fill_threshold_m2", settings.hole_fill_threshold_m2)),
            tiny_polygon_merge_pct=float(getattr(settings, "benchmark_merge_pct", settings.tiny_polygon_merge_pct)),
            simplify_tolerance_m=getattr(settings, "simplify_tolerance_m", None),
            smooth_buffer_m=getattr(settings, "smooth_buffer_m", None),
            smooth_iterations=int(getattr(settings, "smooth_iterations", 1) or 1),
        )

        if benchmark_gdf is not None and len(benchmark_gdf):
            try:
                bench0 = benchmark_gdf.copy()
                bench0["seed_id"] = bench0["polygon_id"].astype(str)
                bench0 = cleanup_polygons(
                    bench0[["seed_id", "geometry"]].copy(),
                    aoi_poly=aoi_poly,
                    id_col="seed_id",
                    settings=bench_cleanup,
                    utm_crs=utm,
                    grid_resolution_m=float(settings.grid_resolution_m),
                    logger=logger,
                )

                bench_scored_original, bench_met_original = _score_polygons(
                    bench0,
                    mix_tf,
                    settings.mode_mixed,
                    "benchmark_original",
                    tf.id,
                    tf.label,
                    float(max(settings.service_time_delivery_min, settings.service_time_pickup_min)),
                )

                # Leakage (pieces/stops/both)
                leak_mode = str(getattr(settings, "leakage_mode", "pieces") or "pieces").lower()
                if leak_mode in ("pieces", "both"):
                    lm = _compute_benchmark_leakage(bench0, mix_tf, value_col="pieces")
                    bench_scored_original["avg_route_leakage_pct_pieces"] = bench_scored_original["seed_id"].astype(str).map(lm).fillna(0.0)
                    if isinstance(bench_met_original, pd.DataFrame) and not bench_met_original.empty:
                        bench_met_original["avg_route_leakage_pct_pieces"] = bench_met_original["seed_id"].astype(str).map(lm).fillna(0.0)
                if leak_mode in ("stops", "both"):
                    lm = _compute_benchmark_leakage(bench0, mix_tf, value_col="stops")
                    bench_scored_original["avg_route_leakage_pct_stops"] = bench_scored_original["seed_id"].astype(str).map(lm).fillna(0.0)
                    if isinstance(bench_met_original, pd.DataFrame) and not bench_met_original.empty:
                        bench_met_original["avg_route_leakage_pct_stops"] = bench_met_original["seed_id"].astype(str).map(lm).fillna(0.0)
                # preferred leakage field
                if leak_mode == "stops":
                    bench_scored_original["avg_route_leakage_pct"] = bench_scored_original.get("avg_route_leakage_pct_stops", 0.0)
                    if isinstance(bench_met_original, pd.DataFrame) and not bench_met_original.empty:
                        bench_met_original["avg_route_leakage_pct"] = bench_met_original.get("avg_route_leakage_pct_stops", 0.0)
                else:
                    bench_scored_original["avg_route_leakage_pct"] = bench_scored_original.get("avg_route_leakage_pct_pieces", 0.0)
                    if isinstance(bench_met_original, pd.DataFrame) and not bench_met_original.empty:
                        bench_met_original["avg_route_leakage_pct"] = bench_met_original.get("avg_route_leakage_pct_pieces", 0.0)

                bench_scored_original = add_colors(bench_scored_original)
                bench_geo_original = json.loads(bench_scored_original.to_json())
            except Exception as e:
                logger.warn(f"Benchmark original scoring failed for {tf.label}; continuing. Reason: {e}")

        if benchmark_opt_gdf is not None and len(benchmark_opt_gdf):
            try:
                bench1 = benchmark_opt_gdf.copy()
                if "seed_id" not in bench1.columns:
                    bench1["seed_id"] = bench1.get("polygon_id", bench1.index.astype(str)).astype(str)
                bench1 = cleanup_polygons(
                    bench1[["seed_id", "geometry"]].copy(),
                    aoi_poly=aoi_poly,
                    id_col="seed_id",
                    settings=bench_cleanup,
                    utm_crs=utm,
                    grid_resolution_m=float(settings.grid_resolution_m),
                    logger=logger,
                )

                bench_scored_optimized, bench_met_optimized = _score_polygons(
                    bench1,
                    mix_tf,
                    settings.mode_mixed,
                    "benchmark_optimized",
                    tf.id,
                    tf.label,
                    float(max(settings.service_time_delivery_min, settings.service_time_pickup_min)),
                )

                leak_mode = str(getattr(settings, "leakage_mode", "pieces") or "pieces").lower()
                if leak_mode in ("pieces", "both"):
                    lm = _compute_benchmark_leakage(bench1, mix_tf, value_col="pieces")
                    bench_scored_optimized["avg_route_leakage_pct_pieces"] = bench_scored_optimized["seed_id"].astype(str).map(lm).fillna(0.0)
                    if isinstance(bench_met_optimized, pd.DataFrame) and not bench_met_optimized.empty:
                        bench_met_optimized["avg_route_leakage_pct_pieces"] = bench_met_optimized["seed_id"].astype(str).map(lm).fillna(0.0)
                if leak_mode in ("stops", "both"):
                    lm = _compute_benchmark_leakage(bench1, mix_tf, value_col="stops")
                    bench_scored_optimized["avg_route_leakage_pct_stops"] = bench_scored_optimized["seed_id"].astype(str).map(lm).fillna(0.0)
                    if isinstance(bench_met_optimized, pd.DataFrame) and not bench_met_optimized.empty:
                        bench_met_optimized["avg_route_leakage_pct_stops"] = bench_met_optimized["seed_id"].astype(str).map(lm).fillna(0.0)
                if leak_mode == "stops":
                    bench_scored_optimized["avg_route_leakage_pct"] = bench_scored_optimized.get("avg_route_leakage_pct_stops", 0.0)
                    if isinstance(bench_met_optimized, pd.DataFrame) and not bench_met_optimized.empty:
                        bench_met_optimized["avg_route_leakage_pct"] = bench_met_optimized.get("avg_route_leakage_pct_stops", 0.0)
                else:
                    bench_scored_optimized["avg_route_leakage_pct"] = bench_scored_optimized.get("avg_route_leakage_pct_pieces", 0.0)
                    if isinstance(bench_met_optimized, pd.DataFrame) and not bench_met_optimized.empty:
                        bench_met_optimized["avg_route_leakage_pct"] = bench_met_optimized.get("avg_route_leakage_pct_pieces", 0.0)

                bench_scored_optimized = add_colors(bench_scored_optimized)
                bench_geo_optimized = json.loads(bench_scored_optimized.to_json())
            except Exception as e:
                logger.warn(f"Benchmark optimized scoring failed for {tf.label}; continuing. Reason: {e}")


        set_step(14, "done")
        # Export per timeframe
        tf_dir = out_tf / tf.id

        # Step 6: Operational metrics (Route Planner-ready)
        op_del = op_pup = op_mix = None
        op_bench_orig = op_bench_opt = None
        try:
            tail_q = float(getattr(settings, 'operational_metrics_tail_trim_q', 0.85) or 0.85)
            max_service = float(getattr(settings, 'operational_metrics_service_cap_min', 30.0) or 30.0)
            max_legs_ops = int(getattr(settings, 'operational_metrics_max_legs', 30000) or 30000)

            def _sm_for(scen: str) -> SpeedModel:
                if scope == 'per_scenario':
                    return speed_models.get(scen) or speed_models.get('mixed') or speed_models.get('delivery') or speed_models.get('pickup') or next(iter(speed_models.values()))
                return speed_models.get('overall') or next(iter(speed_models.values()))

            def _legs_for(scen: str) -> pd.DataFrame:
                if scope == 'per_scenario':
                    return legs_by_key.get(scen, pd.DataFrame())
                return legs_by_key.get('overall', pd.DataFrame())

            legs_del_ops = _legs_for('delivery')
            legs_pup_ops = _legs_for('pickup')
            legs_mix_ops = _legs_for('mixed') if scope == 'per_scenario' else legs_by_key.get('overall', pd.DataFrame())

            legs_del_tf = tf.filter_df(legs_del_ops) if legs_del_ops is not None else legs_del_ops
            legs_pup_tf = tf.filter_df(legs_pup_ops) if legs_pup_ops is not None else legs_pup_ops
            legs_mix_tf = tf.filter_df(legs_mix_ops) if legs_mix_ops is not None else legs_mix_ops

            op_del = build_operational_metrics_table(
                polygon_set='delivery',
                timeframe=tf,
                polygons=poly_del_s,
                polygon_metrics=met_del,
                legs_primary=legs_del_tf,
                speed_model=_sm_for('delivery'),
                tail_trim_q=tail_q,
                max_service_min=max_service,
                max_legs=max_legs_ops,
            )
            op_pup = build_operational_metrics_table(
                polygon_set='pickup',
                timeframe=tf,
                polygons=poly_pup_s,
                polygon_metrics=met_pup,
                legs_primary=legs_pup_tf,
                speed_model=_sm_for('pickup'),
                tail_trim_q=tail_q,
                max_service_min=max_service,
                max_legs=max_legs_ops,
                pickup_tail_only=True,
            )
            op_mix = build_operational_metrics_table(
                polygon_set='mixed',
                timeframe=tf,
                polygons=poly_mix_s,
                polygon_metrics=met_mix,
                legs_primary=legs_del_tf,
                speed_model=_sm_for('mixed'),
                tail_trim_q=tail_q,
                max_service_min=max_service,
                max_legs=max_legs_ops,
                legs_secondary=legs_pup_tf,
                speed_model_secondary=_sm_for('pickup'),
            )

            if bench_scored_original is not None and len(bench_scored_original) and isinstance(bench_met_original, pd.DataFrame):
                op_bench_orig = build_operational_metrics_table(
                    polygon_set='benchmark_original',
                    timeframe=tf,
                    polygons=bench_scored_original,
                    polygon_metrics=bench_met_original,
                    legs_primary=legs_del_tf,
                    speed_model=_sm_for('mixed'),
                    tail_trim_q=tail_q,
                    max_service_min=max_service,
                    max_legs=max_legs_ops,
                    legs_secondary=legs_pup_tf,
                    speed_model_secondary=_sm_for('pickup'),
                )
            if bench_scored_optimized is not None and len(bench_scored_optimized) and isinstance(bench_met_optimized, pd.DataFrame):
                op_bench_opt = build_operational_metrics_table(
                    polygon_set='benchmark_optimized',
                    timeframe=tf,
                    polygons=bench_scored_optimized,
                    polygon_metrics=bench_met_optimized,
                    legs_primary=legs_del_tf,
                    speed_model=_sm_for('mixed'),
                    tail_trim_q=tail_q,
                    max_service_min=max_service,
                    max_legs=max_legs_ops,
                    legs_secondary=legs_pup_tf,
                    speed_model_secondary=_sm_for('pickup'),
                )

            poly_del_s = merge_operational_metrics_into_polys(poly_del_s, op_del) if op_del is not None else poly_del_s
            poly_pup_s = merge_operational_metrics_into_polys(poly_pup_s, op_pup) if op_pup is not None else poly_pup_s
            poly_mix_s = merge_operational_metrics_into_polys(poly_mix_s, op_mix) if op_mix is not None else poly_mix_s
            if bench_scored_original is not None and op_bench_orig is not None:
                bench_scored_original = merge_operational_metrics_into_polys(bench_scored_original, op_bench_orig)
            if bench_scored_optimized is not None and op_bench_opt is not None:
                bench_scored_optimized = merge_operational_metrics_into_polys(bench_scored_optimized, op_bench_opt)

            for _df in (op_del, op_pup, op_mix, op_bench_orig, op_bench_opt):
                if isinstance(_df, pd.DataFrame) and len(_df):
                    operational_metrics_all.append(_df)
        except Exception as e:
            logger.warn(f'Operational metrics failed for {tf.label}; continuing. Reason: {e}')
        if export_geo:
            (tf_dir / "geojson").mkdir(parents=True, exist_ok=True)
            poly_del_s.to_file(tf_dir / "geojson" / "polygons_delivery.geojson", driver="GeoJSON")
            poly_pup_s.to_file(tf_dir / "geojson" / "polygons_pickup.geojson", driver="GeoJSON")
            poly_mix_s.to_file(tf_dir / "geojson" / "polygons_mixed.geojson", driver="GeoJSON")
            if bench_scored_original is not None and len(bench_scored_original):
                bench_scored_original.to_file(tf_dir / "geojson" / "benchmark_original.geojson", driver="GeoJSON")
            if bench_scored_optimized is not None and len(bench_scored_optimized):
                bench_scored_optimized.to_file(tf_dir / "geojson" / "benchmark_optimized.geojson", driver="GeoJSON")
            if seeds_del is not None and len(seeds_del):
                seeds_del.to_file(tf_dir / "geojson" / "megacogs_delivery.geojson", driver="GeoJSON")
            if seeds_pup is not None and len(seeds_pup):
                seeds_pup.to_file(tf_dir / "geojson" / "megacogs_pickup.geojson", driver="GeoJSON")
            if seeds_mix is not None and len(seeds_mix):
                seeds_mix.to_file(tf_dir / "geojson" / "megacogs_mixed.geojson", driver="GeoJSON")
        if export_tables:
            (tf_dir / "tables").mkdir(parents=True, exist_ok=True)
            if isinstance(bench_met_original, pd.DataFrame) and not bench_met_original.empty:
                bench_met_original.to_csv(tf_dir / "tables" / "benchmark_metrics_original.csv", index=False)
            if isinstance(bench_met_optimized, pd.DataFrame) and not bench_met_optimized.empty:
                bench_met_optimized.to_csv(tf_dir / "tables" / "benchmark_metrics_optimized.csv", index=False)
            if isinstance(met_del, pd.DataFrame) and not met_del.empty:
                met_del.to_csv(tf_dir / "tables" / "polygon_metrics_delivery.csv", index=False)
            if isinstance(met_pup, pd.DataFrame) and not met_pup.empty:
                met_pup.to_csv(tf_dir / "tables" / "polygon_metrics_pickup.csv", index=False)
            if isinstance(met_mix, pd.DataFrame) and not met_mix.empty:
                met_mix.to_csv(tf_dir / "tables" / "polygon_metrics_mixed.csv", index=False)
            if isinstance(op_del, pd.DataFrame) and not op_del.empty:
                op_del.to_csv(tf_dir / "tables" / "operational_metrics_delivery.csv", index=False)
            if isinstance(op_pup, pd.DataFrame) and not op_pup.empty:
                op_pup.to_csv(tf_dir / "tables" / "operational_metrics_pickup.csv", index=False)
            if isinstance(op_mix, pd.DataFrame) and not op_mix.empty:
                op_mix.to_csv(tf_dir / "tables" / "operational_metrics_mixed.csv", index=False)
            if isinstance(op_bench_orig, pd.DataFrame) and not op_bench_orig.empty:
                op_bench_orig.to_csv(tf_dir / "tables" / "operational_metrics_benchmark_original.csv", index=False)
            if isinstance(op_bench_opt, pd.DataFrame) and not op_bench_opt.empty:
                op_bench_opt.to_csv(tf_dir / "tables" / "operational_metrics_benchmark_optimized.csv", index=False)

            # Step 7: Route Planner base (hub selection + workload budget base)
            planner_recs_ui = {}  # Step 10: UI overlay actions (transfer lines / add-route icons)
            try:
                if bool(getattr(settings, 'export_planner_base', True)):
                    shift_min = float(getattr(settings, 'planner_shift_minutes', float(settings.shift_hours) * 60.0) or (float(settings.shift_hours) * 60.0))
                    stem_cap_pct = float(getattr(settings, 'planner_stem_cap_pct', 0.125) or 0.125)
                    return_cap_pct = float(getattr(settings, 'planner_return_cap_pct', 0.125) or 0.125)
                    overhead_pct = float(getattr(settings, 'planner_overhead_pct', 0.05) or 0.05)

                    hubs = build_hub_candidates(
                        main_hub=(float(settings.main_hub_lat), float(settings.main_hub_lon)),
                        additional_hubs=list(extra_hubs) if extra_hubs else [],
                        user_minihubs=list(user_minihubs) if user_minihubs else [],
                        config_hubs=list(config_hubs) if config_hubs else [],
                    )

                    def _planner_sm(scen: str) -> SpeedModel:
                        # Robust speed-model selection: prefer the same model used by Step 06,
                        # but fall back safely if Step 06 failed.
                        try:
                            return _sm_for(scen)  # type: ignore[name-defined]
                        except Exception:
                            try:
                                return speed_models.get(scen) or speed_models.get('overall') or sm
                            except Exception:
                                return sm

                    def _pb(polys_gdf, op_df, scen: str, pset: str):
                        if polys_gdf is None or len(polys_gdf) == 0:
                            return None
                        return compute_planner_base(
                            polygons=polys_gdf,
                            op_metrics=op_df,
                            hubs=hubs,
                            G=G,
                            speed_model=_planner_sm(scen),
                            shift_minutes=shift_min,
                            stem_cap_pct=stem_cap_pct,
                            return_cap_pct=return_cap_pct,
                            overhead_pct=overhead_pct,
                            departure_hour=int(getattr(settings, 'hub_departure_hour', 7) or 7),
                            polygon_set=pset,
                            timeframe_id=tf.id,
                            timeframe_label=tf.label,
                            logger=logger,
                        )

                    pb_del = _pb(poly_del_s, op_del, 'delivery', 'delivery')
                    pb_pup = _pb(poly_pup_s, op_pup, 'pickup', 'pickup')
                    pb_mix = _pb(poly_mix_s, op_mix, 'mixed', 'mixed')
                    pb_b0 = _pb(bench_scored_original, op_bench_orig, 'mixed', 'benchmark_original')
                    pb_b1 = _pb(bench_scored_optimized, op_bench_opt, 'mixed', 'benchmark_optimized')

                    if isinstance(pb_del, pd.DataFrame) and len(pb_del):
                        pb_del.to_csv(tf_dir / 'tables' / 'planner_base_delivery.csv', index=False)
                        planner_base_all.append(pb_del)
                    if isinstance(pb_pup, pd.DataFrame) and len(pb_pup):
                        pb_pup.to_csv(tf_dir / 'tables' / 'planner_base_pickup.csv', index=False)
                        planner_base_all.append(pb_pup)
                    if isinstance(pb_mix, pd.DataFrame) and len(pb_mix):
                        pb_mix.to_csv(tf_dir / 'tables' / 'planner_base_mixed.csv', index=False)
                        planner_base_all.append(pb_mix)
                    if isinstance(pb_b0, pd.DataFrame) and len(pb_b0):
                        pb_b0.to_csv(tf_dir / 'tables' / 'planner_base_benchmark_original.csv', index=False)
                        planner_base_all.append(pb_b0)
                    if isinstance(pb_b1, pd.DataFrame) and len(pb_b1):
                        pb_b1.to_csv(tf_dir / 'tables' / 'planner_base_benchmark_optimized.csv', index=False)
                        planner_base_all.append(pb_b1)


                    # Step 8: Route Planner load (work content minutes)
                    try:
                        if bool(getattr(settings, 'export_planner_load', True)):
                            def _pl(pb_df, met_df, pset: str, out_name: str):
                                if not isinstance(pb_df, pd.DataFrame) or len(pb_df) == 0:
                                    return None
                                load_df = compute_workload_load(
                                    planner_base=pb_df,
                                    polygon_metrics=met_df,
                                    polygon_set=pset,
                                    timeframe_id=tf.id,
                                    timeframe_label=tf.label,
                                    settings=settings,
                                    logger=logger,
                                )
                                if isinstance(load_df, pd.DataFrame) and len(load_df):
                                    if export_tables:
                                        try:
                                            (tf_dir / 'tables').mkdir(exist_ok=True, parents=True)
                                            load_df.to_csv(tf_dir / 'tables' / out_name, index=False)
                                        except Exception:
                                            pass
                                    planner_load_all.append(load_df)
                                return load_df

                            ld_del = _pl(pb_del, met_del, 'delivery', 'planner_load_delivery.csv')
                            ld_pup = _pl(pb_pup, met_pup, 'pickup', 'planner_load_pickup.csv')
                            ld_mix = _pl(pb_mix, met_mix, 'mixed', 'planner_load_mixed.csv')
                            ld_b0 = _pl(pb_b0, bench_met_original, 'benchmark_original', 'planner_load_benchmark_original.csv')
                            ld_b1 = _pl(pb_b1, bench_met_optimized, 'benchmark_optimized', 'planner_load_benchmark_optimized.csv')

                            # Step 10: merge planner-load fields into polygon properties for the HTML map
                            try:
                                if isinstance(ld_del, pd.DataFrame) and len(ld_del) and poly_del_s is not None and len(poly_del_s):
                                    poly_del_s = merge_planner_load_into_polys(poly_del_s, ld_del)
                                if isinstance(ld_pup, pd.DataFrame) and len(ld_pup) and poly_pup_s is not None and len(poly_pup_s):
                                    poly_pup_s = merge_planner_load_into_polys(poly_pup_s, ld_pup)
                                if isinstance(ld_mix, pd.DataFrame) and len(ld_mix) and poly_mix_s is not None and len(poly_mix_s):
                                    poly_mix_s = merge_planner_load_into_polys(poly_mix_s, ld_mix)
                                if isinstance(ld_b0, pd.DataFrame) and len(ld_b0) and bench_scored_original is not None and len(bench_scored_original):
                                    bench_scored_original = merge_planner_load_into_polys(bench_scored_original, ld_b0)
                                if isinstance(ld_b1, pd.DataFrame) and len(ld_b1) and bench_scored_optimized is not None and len(bench_scored_optimized):
                                    bench_scored_optimized = merge_planner_load_into_polys(bench_scored_optimized, ld_b1)
                            except Exception as _me:
                                logger.warn(f"Could not merge planner load into polygons for UI; continuing. Reason: {_me}")


                            # Step 9: balancing recommendations (per timeframe)
                            try:
                                if bool(getattr(settings, 'export_planner_balance', True)):
                                    def _bal(load_df, polys_gdf, pset: str, rec_name: str, sum_name: str):
                                        if not isinstance(load_df, pd.DataFrame) or len(load_df) == 0:
                                            return
                                        recs_df, sum_df = compute_balance_recommendations(
                                            planner_load=load_df,
                                            polygons=polys_gdf,
                                            polygon_set=pset,
                                            timeframe_id=tf.id,
                                            timeframe_label=tf.label,
                                            settings=settings,
                                            logger=logger,
                                        )
                                        if isinstance(recs_df, pd.DataFrame) and len(recs_df):
                                            try:
                                                (tf_dir / 'tables').mkdir(exist_ok=True, parents=True)
                                                recs_df.to_csv(tf_dir / 'tables' / rec_name, index=False)
                                            except Exception:
                                                pass
                                            planner_recs_all.append(recs_df)
                                        if isinstance(sum_df, pd.DataFrame) and len(sum_df):
                                            try:
                                                (tf_dir / 'tables').mkdir(exist_ok=True, parents=True)
                                                sum_df.to_csv(tf_dir / 'tables' / sum_name, index=False)
                                            except Exception:
                                                pass
                                            planner_balance_all.append(sum_df)

                                    def _bal(load_df, polys_gdf, pset: str, rec_name: str, sum_name: str):
                                        if not isinstance(load_df, pd.DataFrame) or len(load_df) == 0 or polys_gdf is None or len(polys_gdf) == 0:
                                            return polys_gdf
                                        recs_df, sum_df = compute_balance_recommendations(
                                            planner_load=load_df,
                                            polygons=polys_gdf,
                                            polygon_set=pset,
                                            timeframe_id=tf.id,
                                            timeframe_label=tf.label,
                                            settings=settings,
                                            logger=logger,
                                        )
                                        # Save tables (optional)
                                        if isinstance(recs_df, pd.DataFrame) and len(recs_df):
                                            try:
                                                (tf_dir / 'tables').mkdir(exist_ok=True, parents=True)
                                                recs_df.to_csv(tf_dir / 'tables' / rec_name, index=False)
                                            except Exception:
                                                pass
                                            planner_recs_all.append(recs_df)
                                            # UI overlay: keep only what map needs
                                            try:
                                                ui_recs = recs_df.copy()
                                                ui_recs = ui_recs[ui_recs['action'].isin(['TRANSFER_TO_NEIGHBOR','ADD_ROUTE'])] if 'action' in ui_recs.columns else ui_recs
                                                planner_recs_ui[str(pset)] = ui_recs.to_dict('records')
                                            except Exception:
                                                planner_recs_ui[str(pset)] = []
                                        else:
                                            planner_recs_ui[str(pset)] = []
                                        if isinstance(sum_df, pd.DataFrame) and len(sum_df):
                                            try:
                                                (tf_dir / 'tables').mkdir(exist_ok=True, parents=True)
                                                sum_df.to_csv(tf_dir / 'tables' / sum_name, index=False)
                                            except Exception:
                                                pass
                                            planner_balance_all.append(sum_df)
                                            try:
                                                polys_gdf = merge_planner_balance_into_polys(polys_gdf, sum_df)
                                            except Exception:
                                                pass
                                        return polys_gdf

                                    poly_del_s = _bal(ld_del, poly_del_s, 'delivery', 'planner_recommendations_delivery.csv', 'planner_balance_summary_delivery.csv')
                                    poly_pup_s = _bal(ld_pup, poly_pup_s, 'pickup', 'planner_recommendations_pickup.csv', 'planner_balance_summary_pickup.csv')
                                    poly_mix_s = _bal(ld_mix, poly_mix_s, 'mixed', 'planner_recommendations_mixed.csv', 'planner_balance_summary_mixed.csv')
                                    bench_scored_original = _bal(ld_b0, bench_scored_original, 'benchmark_original', 'planner_recommendations_benchmark_original.csv', 'planner_balance_summary_benchmark_original.csv')
                                    bench_scored_optimized = _bal(ld_b1, bench_scored_optimized, 'benchmark_optimized', 'planner_recommendations_benchmark_optimized.csv', 'planner_balance_summary_benchmark_optimized.csv')
                            except Exception as _be:
                                logger.warn(f"Planner balance generation failed for {tf.label}; continuing. Reason: {_be}")
                    except Exception as _ple:
                        logger.warn(f"Planner load generation failed for {tf.label}; continuing. Reason: {_ple}")

            except Exception as _pe:
                logger.warn(f"Planner base generation failed for {tf.label}; continuing. Reason: {_pe}")

        # If CSV tables export is disabled, we still need the combined planner_base
        # for downstream modules (Route Planner). Generate it without writing per-TF tables.
        if not export_tables:
            try:
                if bool(getattr(settings, 'export_planner_base', True)):
                    shift_min = float(getattr(settings, 'planner_shift_minutes', float(settings.shift_hours) * 60.0) or (float(settings.shift_hours) * 60.0))
                    stem_cap_pct = float(getattr(settings, 'planner_stem_cap_pct', 0.125) or 0.125)
                    return_cap_pct = float(getattr(settings, 'planner_return_cap_pct', 0.125) or 0.125)
                    overhead_pct = float(getattr(settings, 'planner_overhead_pct', 0.05) or 0.05)

                    hubs = build_hub_candidates(
                        main_hub=(float(settings.main_hub_lat), float(settings.main_hub_lon)),
                        additional_hubs=list(extra_hubs) if extra_hubs else [],
                        user_minihubs=list(user_minihubs) if user_minihubs else [],
                        config_hubs=list(config_hubs) if config_hubs else [],
                    )

                    def _planner_sm(scen: str) -> SpeedModel:
                        # Robust speed-model selection: prefer the same model used by Step 06,
                        # but fall back safely if Step 06 failed.
                        try:
                            return _sm_for(scen)  # type: ignore[name-defined]
                        except Exception:
                            try:
                                return speed_models.get(scen) or speed_models.get('overall') or sm
                            except Exception:
                                return sm

                    def _pb(polys_gdf, op_df, scen: str, pset: str):
                        if polys_gdf is None or len(polys_gdf) == 0:
                            return None
                        return compute_planner_base(
                            polygons=polys_gdf,
                            op_metrics=op_df,
                            hubs=hubs,
                            G=G,
                            speed_model=_planner_sm(scen),
                            shift_minutes=shift_min,
                            stem_cap_pct=stem_cap_pct,
                            return_cap_pct=return_cap_pct,
                            overhead_pct=overhead_pct,
                            departure_hour=int(getattr(settings, 'hub_departure_hour', 7) or 7),
                            polygon_set=pset,
                            timeframe_id=tf.id,
                            timeframe_label=tf.label,
                            logger=logger,
                        )

                    pb_del = _pb(poly_del_s, op_del, 'delivery', 'delivery')
                    pb_pup = _pb(poly_pup_s, op_pup, 'pickup', 'pickup')
                    pb_mix = _pb(poly_mix_s, op_mix, 'mixed', 'mixed')
                    pb_b0 = _pb(bench_scored_original, op_bench_orig, 'mixed', 'benchmark_original')
                    pb_b1 = _pb(bench_scored_optimized, op_bench_opt, 'mixed', 'benchmark_optimized')

                    for df in (pb_del, pb_pup, pb_mix, pb_b0, pb_b1):
                        if isinstance(df, pd.DataFrame) and len(df):
                            planner_base_all.append(df)

                    # Step 8: Route Planner load (work content minutes)
                    try:
                        if bool(getattr(settings, 'export_planner_load', True)):
                            def _pl(pb_df, met_df, pset: str):
                                if not isinstance(pb_df, pd.DataFrame) or len(pb_df) == 0:
                                    return None
                                load_df = compute_workload_load(
                                    planner_base=pb_df,
                                    polygon_metrics=met_df,
                                    polygon_set=pset,
                                    timeframe_id=tf.id,
                                    timeframe_label=tf.label,
                                    settings=settings,
                                    logger=logger,
                                )
                                if isinstance(load_df, pd.DataFrame) and len(load_df):
                                    planner_load_all.append(load_df)
                                return load_df

                            ld_del = _pl(pb_del, met_del, 'delivery')
                            ld_pup = _pl(pb_pup, met_pup, 'pickup')
                            ld_mix = _pl(pb_mix, met_mix, 'mixed')
                            ld_b0 = _pl(pb_b0, bench_met_original, 'benchmark_original')
                            ld_b1 = _pl(pb_b1, bench_met_optimized, 'benchmark_optimized')

                            # Step 9: balancing recommendations (no per-TF table export)
                            try:
                                if bool(getattr(settings, 'export_planner_balance', True)):
                                    def _bal(load_df, polys_gdf, pset: str):
                                        if not isinstance(load_df, pd.DataFrame) or len(load_df) == 0:
                                            return
                                        recs_df, sum_df = compute_balance_recommendations(
                                            planner_load=load_df,
                                            polygons=polys_gdf,
                                            polygon_set=pset,
                                            timeframe_id=tf.id,
                                            timeframe_label=tf.label,
                                            settings=settings,
                                            logger=logger,
                                        )
                                        if isinstance(recs_df, pd.DataFrame) and len(recs_df):
                                            planner_recs_all.append(recs_df)
                                        if isinstance(sum_df, pd.DataFrame) and len(sum_df):
                                            planner_balance_all.append(sum_df)

                                    poly_del_s = _bal(ld_del, poly_del_s, 'delivery')
                                    poly_pup_s = _bal(ld_pup, poly_pup_s, 'pickup')
                                    poly_mix_s = _bal(ld_mix, poly_mix_s, 'mixed')
                                    bench_scored_original = _bal(ld_b0, bench_scored_original, 'benchmark_original')
                                    bench_scored_optimized = _bal(ld_b1, bench_scored_optimized, 'benchmark_optimized')
                            except Exception as _be:
                                logger.warn(f"Planner balance generation failed for {tf.label}; continuing. Reason: {_be}")
                    except Exception as _ple:
                        logger.warn(f"Planner load generation failed for {tf.label}; continuing. Reason: {_ple}")

            except Exception as _pe:
                logger.warn(f"Planner base generation failed for {tf.label}; continuing. Reason: {_pe}")

        # point-to-polygon map append (aggregated visits)
        _append_point_map(del_tf, poly_del_s, "delivery", tf.label)
        _append_point_map(pup_tf, poly_pup_s, "pickup", tf.label)
        _append_point_map(mix_tf, poly_mix_s, "mixed", tf.label)

        # Frame data for HTML
        aoi_geo = json.loads(aoi_gdf.to_json())
        hubs_rows = []
        hubs_rows.append({"name": "Main Hub", "kind": "main", "capacity": 0.0, "lat": float(settings.main_hub_lat), "lon": float(settings.main_hub_lon)})
        for i,(lat,lon,cap) in enumerate(user_minihubs):
            hubs_rows.append({"name": f"User Minihub {i+1}", "kind":"user", "capacity": float(cap), "lat": float(lat), "lon": float(lon)})
        # Suggested minihubs (per scenario)
        for scenario_key, shubs in (suggested_hubs_by_scenario or {}).items():
            for i,(lat,lon,cap) in enumerate(shubs):
                scen = str(scenario_key)
                hubs_rows.append({"name": f"Suggested Minihub ({scen}) {i+1}", "kind":"suggested", "scenario": scen, "capacity": float(cap), "lat": float(lat), "lon": float(lon)})
        for i,(lat,lon) in enumerate(extra_hubs):
            hubs_rows.append({"name": f"Extra Hub {i+1}", "kind":"additional", "capacity": 0.0, "lat": float(lat), "lon": float(lon)})

        hubs_gdf = gpd.GeoDataFrame(hubs_rows, geometry=gpd.points_from_xy([r["lon"] for r in hubs_rows], [r["lat"] for r in hubs_rows]), crs="EPSG:4326")
        hubs_geo = json.loads(hubs_gdf.to_json())


        # Step 11: Priority markers (SA/A) per timeframe (scenario-aware)
        priority_markers = []
        try:
            if isinstance(priority_points, pd.DataFrame) and len(priority_points):
                priority_markers = build_priority_markers_for_timeframe(
                    priority_points=priority_points,
                    polygons_by_scenario={
                        'delivery': poly_del_s,
                        'pickup': poly_pup_s,
                        'mixed': poly_mix_s,
                    },
                    settings=settings,
                )
        except Exception as _pme:
            logger.warn(f'Priority marker build failed for {tf.label}; continuing. Reason: {_pme}')

        frames[tf.id] = {
            # Keep AOI inside frame for backward compatibility; also exported at top-level app_data.
            "aoi": aoi_geo,
            # New schema expected by map_template.html (Fix4): nested dictionaries by scenario.
            "polygons": {
                "delivery": json.loads(poly_del_s.to_json()) if poly_del_s is not None else None,
                "pickup": json.loads(poly_pup_s.to_json()) if poly_pup_s is not None else None,
                "mixed": json.loads(poly_mix_s.to_json()) if poly_mix_s is not None else None,
                "benchmark_original": bench_geo_original,
                "benchmark_optimized": bench_geo_optimized,
            },
            "megacogs": {
                "delivery": json.loads(seeds_del.to_json()) if seeds_del is not None and len(seeds_del) else None,
                "pickup": json.loads(seeds_pup.to_json()) if seeds_pup is not None and len(seeds_pup) else None,
                "mixed": json.loads(seeds_mix.to_json()) if seeds_mix is not None and len(seeds_mix) else None,
            },
            "cogs": {
                "delivery": (json.loads(seeds_del.attrs.get("debug_cogs_gdf").to_json()) if (seeds_del is not None and getattr(seeds_del, "attrs", None) and seeds_del.attrs.get("debug_cogs_gdf") is not None and len(seeds_del.attrs.get("debug_cogs_gdf"))) else None),
                "pickup": (json.loads(seeds_pup.attrs.get("debug_cogs_gdf").to_json()) if (seeds_pup is not None and getattr(seeds_pup, "attrs", None) and seeds_pup.attrs.get("debug_cogs_gdf") is not None and len(seeds_pup.attrs.get("debug_cogs_gdf"))) else None),
                "mixed": (json.loads(seeds_mix.attrs.get("debug_cogs_gdf").to_json()) if (seeds_mix is not None and getattr(seeds_mix, "attrs", None) and seeds_mix.attrs.get("debug_cogs_gdf") is not None and len(seeds_mix.attrs.get("debug_cogs_gdf"))) else None),
            },
            "heat": {
                "delivery": _heat_from(del_tf, settings.mode_delivery, max_points=int(getattr(settings, 'map_max_heat_points', 5000) or 5000)),
                "pickup": _heat_from(pup_tf, settings.mode_pickup, max_points=int(getattr(settings, 'map_max_heat_points', 5000) or 5000)),
                "mixed": _heat_from(mix_tf, settings.mode_mixed, max_points=int(getattr(settings, 'map_max_heat_points', 5000) or 5000)),
            },
            "clusters": {
                "delivery": _cluster_from(del_tf, settings.mode_delivery, max_points=int(getattr(settings, 'map_max_cluster_points', 5000) or 5000)) if bool(getattr(settings, 'map_enable_clusters', False)) else [],
                "pickup": _cluster_from(pup_tf, settings.mode_pickup, max_points=int(getattr(settings, 'map_max_cluster_points', 5000) or 5000)) if bool(getattr(settings, 'map_enable_clusters', False)) else [],
                "mixed": _cluster_from(mix_tf, settings.mode_mixed, max_points=int(getattr(settings, 'map_max_cluster_points', 5000) or 5000)) if bool(getattr(settings, 'map_enable_clusters', False)) else [],
            },
            "planner_recs": planner_recs_ui,
            "priority_markers": priority_markers,
            "hubs": hubs_geo,
            "barriers": json.loads(barriers_gdf.to_json()) if barriers_gdf is not None and len(barriers_gdf) else None,
        }

    # Step 6: Export combined operational metrics for downstream modules
    try:
        if operational_metrics_all:
            op_all = pd.concat(operational_metrics_all, ignore_index=True)
            op_all.to_csv(operational_metrics_csv, index=False)
            try:
                op_all.to_parquet(operational_metrics_parquet, index=False)
            except Exception as _pe:
                logger.warn(f'Could not write operational_metrics.parquet; continuing. Reason: {_pe}')
            logger.info(f'Wrote operational metrics: {operational_metrics_csv}')
        else:
            logger.warn('Operational metrics table empty; skipping operational_metrics export.')
    except Exception as e:
        logger.warn(f'Operational metrics export failed; continuing. Reason: {e}')

    # Step 7: Export combined Route Planner base table
    try:
        if planner_base_all:
            pb_all = pd.concat(planner_base_all, ignore_index=True)
            pb_all.to_csv(planner_base_csv, index=False)
            try:
                pb_all.to_parquet(planner_base_parquet, index=False)
            except Exception as _pe:
                logger.warn(f'Could not write planner_base.parquet; continuing. Reason: {_pe}')
            logger.info(f'Wrote planner base: {planner_base_csv}')
        else:
            logger.warn('Planner base table empty; skipping planner_base export.')
    except Exception as e:
        logger.warn(f'Planner base export failed; continuing. Reason: {e}')

    # Step 8: Export combined Route Planner load table
    try:
        if planner_load_all:
            pl_all = pd.concat(planner_load_all, ignore_index=True)
            pl_all.to_csv(planner_load_csv, index=False)
            try:
                pl_all.to_parquet(planner_load_parquet, index=False)
            except Exception as _pe:
                logger.warn(f'Could not write planner_load.parquet; continuing. Reason: {_pe}')
            logger.info(f'Wrote planner load: {planner_load_csv}')
        else:
            logger.warn('Planner load table empty; skipping planner_load export.')
    except Exception as e:
        logger.warn(f'Planner load export failed; continuing. Reason: {e}')

    # Step 9: Export combined Route Planner balancing recommendations
    try:
        if planner_recs_all:
            pr_all = pd.concat(planner_recs_all, ignore_index=True)
            pr_all.to_csv(planner_recs_csv, index=False)
            try:
                pr_all.to_parquet(planner_recs_parquet, index=False)
            except Exception as _pe:
                logger.warn(f'Could not write planner_recommendations.parquet; continuing. Reason: {_pe}')
            logger.info(f'Wrote planner recommendations: {planner_recs_csv}')
        else:
            logger.warn('Planner recommendations empty; skipping planner_recommendations export.')
    except Exception as e:
        logger.warn(f'Planner recommendations export failed; continuing. Reason: {e}')

    try:
        if planner_balance_all:
            bs_all = pd.concat(planner_balance_all, ignore_index=True)
            bs_all.to_csv(planner_balance_csv, index=False)
            try:
                bs_all.to_parquet(planner_balance_parquet, index=False)
            except Exception as _pe:
                logger.warn(f'Could not write planner_balance_summary.parquet; continuing. Reason: {_pe}')
            logger.info(f'Wrote planner balance summary: {planner_balance_csv}')
        else:
            logger.warn('Planner balance summary empty; skipping planner_balance_summary export.')
    except Exception as e:
        logger.warn(f'Planner balance summary export failed; continuing. Reason: {e}')

    set_step(12, "done")

    # ---------- Step 15: Export combined HTML + summary ----------
    set_step(15)
    app_data = {
        "center": [float(aoi_poly.centroid.y), float(aoi_poly.centroid.x)],
        "zoom": 12,
        "aoi": aoi_geo,
        "timeframes": tf_meta,
        "default_timeframe": default_tf,
        "frames": frames,
        "branding": build_branding_assets(settings=settings, logger=logger),
        "version": "phase11_branding_priority",
    }
    map_html = outdir / "map.html"
    if bool(getattr(settings, "export_html_map", True)):
        export_leaflet_html(Path(__file__).resolve().parent.parent / "assets" / "map_template.html", map_html, app_data)
    else:
        logger.info("Skipping HTML map export (disabled by user).")
    # PDF summary (overall / default timeframe mixed)
    report_pdf = outdir / "report.pdf"
    if bool(getattr(settings, "export_pdf_report", True)):
        try:
            from .report import create_static_map_png, create_pdf_summary
            map_png = outdir / "summary_map.png"
            # use default timeframe mixed polygons if available
            poly_mix_default = None
            if default_tf in frames and frames[default_tf].get("polygons_mixed"):
                poly_path = out_tf / default_tf / "geojson" / "polygons_mixed.geojson"
                if poly_path.exists():
                    poly_mix_default = gpd.read_file(poly_path)
            create_static_map_png(aoi_gdf, poly_mix_default, benchmark_gdf, map_png)

            # build quick KPI summary
            kpis = {
                "Timeframes": str(len(tfs)),
                "Speed model": getattr(sm, "source", "?"),
                "AOI area (km2)": f"{float(aoi_gdf.to_crs(3857).area.iloc[0]) / 1e6:.2f}",
            }

            if poly_mix_default is not None and len(poly_mix_default):
                over = poly_mix_default.sort_values("total_min", ascending=False)
                under = poly_mix_default.sort_values("utilization_pct", ascending=True)
                create_pdf_summary(report_pdf, kpis, over, under, map_png=map_png, timeframes=tf_meta, speed_model=sm)
            else:
                create_pdf_summary(report_pdf, kpis, pd.DataFrame(), pd.DataFrame(), map_png=map_png, timeframes=tf_meta, speed_model=sm)
        except Exception as e:
            logger.warn(f"PDF report generation failed; continuing. Reason: {e}")
    else:
        logger.info("Skipping PDF report export (disabled by user).")

    set_step(15, "done")

    # ---------- Step 4: Run context snapshot ----------
    try:
        # Persist app_data for downstream modules (e.g., Route Planner)
        app_data_path = outdir / "app_data.json"
        write_json(app_data_path, json_safe(app_data))

        outputs_ctx = {
            "outdir": str(outdir),
            "map_html": str(map_html) if (bool(getattr(settings, "export_html_map", True)) and map_html.exists()) else None,
            "points_polygon_map_csv": str(map_csv_path) if (bool(getattr(settings, "export_point_map", True)) and (map_csv_path is not None and map_csv_path.exists())) else None,
            "report_pdf": str(report_pdf) if (bool(getattr(settings, "export_pdf_report", True)) and report_pdf.exists()) else None,
            "app_data_json": str(app_data_path) if app_data_path.exists() else None,
            "operational_metrics_csv": str(operational_metrics_csv) if operational_metrics_csv.exists() else None,
            "operational_metrics_parquet": str(operational_metrics_parquet) if operational_metrics_parquet.exists() else None,
            "planner_base_csv": str(planner_base_csv) if planner_base_csv.exists() else None,
            "planner_base_parquet": str(planner_base_parquet) if planner_base_parquet.exists() else None,
            "planner_load_csv": str(planner_load_csv) if planner_load_csv.exists() else None,
            "planner_load_parquet": str(planner_load_parquet) if planner_load_parquet.exists() else None,
            "planner_recommendations_csv": str(planner_recs_csv) if planner_recs_csv.exists() else None,
            "planner_recommendations_parquet": str(planner_recs_parquet) if planner_recs_parquet.exists() else None,
            "planner_balance_summary_csv": str(planner_balance_csv) if planner_balance_csv.exists() else None,
            "planner_balance_summary_parquet": str(planner_balance_parquet) if planner_balance_parquet.exists() else None,
        }

        ctx = build_run_context(
            run_id=run_id,
            status="success",
            settings=settings,
            inputs=_inputs_ctx,
            parquet_manifests=_parquet_ctx,
            exclusions=_exclusions_ctx,
            outputs=outputs_ctx,
            started_at=_run_started_at,
            finished_at=datetime.now().isoformat(timespec="seconds"),
        )
        write_json(_run_context_path, ctx)
    except Exception as e:
        logger.warn(f"Failed writing run_context.json; continuing. Reason: {e}")

    return {
        "outdir": str(outdir),
        "run_id": str(run_id),
        "run_context": str(outdir / "run_context.json") if (outdir / "run_context.json").exists() else None,
        "ingestion_report": str(ingestion_report_path) if ingestion_report_path.exists() else None,
        "map_html": str(map_html) if (bool(getattr(settings, 'export_html_map', True)) and map_html.exists()) else None,
        "points_polygon_map_csv": str(map_csv_path) if (bool(getattr(settings, 'export_point_map', True)) and (map_csv_path is not None and map_csv_path.exists())) else None,
        "report_pdf": str(report_pdf) if (bool(getattr(settings, 'export_pdf_report', True)) and report_pdf.exists()) else None,
        "operational_metrics_csv": str(operational_metrics_csv) if operational_metrics_csv.exists() else None,
        "operational_metrics_parquet": str(operational_metrics_parquet) if operational_metrics_parquet.exists() else None,
        "planner_base_csv": str(planner_base_csv) if planner_base_csv.exists() else None,
        "planner_base_parquet": str(planner_base_parquet) if planner_base_parquet.exists() else None,
        "planner_load_csv": str(planner_load_csv) if planner_load_csv.exists() else None,
        "planner_load_parquet": str(planner_load_parquet) if planner_load_parquet.exists() else None,
        "planner_recommendations_csv": str(planner_recs_csv) if planner_recs_csv.exists() else None,
        "planner_recommendations_parquet": str(planner_recs_parquet) if planner_recs_parquet.exists() else None,
        "planner_balance_summary_csv": str(planner_balance_csv) if planner_balance_csv.exists() else None,
        "planner_balance_summary_parquet": str(planner_balance_parquet) if planner_balance_parquet.exists() else None,
        "app_data": app_data,
        "timeframes": tf_meta,
        "cache_stats": cache_stats,
    }

