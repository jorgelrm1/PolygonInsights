from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import numpy as np
from shapely.geometry import Point

from .parser import read_csv_best_effort, iter_csv_best_effort, scan_folder_files


@dataclass
class PriorityConfig:
    """Heuristics for highlighting priority stops (SA/A) on the map."""

    # Mark a stop as "severe" when its allocated time is at least this fraction
    # of the polygon overload (total_min - available_min).
    min_contribution_pct: float = 0.15
    # If overload minutes are missing, fall back to total_min relative threshold.
    min_total_fraction_when_no_over: float = 0.05


def _find_inputs_base(settings: Any) -> Path:
    """Try to locate the Inputs directory from settings paths."""
    # Typical: settings.area_csv = Inputs/Configuration/Area.csv
    for p in [getattr(settings, "area_csv", None), getattr(settings, "delivery_folder", None), getattr(settings, "pickup_folder", None)]:
        if p is None:
            continue
        try:
            pp = Path(p)
            # Inputs/Configuration -> Inputs
            if pp.name.lower().endswith(".csv") and pp.parent.name.lower() == "configuration":
                return pp.parent.parent
            # Inputs/Historical_* -> Inputs
            if pp.parent.name.lower().startswith("historical"):
                return pp.parent.parent
        except Exception:
            continue
    # Fallback: repo layout
    return Path(__file__).resolve().parent.parent / "Inputs"


def _candidate_tomorrow_paths(settings: Any) -> List[Path]:
    inputs = _find_inputs_base(settings)
    app_dir = Path(__file__).resolve().parent.parent
    return [
        inputs / "Operational" / "Tomorrow_Deliveries.csv",
        inputs / "Tomorrow_Deliveries.csv",
        app_dir / "Tomorrow_Deliveries.csv",
    ]


def _truthy(s: str) -> bool:
    s2 = (s or "").strip().lower()
    return s2 in {"si", "s", "1", "true", "y", "yes", "sí"}


def _pick_packages_column(df: pd.DataFrame) -> Optional[str]:
    # If parser mapped pieces/paquetes, it will be "piezas"
    if "piezas" in df.columns:
        return "piezas"
    # Otherwise try common numeric columns
    candidates = []
    for c in df.columns:
        c2 = c.lower()
        if any(k in c2 for k in ["pkgs", "paquet", "bulto", "pieza", "pzs"]):
            candidates.append(c)
    return candidates[0] if candidates else None


def _safe_to_float(x) -> Optional[float]:
    try:
        v = float(x)
        if np.isfinite(v):
            return v
    except Exception:
        return None
    return None


def build_guia_coords_cache(
    delivery_folder: Path,
    parquet_db_dir: Path,
    chunksize: int = 200_000,
    logger: Any = None,
) -> Path:
    """Build (or return existing) guia->(lat,lon) cache.

    This is used to geolocate Tomorrow_Deliveries rows when the daily file
    does not contain coordinates.

    The cache is built one CSV at a time (and chunked) to avoid blowing RAM.
    """
    out = parquet_db_dir / "guia_coords.parquet"
    if out.exists():
        return out

    parquet_db_dir.mkdir(parents=True, exist_ok=True)
    parts_dir = parquet_db_dir / "guia_coords_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    csv_files, _ = scan_folder_files(delivery_folder)
    if not csv_files:
        return out

    part_paths: List[Path] = []
    for i, csv_path in enumerate(csv_files, start=1):
        try:
            # Stream CSV in chunks
            rows = []
            for ch in iter_csv_best_effort(csv_path, chunksize=chunksize):
                if "guia" not in ch.columns or "lat" not in ch.columns or "lon" not in ch.columns:
                    continue
                tmp = ch[["guia", "lat", "lon"]].copy()
                tmp["lat"] = pd.to_numeric(tmp["lat"], errors="coerce")
                tmp["lon"] = pd.to_numeric(tmp["lon"], errors="coerce")
                tmp = tmp.dropna(subset=["guia", "lat", "lon"])
                if tmp.empty:
                    continue
                # Keep only plausible coords
                tmp = tmp[tmp["lat"].between(-90, 90) & tmp["lon"].between(-180, 180)]
                if tmp.empty:
                    continue
                # reduce per chunk
                tmp = tmp.drop_duplicates(subset=["guia"], keep="last")
                rows.append(tmp)

            if not rows:
                continue

            part = pd.concat(rows, ignore_index=True)
            part = part.drop_duplicates(subset=["guia"], keep="last")
            part_path = parts_dir / f"part_{i:04d}.parquet"
            part.to_parquet(part_path, index=False)
            part_paths.append(part_path)
            if logger is not None:
                try:
                    logger.info(f"Built guia coords part {i}/{len(csv_files)}: {part_path.name} ({len(part)} guias)")
                except Exception:
                    pass
        except Exception as e:
            if logger is not None:
                try:
                    logger.warn(f"Guia coords cache: failed to process {csv_path.name}; continuing. Reason: {e}")
                except Exception:
                    pass
            continue

    if not part_paths:
        return out

    # Merge parts (still manageable because it's only 3 columns)
    merged: Optional[pd.DataFrame] = None
    for p in part_paths:
        try:
            df = pd.read_parquet(p)
            merged = df if merged is None else pd.concat([merged, df], ignore_index=True)
            merged = merged.drop_duplicates(subset=["guia"], keep="last")
        except Exception:
            continue

    if merged is None or merged.empty:
        return out

    merged.to_parquet(out, index=False)
    try:
        # Best-effort cleanup of parts
        for p in part_paths:
            p.unlink(missing_ok=True)
        parts_dir.rmdir()
    except Exception:
        pass

    if logger is not None:
        try:
            logger.info(f"Guia coords cache built: {out.name} ({len(merged)} unique guias)")
        except Exception:
            pass

    return out


def load_priority_points(settings: Any, logger: Any = None) -> pd.DataFrame:
    """Load Tomorrow_Deliveries and return a DataFrame with coordinates.

    Expected (best-effort) output columns:
      - client: a label for UI
      - guia: shipment id
      - predicted_pkgs: optional numeric
      - lat, lon

    Priority selection: by default uses column 'clasificador' = 'Si'.
    """
    # Find tomorrow deliveries file
    tomorrow_path = next((p for p in _candidate_tomorrow_paths(settings) if p.exists()), None)
    if tomorrow_path is None:
        return pd.DataFrame(columns=["client", "guia", "predicted_pkgs", "lat", "lon"])

    try:
        df = read_csv_best_effort(tomorrow_path)
    except Exception:
        # Fallback to raw read
        df = pd.read_csv(tomorrow_path, sep=";", dtype=str, encoding="latin1", on_bad_lines="skip")
        # normalize
        from .parser import normalize_headers, map_columns
        df = normalize_headers(df)
        df = map_columns(df)

    # Priority filter
    if "clasificador" in df.columns:
        pr = df["clasificador"].astype(str).apply(_truthy)
        df = df[pr].copy()

    if df.empty:
        return pd.DataFrame(columns=["client", "guia", "predicted_pkgs", "lat", "lon"])

    # Build a label
    addr = None
    for c in ["direccion", "direcciondestino", "direccioncompleta"]:
        if c in df.columns:
            addr = df[c].astype(str)
            break
    if addr is None:
        addr = pd.Series(["Priority stop"] * len(df), index=df.index)

    # Optional extra locality
    mun = df["municipio"].astype(str) if "municipio" in df.columns else ""
    dep = df["departamento"].astype(str) if "departamento" in df.columns else ""
    label = addr
    try:
        # keep it short
        label = addr.str.slice(0, 60)
        if isinstance(mun, pd.Series):
            label = label + " - " + mun.fillna("").str.slice(0, 25)
        if isinstance(dep, pd.Series):
            label = label + ", " + dep.fillna("").str.slice(0, 25)
    except Exception:
        pass

    out = pd.DataFrame({
        "client": label,
        "guia": df["guia"] if "guia" in df.columns else None,
    })

    # Predicted packages
    pkg_col = _pick_packages_column(df)
    if pkg_col is not None:
        out["predicted_pkgs"] = pd.to_numeric(df[pkg_col], errors="coerce")
    else:
        out["predicted_pkgs"] = np.nan

    # Coordinates: either already present, or via guia cache
    lat = pd.to_numeric(df["lat"], errors="coerce") if "lat" in df.columns else None
    lon = pd.to_numeric(df["lon"], errors="coerce") if "lon" in df.columns else None

    if lat is not None and lon is not None and lat.notna().any() and lon.notna().any():
        out["lat"] = lat
        out["lon"] = lon
    else:
        # Join from deliveries guia cache
        try:
            parquet_db_dir = getattr(settings, "parquet_db_dir", None) or (Path(__file__).resolve().parent.parent / "parquet_db")
            parquet_db_dir = Path(parquet_db_dir)
            cache_path = parquet_db_dir / "guia_coords.parquet"
            if not cache_path.exists():
                cache_path = build_guia_coords_cache(
                    delivery_folder=Path(getattr(settings, "delivery_folder")),
                    parquet_db_dir=parquet_db_dir,
                    chunksize=int(getattr(settings, "csv_chunksize", 200_000) or 200_000),
                    logger=logger,
                )

            if cache_path.exists() and "guia" in out.columns:
                gmap = pd.read_parquet(cache_path)
                gmap["guia"] = gmap["guia"].astype(str)
                out["guia"] = out["guia"].astype(str)
                out = out.merge(gmap, on="guia", how="left", suffixes=("", "_g"))
                # If merge created lat/lon from cache, standardize
                if "lat_g" in out.columns and "lon_g" in out.columns:
                    out["lat"] = out["lat_g"]
                    out["lon"] = out["lon_g"]
                    out = out.drop(columns=[c for c in ["lat_g", "lon_g"] if c in out.columns])
        except Exception as e:
            if logger is not None:
                try:
                    logger.warn(f"Priority markers: could not build/join guia coords cache; continuing. Reason: {e}")
                except Exception:
                    pass

    out["lat"] = pd.to_numeric(out.get("lat"), errors="coerce")
    out["lon"] = pd.to_numeric(out.get("lon"), errors="coerce")
    out = out.dropna(subset=["lat", "lon"])
    out = out[out["lat"].between(-90, 90) & out["lon"].between(-180, 180)]

    return out.reset_index(drop=True)


def _get_num(row, keys: List[str]) -> Optional[float]:
    for k in keys:
        if k in row and row[k] is not None:
            try:
                v = float(row[k])
                if np.isfinite(v):
                    return v
            except Exception:
                continue
    return None


def _poly_service_time(poly_row: Dict[str, Any], scenario: str, settings: Any) -> float:
    # Try polygon properties
    if scenario == "delivery":
        keys = ["avg_service_time_del_min", "service_time_del_min", "service_time_delivery_min", "service_time_delivery"]
        v = _get_num(poly_row, keys)
        return float(v) if v is not None else float(getattr(settings, "service_time_delivery_min", 8.0) or 8.0)
    if scenario == "pickup":
        keys = ["avg_service_time_pick_min", "service_time_pick_min", "service_time_pickup_min", "service_time_pickup"]
        v = _get_num(poly_row, keys)
        return float(v) if v is not None else float(getattr(settings, "service_time_pickup_min", 10.0) or 10.0)
    # mixed -> default to delivery service time
    keys = ["avg_service_time_del_min", "service_time_del_min", "service_time_delivery_min", "service_time_delivery"]
    v = _get_num(poly_row, keys)
    return float(v) if v is not None else float(getattr(settings, "service_time_delivery_min", 8.0) or 8.0)


def _poly_distressed(poly_row: Dict[str, Any]) -> bool:
    # Prefer explicit status
    for k in ["status", "planner_status", "capacity_status"]:
        if k in poly_row and poly_row[k] is not None:
            s = str(poly_row[k]).upper()
            if "OVER" in s or "RED" in s or "DISTRESS" in s:
                return True
    util = _get_num(poly_row, ["utilization_pct", "utilization", "util_pct"])
    if util is not None and util >= 100.0:
        return True
    total = _get_num(poly_row, ["total_min", "workload_min", "total_minutes"])
    avail = _get_num(poly_row, ["available_min", "available_minutes", "operational_min"])
    if total is not None and avail is not None and total > avail:
        return True
    return False


def _poly_over_minutes(poly_row: Dict[str, Any]) -> Optional[float]:
    over = _get_num(poly_row, ["over_min", "over_minutes"])
    if over is not None:
        return over
    total = _get_num(poly_row, ["total_min", "workload_min", "total_minutes"])
    avail = _get_num(poly_row, ["available_min", "available_minutes", "operational_min"])
    if total is not None and avail is not None:
        return max(0.0, total - avail)
    return None


def _point_in_polygons(point: Point, polys_gdf) -> Optional[Dict[str, Any]]:
    """Return polygon properties dict that contains point (best-effort)."""
    if polys_gdf is None or len(polys_gdf) == 0:
        return None

    try:
        # Use spatial index if available
        sindex = getattr(polys_gdf, "sindex", None)
        if sindex is not None:
            hits = list(sindex.intersection(point.bounds))
            if hits:
                cand = polys_gdf.iloc[hits]
            else:
                cand = polys_gdf
        else:
            cand = polys_gdf

        for _, row in cand.iterrows():
            geom = row.get("geometry")
            if geom is None:
                continue
            try:
                if geom.contains(point):
                    return dict(row)
            except Exception:
                continue
    except Exception:
        # Fallback: linear scan
        for _, row in polys_gdf.iterrows():
            geom = row.get("geometry")
            if geom is None:
                continue
            try:
                if geom.contains(point):
                    return dict(row)
            except Exception:
                continue

    return None


def build_priority_markers_for_timeframe(
    priority_points: pd.DataFrame,
    polygons_by_scenario: Dict[str, Any],
    settings: Any,
    cfg: Optional[PriorityConfig] = None,
) -> List[Dict[str, Any]]:
    """Create marker payloads for the Leaflet template."""
    cfg = cfg or PriorityConfig()
    if priority_points is None or priority_points.empty:
        return []

    markers: List[Dict[str, Any]] = []

    for _, r in priority_points.iterrows():
        lat = float(r.get("lat"))
        lon = float(r.get("lon"))
        p = Point(lon, lat)

        marker: Dict[str, Any] = {
            "lat": lat,
            "lon": lon,
            "client": r.get("client"),
            "guia": r.get("guia"),
        }
        if pd.notna(r.get("predicted_pkgs")):
            try:
                marker["predicted_pkgs"] = float(r.get("predicted_pkgs"))
            except Exception:
                pass

        distressed_by: Dict[str, int] = {}
        alloc_by: Dict[str, float] = {}
        ratio_by: Dict[str, float] = {}
        seed_by: Dict[str, str] = {}

        for scen, polys in polygons_by_scenario.items():
            poly_row = _point_in_polygons(p, polys)
            if poly_row is None:
                continue
            seed_id = poly_row.get("seed_id")
            if seed_id is not None:
                seed_by[scen] = str(seed_id)

            service = _poly_service_time(poly_row, scen, settings)
            pkgs = marker.get("predicted_pkgs")
            # Simple baseline: service time per stop.
            allocated = float(service)
            if pkgs is not None and np.isfinite(pkgs):
                # Optional: small incremental time per extra package
                allocated += max(0.0, float(pkgs) - 1.0) * 0.25
            alloc_by[scen] = round(allocated, 2)

            # Ratio: pkgs vs 1 (until we have historical avg per stop)
            if pkgs is not None and np.isfinite(pkgs):
                ratio_by[scen] = round(float(pkgs), 2)

            poly_dist = _poly_distressed(poly_row)
            if poly_dist:
                over = _poly_over_minutes(poly_row)
                severe = False
                if over is not None and over > 0:
                    severe = (allocated / over) >= cfg.min_contribution_pct
                else:
                    total = _get_num(poly_row, ["total_min", "workload_min", "total_minutes"]) or 0.0
                    severe = total > 0 and (allocated / total) >= cfg.min_total_fraction_when_no_over
                distressed_by[scen] = 1 if severe else 0
            else:
                distressed_by[scen] = 0

        if distressed_by:
            marker["distressed_by_scenario"] = distressed_by
        if alloc_by:
            marker["allocated_min_by_scenario"] = alloc_by
        if ratio_by:
            marker["ratio_by_scenario"] = ratio_by
        if seed_by:
            marker["seed_id_by_scenario"] = seed_by

        markers.append(marker)

    return markers
