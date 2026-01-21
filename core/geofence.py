from __future__ import annotations

"""Dedicated client geofence exclusion.

The `Dedicated_Clients.csv` file is expected to contain polygon vertices, grouped by
`Remitente`. Each group defines a polygon to exclude.

Required columns (best-effort parsed):
  - Remitente
  - Lat
  - Lon
  - Delivery (0/1)
  - Pickup (0/1)
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd
import geopandas as gpd
from shapely.geometry import Polygon


@dataclass
class DedicatedGeofence:
    name: str
    polygon: Polygon
    bounds: Tuple[float, float, float, float]
    delivery_flag: bool
    pickup_flag: bool


def _infer_sep_and_encoding(path: Path) -> Tuple[str, str]:
    raw = path.read_bytes()[:4096]
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            head = raw.decode(enc, errors="strict")
            first = head.splitlines()[0] if head.splitlines() else ""
            # choose delimiter by max columns
            seps = [";", ",", "\t", "|"]
            best_sep, best_cols = ";", 0
            for s in seps:
                n = len(first.split(s))
                if n > best_cols:
                    best_sep, best_cols = s, n
            return best_sep, enc
        except Exception:
            continue
    return ";", "latin1"


def load_dedicated_geofences(path: Optional[Path]) -> List[DedicatedGeofence]:
    if not path:
        return []
    p = Path(path)
    if not p.exists():
        return []

    sep, enc = _infer_sep_and_encoding(p)
    df = pd.read_csv(p, sep=sep, encoding=enc, encoding_errors="replace", dtype=str, on_bad_lines="skip")
    # Normalize columns
    df.columns = [str(c).strip().replace("\ufeff", "") for c in df.columns]
    # best-effort column mapping
    colmap = {}
    for c in df.columns:
        c0 = c.strip().lower()
        if c0 in ("remitente", "cliente", "client", "name"):
            colmap[c] = "Remitente"
        elif c0 in ("lat", "latitude", "latitud"):
            colmap[c] = "Lat"
        elif c0 in ("lon", "long", "lng", "longitude", "longitud"):
            colmap[c] = "Lon"
        elif c0.startswith("delivery"):
            colmap[c] = "Delivery"
        elif c0.startswith("pickup"):
            colmap[c] = "Pickup"
    df = df.rename(columns=colmap)

    need = {"Remitente", "Lat", "Lon"}
    if not need.issubset(set(df.columns)):
        return []

    df["Lat"] = pd.to_numeric(df["Lat"], errors="coerce")
    df["Lon"] = pd.to_numeric(df["Lon"], errors="coerce")
    df = df.dropna(subset=["Lat", "Lon"])

    # flags
    if "Delivery" not in df.columns:
        df["Delivery"] = "0"
    if "Pickup" not in df.columns:
        df["Pickup"] = "0"

    def _to_bool(x) -> bool:
        try:
            return int(str(x).strip() or "0") == 1
        except Exception:
            return False

    fences: List[DedicatedGeofence] = []
    for name, g in df.groupby("Remitente", dropna=True):
        name_s = str(name).strip()
        if not name_s:
            continue
        coords = list(zip(g["Lon"].tolist(), g["Lat"].tolist()))
        coords = [(float(x), float(y)) for x, y in coords if pd.notna(x) and pd.notna(y)]
        if len(coords) < 3:
            continue
        # close ring if needed
        if coords[0] != coords[-1]:
            coords.append(coords[0])
        try:
            poly = Polygon(coords)
            if not poly.is_valid or poly.area <= 0:
                # attempt to fix self-intersections
                poly = poly.buffer(0)
            if not poly.is_valid or poly.area <= 0:
                continue
        except Exception:
            continue

        delivery_flag = any(_to_bool(v) for v in g["Delivery"].tolist())
        pickup_flag = any(_to_bool(v) for v in g["Pickup"].tolist())
        fences.append(
            DedicatedGeofence(
                name=name_s,
                polygon=poly,
                bounds=poly.bounds,
                delivery_flag=delivery_flag,
                pickup_flag=pickup_flag,
            )
        )
    return fences


def exclude_points_by_geofence(
    points: gpd.GeoDataFrame,
    fences: List[DedicatedGeofence],
    mode: str,
) -> tuple[gpd.GeoDataFrame, int]:
    """Exclude points inside enabled dedicated-client polygons.

    mode: 'delivery' or 'pickup'
    Returns (filtered_points, removed_count)
    """
    if points is None or points.empty or not fences:
        return points, 0

    mode_l = (mode or "").lower().strip()
    keep = pd.Series(True, index=points.index)
    removed = 0

    xs = points.geometry.x
    ys = points.geometry.y

    for f in fences:
        if mode_l == "delivery" and not f.delivery_flag:
            continue
        if mode_l == "pickup" and not f.pickup_flag:
            continue

        minx, miny, maxx, maxy = f.bounds
        cand = (xs >= minx) & (xs <= maxx) & (ys >= miny) & (ys <= maxy) & keep
        if not cand.any():
            continue
        idx = points.index[cand]
        inside = points.loc[idx].geometry.within(f.polygon)
        if inside.any():
            keep.loc[idx[inside.values]] = False

    out = points.loc[keep].copy()
    removed = int((~keep).sum())
    return out, removed
