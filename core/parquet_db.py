from __future__ import annotations

"""Parquet DB cache (Step 3).

Purpose
-------
Convert historical CSV folders into Parquet once, then re-use for faster runs.

Design constraints
------------------
* Old/low-RAM PCs: process **one CSV file at a time**.
* Build per-file aggregated parts, then merge in small batches.
* Store the Parquet DB inside the app folder:
    polygon_generator_app/parquet_db/

Files written (Option A)
------------------------
  - delivery.agg.parquet
  - delivery.speed_sample.parquet
  - delivery.manifest.json
  - pickup.agg.parquet
  - pickup.speed_sample.parquet
  - pickup.manifest.json

The manifest is used to detect whether the CSV folder or key filtering inputs changed.
"""

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Polygon

from .cache import fingerprint_files, hash_obj, hash_file_bytes


def _pyarrow_available() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except Exception:
        return False


def _safe_stem(p: Path) -> str:
    s = p.stem
    s = re.sub(r"[^A-Za-z0-9_\-]+", "_", s).strip("_")
    return s or "file"


def _ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def _default_empty_agg() -> pd.DataFrame:
    cols = [
        "year","month","day","hm_norm","lat_r","lon_r",
        "lat","lon","ts","piezas","tarifa","ruta","fecha_key",
        "stops","pieces",
        "pieces_sender_cash","pieces_sender_credit","pieces_sender_prepaid",
    ]
    svc = ["SC","CD","SE","SS","CE","NA"]
    for c in svc:
        cols.append(f"pieces_srv_{c}")
        cols.append(f"tarifa_srv_{c}")
    return pd.DataFrame(columns=cols)


def _coerce_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure all expected columns exist with safe defaults."""
    if df is None:
        return _default_empty_agg()
    out = df.copy()
    # Required base columns
    req = {
        "year": 0, "month": 0, "day": 0,
        "hm_norm": None,
        "lat_r": 0.0, "lon_r": 0.0,
        "lat": 0.0, "lon": 0.0,
        "ts": pd.NaT,
        "piezas": 0.0,
        "tarifa": 0.0,
        "ruta": "UNKNOWN",
        "fecha_key": "",
        "stops": 1.0,
        "pieces": 0.0,
        "pieces_sender_cash": 0.0,
        "pieces_sender_credit": 0.0,
        "pieces_sender_prepaid": 0.0,
    }
    for c, dv in req.items():
        if c not in out.columns:
            out[c] = dv

    svc = ["SC","CD","SE","SS","CE","NA"]
    for code in svc:
        for c in (f"pieces_srv_{code}", f"tarifa_srv_{code}"):
            if c not in out.columns:
                out[c] = 0.0

    # Types
    for c in ("year","month","day"):
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0).astype(int)
    for c in ("lat","lon","lat_r","lon_r","piezas","pieces","tarifa",
              "pieces_sender_cash","pieces_sender_credit","pieces_sender_prepaid"):
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.0)
    for code in svc:
        out[f"pieces_srv_{code}"] = pd.to_numeric(out[f"pieces_srv_{code}"], errors="coerce").fillna(0.0)
        out[f"tarifa_srv_{code}"] = pd.to_numeric(out[f"tarifa_srv_{code}"], errors="coerce").fillna(0.0)

    # Datetime
    if "ts" in out.columns:
        out["ts"] = pd.to_datetime(out["ts"], errors="coerce")
    return out


@dataclass
class ParquetDB:
    db_dir: Path
    logger: Any = None  # RunLogger-like (info/warn)

    def __post_init__(self) -> None:
        self.db_dir = Path(self.db_dir)
        _ensure_dir(self.db_dir)

    @property
    def can_use(self) -> bool:
        return _pyarrow_available()

    def _paths(self, mode: str) -> Dict[str, Path]:
        mode = str(mode).lower().strip()
        return {
            "agg": self.db_dir / f"{mode}.agg.parquet",
            "speed": self.db_dir / f"{mode}.speed_sample.parquet",
            "manifest": self.db_dir / f"{mode}.manifest.json",
            "parts": self.db_dir / "_parts" / mode,
            "tmp": self.db_dir / "_tmp" / mode,
        }

    def compute_manifest(
        self,
        mode: str,
        csv_files: List[Path],
        aoi_poly: Polygon,
        hub_lat: float,
        hub_lon: float,
        ignore_hub_radius_m: float,
        group_mode: str,
        dedicated_clients_csv: Optional[Path] = None,
    ) -> Dict[str, Any]:
        dc_hash = ""
        try:
            if dedicated_clients_csv and Path(dedicated_clients_csv).exists():
                dc_hash = hash_file_bytes(Path(dedicated_clients_csv))
        except Exception:
            dc_hash = ""

        return {
            "schema_version": "parquet_db_v1",
            "mode": str(mode).lower().strip(),
            "folder": str(csv_files[0].parent) if csv_files else "",
            "fingerprint": fingerprint_files(csv_files) if csv_files else "",
            "aoi_wkb": aoi_poly.wkb_hex,
            "hub": [float(hub_lat), float(hub_lon)],
            "ignore_hub_radius_m": float(ignore_hub_radius_m),
            "group_mode": str(group_mode),
            "dedicated_clients_hash": dc_hash,
        }

    def is_up_to_date(self, mode: str, expected_manifest: Dict[str, Any], csv_files: List[Path]) -> bool:
        p = self._paths(mode)
        if not p["agg"].exists() or not p["speed"].exists() or not p["manifest"].exists():
            return False
        try:
            have = _read_json(p["manifest"])
        except Exception:
            return False
        # If CSVs exist, require fingerprint match. If CSVs are missing (fresh install),
        # allow using the stored parquet as long as schema + AOI settings match.
        if csv_files:
            if have.get("fingerprint") != expected_manifest.get("fingerprint"):
                return False
            if have.get("folder") != expected_manifest.get("folder"):
                return False
        # Always require these to match
        for k in ("schema_version","mode","aoi_wkb","hub","ignore_hub_radius_m","group_mode","dedicated_clients_hash"):
            if have.get(k) != expected_manifest.get(k):
                return False
        return True

    def load(self, mode: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
        p = self._paths(mode)
        agg = pd.read_parquet(p["agg"])
        speed = pd.read_parquet(p["speed"])
        return _coerce_schema(agg), speed

    def rebuild(
        self,
        mode: str,
        csv_files: List[Path],
        aoi_poly: Polygon,
        hub_lat: float,
        hub_lon: float,
        ignore_hub_radius_m: float,
        group_mode: str,
        chunksize: int,
        speed_cap: int,
        merge_batch_files: int,
        keep_parts: bool,
        dedicated_clients_csv: Optional[Path],
        fences: Optional[list] = None,
        exclude_cb: Optional[Any] = None,
        cancel_cb: Optional[Any] = None,
        fwd_transformer: Optional[Any] = None,
        hub_xy: Optional[Tuple[float, float]] = None,
        aoi_bounds: Optional[Tuple[float, float, float, float]] = None,
        iter_csv_fn: Optional[Any] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any], Dict[str, Any]]:
        """Build parquet DB for a mode.

        *csv_files*: list of source CSV files.
        *fences*: list of DedicatedGeofence objects.
        *exclude_cb*: function(points_gdf, fences, mode)->(points_gdf, removed)
        *iter_csv_fn*: iterator that yields standardized chunks.
        """

        if not self.can_use:
            raise RuntimeError("pyarrow is not available; cannot build parquet DB.")

        mode_l = str(mode).lower().strip()
        p = self._paths(mode_l)

        report: Dict[str, Any] = {
            'mode': mode_l,
            'source': 'parquet_rebuild',
            'csv_files_count': int(len(csv_files or [])),
            'csv_folder': str(csv_files[0].parent) if csv_files else None,
            'group_mode': str(group_mode),
            'chunksize': int(chunksize),
            'ignore_hub_radius_m': float(ignore_hub_radius_m),
            'speed_sample_cap': int(speed_cap),
            'speed_sample_written': 0,
            'dedicated_clients_csv': str(dedicated_clients_csv) if dedicated_clients_csv else None,
            'dedicated_clients_hash': (hash_file_bytes(Path(dedicated_clients_csv)) if dedicated_clients_csv and Path(dedicated_clients_csv).exists() else ''),
            'dedicated_geofences_count': int(len(fences or [])),
            'per_file': [],
            'totals': {
                'rows_in': 0,
                'rows_missing_latlon': 0,
                'rows_missing_time': 0,
                'rows_after_dropna': 0,
                'rows_after_bbox': 0,
                'rows_in_aoi': 0,
                'rows_removed_hub': 0,
                'rows_removed_geofence': 0,
                'rows_kept_final': 0,
                'visits_out': 0,
                'files_skipped': 0,
            },
        }
        _ensure_dir(p["parts"])
        _ensure_dir(p["tmp"])

        # Clean previous build artifacts
        for k in ("agg","speed","manifest"):
            try:
                if p[k].exists():
                    p[k].unlink()
            except Exception:
                pass
        for d in (p["parts"], p["tmp"]):
            try:
                if d.exists():
                    shutil.rmtree(d)
                _ensure_dir(d)
            except Exception:
                _ensure_dir(d)

        # Incremental speed sample writer
        import pyarrow as pa
        import pyarrow.parquet as pq

        speed_cols = ["ruta","lat","lon","fecha_dt","ts","hm_norm","year","month","day"]
        speed_writer = None
        speed_written = 0

        def write_speed(df: pd.DataFrame) -> None:
            nonlocal speed_writer, speed_written
            if df is None or df.empty:
                return
            # enforce columns
            for c in speed_cols:
                if c not in df.columns:
                    df[c] = None
            out = df[speed_cols].copy()
            out["lat"] = pd.to_numeric(out["lat"], errors="coerce")
            out["lon"] = pd.to_numeric(out["lon"], errors="coerce")
            out["ts"] = pd.to_datetime(out["ts"], errors="coerce")
            out["fecha_dt"] = pd.to_datetime(out["fecha_dt"], errors="coerce")
            out["year"] = pd.to_numeric(out["year"], errors="coerce").fillna(0).astype(int)
            out["month"] = pd.to_numeric(out["month"], errors="coerce").fillna(0).astype(int)
            out["day"] = pd.to_numeric(out["day"], errors="coerce").fillna(0).astype(int)
            tbl = pa.Table.from_pandas(out, preserve_index=False)
            if speed_writer is None:
                speed_writer = pq.ParquetWriter(p["speed"], tbl.schema, compression="snappy")
            speed_writer.write_table(tbl)
            speed_written += len(out)
            try:
                report['speed_sample_written'] = int(speed_written)
            except Exception:
                pass

        # AOI bounds and ignore radius prep
        if aoi_bounds is None:
            aoi_bounds = aoi_poly.bounds
        aoi_minx, aoi_miny, aoi_maxx, aoi_maxy = aoi_bounds

        ignore_r2 = float(ignore_hub_radius_m) ** 2

        from .parser import iter_csv_best_effort as _iter_default
        iter_csv_fn = iter_csv_fn or _iter_default

        # Aggregation helpers
        svc_allowed = {"SC","CD","SE","SS","CE"}
        svc_codes = ["SC","CD","SE","SS","CE","NA"]

        def chunk_to_visit_agg(chunk: pd.DataFrame, file_stats: Dict[str, Any]) -> pd.DataFrame:
            _rows_in0 = int(len(chunk))
            try:
                file_stats['rows_in'] += _rows_in0
                report['totals']['rows_in'] += _rows_in0
            except Exception:
                pass
            # numeric coords
            chunk['lat'] = pd.to_numeric(chunk['lat'], errors='coerce')
            chunk['lon'] = pd.to_numeric(chunk['lon'], errors='coerce')
            try:
                _mll = chunk['lat'].isna() | chunk['lon'].isna()
                _n = int(_mll.sum())
                file_stats['rows_missing_latlon'] += _n
                report['totals']['rows_missing_latlon'] += _n
            except Exception:
                pass
            try:
                _mt = chunk['ts'].isna() | chunk['year'].isna() | chunk['month'].isna() | chunk['day'].isna()
                _n = int(_mt.sum())
                file_stats['rows_missing_time'] += _n
                report['totals']['rows_missing_time'] += _n
            except Exception:
                pass
            chunk = chunk.dropna(subset=['lat','lon','ts','year','month','day'])
            try:
                file_stats['rows_after_dropna'] += int(len(chunk))
                report['totals']['rows_after_dropna'] += int(len(chunk))
            except Exception:
                pass
            if chunk.empty:
                return pd.DataFrame()

            # bbox prefilter
            _before_bbox = int(len(chunk))
            chunk = chunk.loc[
                (chunk['lon'] >= aoi_minx) & (chunk['lon'] <= aoi_maxx) &
                (chunk['lat'] >= aoi_miny) & (chunk['lat'] <= aoi_maxy)
            ]
            try:
                file_stats['rows_after_bbox'] += int(len(chunk))
                report['totals']['rows_after_bbox'] += int(len(chunk))
            except Exception:
                pass
            if chunk.empty:
                return pd.DataFrame()

            gdf = gpd.GeoDataFrame(chunk, geometry=gpd.points_from_xy(chunk["lon"], chunk["lat"]), crs="EPSG:4326")
            gdf = gdf[gdf.geometry.within(aoi_poly)]
            try:
                file_stats['rows_in_aoi'] += int(len(gdf))
                report['totals']['rows_in_aoi'] += int(len(gdf))
            except Exception:
                pass
            if gdf.empty:
                return pd.DataFrame()

            # ignore hub radius
            if ignore_r2 > 0 and fwd_transformer is not None and hub_xy is not None:
                _before_hub = int(len(gdf))
                xs, ys = fwd_transformer.transform(gdf['lon'].to_numpy(), gdf['lat'].to_numpy())
                dx = xs - float(hub_xy[0]); dy = ys - float(hub_xy[1])
                keep = (dx*dx + dy*dy) > ignore_r2
                gdf = gdf.loc[keep]
                _removed_hub = max(0, _before_hub - int(len(gdf)))
                try:
                    file_stats['rows_removed_hub'] += int(_removed_hub)
                    report['totals']['rows_removed_hub'] += int(_removed_hub)
                except Exception:
                    pass
                if gdf.empty:
                    return pd.DataFrame()

            # geofence exclusion
            if fences and exclude_cb is not None:
                gdf, _removed_geo = exclude_cb(gdf, fences, mode_l)
                try:
                    file_stats['rows_removed_geofence'] += int(_removed_geo or 0)
                    report['totals']['rows_removed_geofence'] += int(_removed_geo or 0)
                except Exception:
                    pass
                if gdf.empty:
                    return pd.DataFrame()

            try:
                file_stats['rows_kept_final'] += int(len(gdf))
                report['totals']['rows_kept_final'] += int(len(gdf))
            except Exception:
                pass

            # speed sample
            if speed_written < speed_cap:
                take = min(len(gdf), speed_cap - speed_written)
                try:
                    file_stats['speed_sample_added'] += int(take)
                except Exception:
                    pass
                sub = gdf.sample(n=take, random_state=42) if len(gdf) > take else gdf
                write_speed(sub[[c for c in speed_cols if c in sub.columns]].copy())

            # physical visit aggregation
            gdf["lat_r"] = gdf["lat"].round(6)
            gdf["lon_r"] = gdf["lon"].round(6)
            gdf["_ruta"] = gdf.get("ruta", "UNKNOWN").astype(str).fillna("UNKNOWN")
            gdf["_p"] = pd.to_numeric(gdf.get("piezas", 0.0), errors="coerce").fillna(0.0)

            if "servicio" in gdf.columns:
                _svc = gdf["servicio"].astype(str).fillna("NA").str.strip().str.upper()
                _svc = _svc.where(_svc.isin(svc_allowed), "NA")
            else:
                _svc = pd.Series("NA", index=gdf.index)
            gdf["_svc"] = _svc

            # tarifa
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

            tc = gdf.get("tipocodigo", "").astype(str).fillna("").str.strip().str.lower()
            is_cash = tc.eq("contado")
            is_credit = tc.eq("credito") | tc.eq("crédito")
            is_prepaid = tc.eq("prepago")

            gdf["_p_cash"] = np.where(is_cash, gdf["_p"].to_numpy(), 0.0)
            gdf["_p_credit"] = np.where(is_credit, gdf["_p"].to_numpy(), 0.0)
            gdf["_p_prepaid"] = np.where(is_prepaid, gdf["_p"].to_numpy(), 0.0)

            for code in svc_codes:
                m = gdf["_svc"].eq(code)
                gdf[f"_p_srv_{code}"] = np.where(m, gdf["_p"].to_numpy(), 0.0)
                gdf[f"_t_srv_{code}"] = np.where(m, gdf["_t"].to_numpy(), 0.0)

            keys = ["year","month","day","hm_norm","lat_r","lon_r"]
            if group_mode == "visit_sum_pieces":
                pieces_agg = "sum"; tarifa_agg = "sum"
            else:
                pieces_agg = "max"; tarifa_agg = "max"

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
            # Keep backwards-compatible column names
            # (already named as pieces_srv_* and tarifa_srv_* above)

            agg["stops"] = 1.0
            agg["pieces"] = agg["piezas"].astype(float)
            agg["fecha_key"] = (
                agg["year"].astype(int).astype(str).str.zfill(4) + "-" +
                agg["month"].astype(int).astype(str).str.zfill(2) + "-" +
                agg["day"].astype(int).astype(str).str.zfill(2)
            )
            return agg

        # Process each CSV independently to parts
        part_files: List[Path] = []
        if self.logger:
            try:
                self.logger.info(f"[ParquetDB] Building '{mode_l}' parquet from {len(csv_files)} CSV file(s)...")
            except Exception:
                pass

        for i, csv_path in enumerate(csv_files):
            file_stats: Dict[str, Any] = {
                'file': csv_path.name,
                'rows_in': 0,
                'rows_missing_latlon': 0,
                'rows_missing_time': 0,
                'rows_after_dropna': 0,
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

            if cancel_cb and cancel_cb():
                raise RuntimeError("Cancelled")
            parts: List[pd.DataFrame] = []
            try:
                for chunk in iter_csv_fn(csv_path, chunksize=int(chunksize)):
                    if cancel_cb and cancel_cb():
                        raise RuntimeError("Cancelled")
                    if "lat" not in chunk.columns or "lon" not in chunk.columns:
                        continue
                    if "ruta" not in chunk.columns:
                        chunk["ruta"] = "UNKNOWN"
                    # ensure critical time fields exist
                    miss = [c for c in ("ts","year","month","day") if c not in chunk.columns]
                    if miss:
                        try:
                            file_stats['skipped'] = True
                            file_stats['skip_reason'] = 'missing time fields: ' + ','.join(miss)
                        except Exception:
                            pass
                        break
                    agg = chunk_to_visit_agg(chunk, file_stats)
                    if not agg.empty:
                        parts.append(agg)
            except Exception as e:
                if self.logger:
                    try:
                        self.logger.warn(f"[ParquetDB] {mode_l}: failed reading {csv_path.name}; skipped. Reason: {e}")
                    except Exception:
                        pass
                try:
                    file_stats['skipped'] = True
                    file_stats['skip_reason'] = str(e)
                    file_stats['_skip_counted'] = True
                    report['totals']['files_skipped'] += 1
                    report['per_file'].append(file_stats)
                except Exception:
                    pass
                continue

            if not parts:
                try:
                    if file_stats.get('skipped') and not file_stats.get('_skip_counted'):
                        report['totals']['files_skipped'] += 1
                        file_stats['_skip_counted'] = True
                    report['per_file'].append(file_stats)
                except Exception:
                    pass
                continue
            df_file = pd.concat(parts, ignore_index=True)
            df_file = _coerce_schema(df_file)
            # collapse within file (across chunks)
            keys = ["year","month","day","hm_norm","lat_r","lon_r"]
            if group_mode == "visit_sum_pieces":
                pieces_agg = "sum"; tarifa_agg = "sum"
            else:
                pieces_agg = "max"; tarifa_agg = "max"

            agg_kwargs = dict(
                lat=("lat","mean"),
                lon=("lon","mean"),
                ts=("ts","min"),
                piezas=("piezas", pieces_agg),
                tarifa=("tarifa", tarifa_agg),
                ruta=("ruta","first"),
                fecha_key=("fecha_key","first"),
                pieces_sender_cash=("pieces_sender_cash", pieces_agg),
                pieces_sender_credit=("pieces_sender_credit", pieces_agg),
                pieces_sender_prepaid=("pieces_sender_prepaid", pieces_agg),
            )
            for code in svc_codes:
                agg_kwargs[f"pieces_srv_{code}"] = (f"pieces_srv_{code}", pieces_agg)
                agg_kwargs[f"tarifa_srv_{code}"] = (f"tarifa_srv_{code}", tarifa_agg)

            df_file = df_file.groupby(keys, as_index=False).agg(**agg_kwargs)
            df_file["stops"] = 1.0
            df_file["pieces"] = pd.to_numeric(df_file["piezas"], errors="coerce").fillna(0.0)

            part = p["parts"] / f"{i:04d}_{_safe_stem(csv_path)}.parquet"
            df_file.to_parquet(part, index=False)
            try:
                file_stats['visits_out'] = int(len(df_file))
                report['totals']['visits_out'] += int(len(df_file))
                if file_stats.get('skipped') and not file_stats.get('_skip_counted'):
                    report['totals']['files_skipped'] += 1
                    file_stats['_skip_counted'] = True
                report['per_file'].append(file_stats)
            except Exception:
                pass
            part_files.append(part)
            if self.logger:
                try:
                    self.logger.info(f"[ParquetDB] {mode_l}: wrote part {part.name} ({len(df_file):,} visits)")
                except Exception:
                    pass

        # close speed writer
        if speed_writer is not None:
            try:
                speed_writer.close()
            except Exception:
                pass
        # ensure speed exists even if empty
        if not p["speed"].exists():
            pd.DataFrame(columns=speed_cols).to_parquet(p["speed"], index=False)

        # Merge parts in batches to final
        if not part_files:
            agg_final = _default_empty_agg()
            agg_final.to_parquet(p["agg"], index=False)
        else:
            queue = list(part_files)
            merge_idx = 0
            while len(queue) > 1:
                batch = queue[: max(2, int(merge_batch_files))]
                queue = queue[len(batch):]
                dfs = [pd.read_parquet(b) for b in batch]
                df = pd.concat(dfs, ignore_index=True)
                df = _coerce_schema(df)
                keys = ["year","month","day","hm_norm","lat_r","lon_r"]

                if group_mode == "visit_sum_pieces":
                    pieces_agg = "sum"; tarifa_agg = "sum"
                else:
                    pieces_agg = "max"; tarifa_agg = "max"

                agg_kwargs = dict(
                    lat=("lat","mean"),
                    lon=("lon","mean"),
                    ts=("ts","min"),
                    piezas=("piezas", pieces_agg),
                    tarifa=("tarifa", tarifa_agg),
                    ruta=("ruta","first"),
                    fecha_key=("fecha_key","first"),
                    pieces_sender_cash=("pieces_sender_cash", pieces_agg),
                    pieces_sender_credit=("pieces_sender_credit", pieces_agg),
                    pieces_sender_prepaid=("pieces_sender_prepaid", pieces_agg),
                )
                for code in svc_codes:
                    agg_kwargs[f"pieces_srv_{code}"] = (f"pieces_srv_{code}", pieces_agg)
                    agg_kwargs[f"tarifa_srv_{code}"] = (f"tarifa_srv_{code}", tarifa_agg)

                df = df.groupby(keys, as_index=False).agg(**agg_kwargs)
                df["stops"] = 1.0
                df["pieces"] = pd.to_numeric(df["piezas"], errors="coerce").fillna(0.0)

                outp = p["tmp"] / f"merge_{merge_idx:04d}.parquet"
                merge_idx += 1
                df.to_parquet(outp, index=False)
                queue.append(outp)

                if not keep_parts:
                    for b in batch:
                        try:
                            b.unlink()
                        except Exception:
                            pass
            # Final
            final_path = queue[0]
            if final_path != p["agg"]:
                shutil.move(str(final_path), str(p["agg"]))

        # Remove parts/tmp if requested
        if not keep_parts:
            try:
                if p["parts"].exists():
                    shutil.rmtree(p["parts"], ignore_errors=True)
                if p["tmp"].exists():
                    shutil.rmtree(p["tmp"], ignore_errors=True)
            except Exception:
                pass

        # Write manifest
        manifest = self.compute_manifest(
            mode=mode_l,
            csv_files=csv_files,
            aoi_poly=aoi_poly,
            hub_lat=hub_lat,
            hub_lon=hub_lon,
            ignore_hub_radius_m=ignore_hub_radius_m,
            group_mode=group_mode,
            dedicated_clients_csv=dedicated_clients_csv,
        )
        _write_json(p["manifest"], manifest)

        agg_df = pd.read_parquet(p["agg"]) if p["agg"].exists() else _default_empty_agg()
        speed_df = pd.read_parquet(p["speed"]) if p["speed"].exists() else pd.DataFrame(columns=speed_cols)
        try:
            report['totals']['final_visits_out'] = int(len(agg_df))
            report['totals']['final_speed_sample_out'] = int(len(speed_df))
        except Exception:
            pass
        return _coerce_schema(agg_df), speed_df, manifest, report
