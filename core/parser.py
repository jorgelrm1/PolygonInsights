from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Generator, List, Optional, Tuple, Dict, Any

import pandas as pd

# Expanded column map; normalization removes whitespace/underscores/hyphens and accents.
COMMON_COLMAP = {
    # coordinates
    "lat": "lat", "latitude": "lat", "latitud": "lat", "y": "lat", "coordy": "lat",
    "latitudentrego": "lat", "latitudentrega": "lat", "latitudreco": "lat", "latreco": "lat",
    "long": "lon", "lon": "lon", "lng": "lon", "longitude": "lon", "longitud": "lon", "x": "lon", "coordx": "lon",
    "longitudentrega": "lon", "longitudentrego": "lon", "longitudreco": "lon", "lonreco": "lon",

    # time fields
    "fecha": "fecha", "fechavisita": "fecha", "fechahora": "fecha",
    "horaminuto": "horaminuto", "hora": "horaminuto", "horavisita": "horaminuto",

    # route id
    "ruta": "ruta", "idruta": "ruta", "idderuta": "ruta", "rutaid": "ruta",

    # date components
    "mes": "mes", "month": "mes",
    "dia": "dia", "day": "dia",
    "ano": "ano", "año": "ano", "year": "ano",

    # workload
    "piezas": "piezas", "pzs": "piezas", "pzs.": "piezas", "pza": "piezas", "pzas": "piezas",
    "paquetes": "piezas", "paquete": "piezas", "pieces": "piezas", "piece": "piezas",

    # informational metrics (Fix10)
    "servicio": "servicio", "servicios": "servicio",
    "tarifa": "tarifa", "tarifas": "tarifa", "importe": "tarifa", "monto": "tarifa",
    "tipocodigo": "tipocodigo", "tipo_codigo": "tipocodigo", "tipocod": "tipocodigo",
}


def _strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def normalize_headers(df: pd.DataFrame) -> pd.DataFrame:
    """Aggressively normalize headers: trim, remove BOM, remove accents, drop whitespace/_/- and lowercase."""
    cols = []
    for c in df.columns:
        c2 = str(c).strip()
        c2 = c2.replace("\ufeff", "")
        # fix common mojibake
        c2 = c2.replace("Ã±", "ñ").replace("AÃ±o", "Año").replace("aÃ±o", "año")
        c2 = _strip_accents(c2)
        c2 = re.sub(r"[\s_\-\/\\\.]+", "", c2).lower()
        cols.append(c2)
    out = df.copy()
    out.columns = cols
    return out


def map_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out = out.rename(columns={c: COMMON_COLMAP.get(c, c) for c in out.columns})
    return out


def _sniff_delimiter(line: str) -> str:
    seps = [';', ',', '\t', '|']
    best, best_cols = ';', 0
    for sep in seps:
        cols = line.split(sep)
        if len(cols) > best_cols:
            best_cols = len(cols)
            best = sep
    return best


def _infer_csv_params(path: Path) -> Tuple[str, str]:
    raw = path.read_bytes()
    encodings = ["utf-8-sig", "utf-8", "cp1252", "latin1"]
    for enc in encodings:
        try:
            head = raw[:4096].decode(enc, errors="strict")
            first = head.splitlines()[0] if head.splitlines() else ""
            sep = _sniff_delimiter(first)
            return sep, enc
        except Exception:
            continue
    head = raw[:4096].decode("latin1", errors="ignore")
    first = head.splitlines()[0] if head.splitlines() else ""
    sep = _sniff_delimiter(first)
    return sep, "latin1"


def _parse_hm_series(s: pd.Series) -> pd.Series:
    """Normalize time strings to HH:MM (best-effort)."""
    s2 = s.astype(str).str.strip()
    s2 = s2.str.replace(".", ":", regex=False).str.replace(";", ":", regex=False)
    out = pd.Series([None] * len(s2), index=s2.index, dtype=object)

    # HH:MM
    m = s2.str.match(r"^(\d{1,2}):(\d{1,2})$")
    if m.any():
        parts = s2[m].str.split(":", expand=True)
        hh = pd.to_numeric(parts[0], errors="coerce")
        mm = pd.to_numeric(parts[1], errors="coerce")
        good = (hh.between(0, 23)) & (mm.between(0, 59))
        out.loc[m] = (hh.fillna(0).astype(int).astype(str).str.zfill(2) + ":" + mm.fillna(0).astype(int).astype(str).str.zfill(2)).where(good, None)

    # 3-4 digit HHMM
    m2 = s2.str.match(r"^(\d{3,4})$")
    if m2.any():
        v = s2[m2]
        hh = pd.to_numeric(v.str.slice(0, -2), errors="coerce")
        mm = pd.to_numeric(v.str.slice(-2), errors="coerce")
        good = (hh.between(0, 23)) & (mm.between(0, 59))
        out.loc[m2] = (hh.fillna(0).astype(int).astype(str).str.zfill(2) + ":" + mm.fillna(0).astype(int).astype(str).str.zfill(2)).where(good, None)

    return out


def parse_time_fields(df: pd.DataFrame) -> pd.DataFrame:
    """Create fecha_dt, hm_norm, ts, year, month. Works with either fecha or ano/mes/dia."""
    out = df.copy()

    # fecha_dt
    if "fecha" in out.columns:
        out["fecha_dt"] = pd.to_datetime(out["fecha"], dayfirst=True, errors="coerce")
    else:
        out["fecha_dt"] = pd.NaT

    if out["fecha_dt"].isna().mean() > 0.5:
        # fallback from ano/mes/dia
        if all(c in out.columns for c in ["ano", "mes", "dia"]):
            y = pd.to_numeric(out["ano"], errors="coerce")
            m = pd.to_numeric(out["mes"], errors="coerce")
            d = pd.to_numeric(out["dia"], errors="coerce")
            out["fecha_dt"] = pd.to_datetime(dict(year=y, month=m, day=d), errors="coerce")

    # hm_norm + ts
    if "horaminuto" in out.columns:
        hm = _parse_hm_series(out["horaminuto"])
        out["hm_norm"] = hm
        base = pd.to_datetime(out["fecha_dt"], errors="coerce")
        hh = pd.to_numeric(hm.fillna("00:00").str.slice(0, 2), errors="coerce").fillna(0).astype(int)
        mm = pd.to_numeric(hm.fillna("00:00").str.slice(3, 5), errors="coerce").fillna(0).astype(int)
        out["ts"] = base + pd.to_timedelta(hh, unit="h") + pd.to_timedelta(mm, unit="m")
    else:
        out["hm_norm"] = None
        out["ts"] = pd.to_datetime(out["fecha_dt"], errors="coerce")

    out["hour"] = out["ts"].dt.hour
    out["year"] = out["ts"].dt.year
    out["month"] = out["ts"].dt.month
    out["day"] = out["ts"].dt.day
    return out


def read_csv_best_effort(path: Path) -> pd.DataFrame:
    """Read the full CSV (best-effort). Use iter_csv_best_effort for chunked ingestion."""
    sep, enc = _infer_csv_params(path)
    df = pd.read_csv(path, sep=sep, encoding=enc, encoding_errors="replace", dtype=str, on_bad_lines="skip")
    df = normalize_headers(df)
    df = map_columns(df)
    df = parse_time_fields(df)
    return df


def iter_csv_best_effort(path: Path, chunksize: int = 200_000) -> Generator[pd.DataFrame, None, None]:
    """Yield standardized chunks (best-effort)."""
    sep, enc = _infer_csv_params(path)
    reader = pd.read_csv(
        path, sep=sep, encoding=enc, encoding_errors="replace", dtype=str, on_bad_lines="skip",
        chunksize=chunksize,
    )
    for chunk in reader:
        chunk = normalize_headers(chunk)
        chunk = map_columns(chunk)
        chunk = parse_time_fields(chunk)
        yield chunk


def scan_folder_files(folder: Path) -> Tuple[List[Path], List[Path]]:
    """Return (csv_files, non_csv_files)."""
    csvs, other = [], []
    if not folder.exists():
        return csvs, other
    for p in sorted(folder.iterdir()):
        if not p.is_file():
            continue
        if p.suffix.lower() == ".csv":
            csvs.append(p)
        else:
            other.append(p)
    return csvs, other


def list_csv_files(folder: Path) -> List[Path]:
    """Backwards-compatible: returns only CSVs."""
    csvs, _ = scan_folder_files(folder)
    return csvs
