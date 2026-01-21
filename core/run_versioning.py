from __future__ import annotations

"""Run Versioning (Step 4).

Creates a stable RunID for each execution and a deterministic output folder
structure so downstream modules (e.g., Route Planner) can load the exact context.

RunID format:
  YYYYMMDD_vN

Where N increments if a run with the same date already exists.

This module intentionally keeps logic dependency-free and Windows-path friendly.
"""

import json
import re
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


_RUN_RE = re.compile(r"^(?P<date>\d{8})_v(?P<v>\d+)$")


def _now_datestr() -> str:
    return datetime.now().strftime("%Y%m%d")


def next_run_id(output_base: Path, date_str: Optional[str] = None) -> str:
    """Return the next available run id under output_base."""
    base = Path(output_base)
    base.mkdir(parents=True, exist_ok=True)
    d = date_str or _now_datestr()
    max_v = 0
    try:
        for child in base.iterdir():
            if not child.is_dir():
                continue
            m = _RUN_RE.match(child.name)
            if not m:
                continue
            if m.group("date") != d:
                continue
            try:
                max_v = max(max_v, int(m.group("v")))
            except Exception:
                continue
    except Exception:
        pass
    return f"{d}_v{max_v + 1}"


def ensure_run_dir(output_base: Path, run_id: str) -> Path:
    out = Path(output_base) / str(run_id)
    out.mkdir(parents=True, exist_ok=True)
    return out


def json_safe(obj: Any) -> Any:
    """Convert an object into something JSON-serializable."""
    if obj is None:
        return None
    if isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (list, tuple, set)):
        return [json_safe(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if is_dataclass(obj):
        return json_safe(asdict(obj))
    # pandas Timestamp / numpy scalars
    try:
        import pandas as pd
        if isinstance(obj, pd.Timestamp):
            return obj.isoformat()
    except Exception:
        pass
    try:
        import numpy as np
        if isinstance(obj, (np.integer, np.int64)):
            return int(obj)
        if isinstance(obj, (np.floating, np.float64)):
            return float(obj)
    except Exception:
        pass
    return str(obj)


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path = Path(path)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def build_run_context(
    *,
    run_id: str,
    status: str,
    settings: Any,
    inputs: Dict[str, Any],
    parquet_manifests: Dict[str, Any],
    exclusions: Dict[str, Any],
    outputs: Dict[str, Any],
    started_at: Optional[str] = None,
    finished_at: Optional[str] = None,
) -> Dict[str, Any]:
    ctx = {
        "run_id": run_id,
        "status": status,
        "started_at": started_at,
        "finished_at": finished_at,
        "settings": json_safe(settings),
        "inputs": json_safe(inputs),
        "parquet_manifests": json_safe(parquet_manifests),
        "exclusions": json_safe(exclusions),
        "outputs": json_safe(outputs),
    }
    return ctx
