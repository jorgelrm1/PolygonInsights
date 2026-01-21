from __future__ import annotations

from pathlib import Path
from typing import Optional, Dict, Any, List

import pandas as pd
import geopandas as gpd

import matplotlib
matplotlib.use("Agg")  # headless backend for worker thread
import matplotlib.pyplot as plt

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader


def create_static_map_png(
    aoi: gpd.GeoDataFrame,
    polygons: Optional[gpd.GeoDataFrame],
    benchmark: Optional[gpd.GeoDataFrame],
    out_png: Path,
) -> None:
    """Lightweight static map snapshot for the PDF."""
    fig, ax = plt.subplots(figsize=(8, 8))
    try:
        aoi.boundary.plot(ax=ax, linewidth=2)
    except Exception:
        pass
    if benchmark is not None and len(benchmark):
        try:
            benchmark.boundary.plot(ax=ax, linewidth=1.5, linestyle="--")
        except Exception:
            pass
    if polygons is not None and len(polygons):
        try:
            polygons.boundary.plot(ax=ax, linewidth=1.5)
        except Exception:
            pass
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def _safe_num(v: Any, default: float = 0.0) -> float:
    try:
        x = float(v)
        if x != x:  # NaN
            return default
        return x
    except Exception:
        return default


def create_pdf_summary(
    out_pdf: Path,
    kpis: Dict[str, str],
    top_over: pd.DataFrame,
    top_under: pd.DataFrame,
    map_png: Optional[Path] = None,
    timeframes: Optional[List[Dict[str, str]]] = None,
    speed_model: Optional[Any] = None,
) -> None:
    """Generate a lightweight PDF summary.

    Notes:
      - This is intentionally simple (Phase 8).
      - It tolerates missing columns and empty tables.
    """
    c = canvas.Canvas(str(out_pdf), pagesize=letter)
    width, height = letter

    # ---- Page 1: KPIs + snapshot ----
    y = height - 40
    c.setFont("Helvetica-Bold", 16)
    c.drawString(40, y, "Polygon Generator Summary")
    y -= 22

    c.setFont("Helvetica", 10)
    for k, v in (kpis or {}).items():
        c.drawString(40, y, f"{k}: {v}")
        y -= 14
        if y < 330:
            break

    # Speed model quick table
    if speed_model is not None:
        try:
            src = getattr(speed_model, "source", "unknown")
            speed_by_hour = getattr(speed_model, "speed_by_hour", {}) or {}
            c.drawString(40, y, f"Speed model: {src}")
            y -= 14
            c.setFont("Helvetica", 9)
            rows = []
            for h in sorted(speed_by_hour.keys()):
                rows.append(f"{int(h):02d}:00={_safe_num(speed_by_hour[h], 0.0):.1f} km/h")
            if rows:
                line = ""
                for r in rows:
                    if len(line) + len(r) + 3 > 80:
                        c.drawString(55, y, line.rstrip(", "))
                        y -= 12
                        line = ""
                    line += r + ", "
                if line.strip():
                    c.drawString(55, y, line.rstrip(", "))
                    y -= 12
            c.setFont("Helvetica", 10)
        except Exception:
            pass

    # Timeframes list (first ~20)
    if timeframes:
        try:
            c.drawString(40, y, f"Timeframes exported: {len(timeframes)}")
            y -= 14
            c.setFont("Helvetica", 9)
            for tf in timeframes[:20]:
                c.drawString(55, y, f"- {tf.get('label', tf.get('id',''))}")
                y -= 11
                if y < 280:
                    break
            c.setFont("Helvetica", 10)
        except Exception:
            pass

    if map_png and map_png.exists():
        try:
            c.drawImage(
                ImageReader(str(map_png)),
                40,
                240,
                width=520,
                height=520,
                preserveAspectRatio=True,
                mask="auto",
            )
        except Exception:
            pass

    c.showPage()

    # ---- Page 2: Overloaded ----
    c.setFont("Helvetica-Bold", 12)
    c.drawString(40, height - 40, "Top 10 Overloaded Polygons (by total minutes)")
    c.setFont("Helvetica", 9)
    y = height - 60
    if top_over is None or top_over.empty:
        c.drawString(40, y, "No data.")
    else:
        for _, row in top_over.head(10).iterrows():
            sid = row.get("seed_id", "")
            util = _safe_num(row.get("utilization_pct", row.get("utilization", 0.0)), 0.0)
            tot = _safe_num(row.get("total_min", 0.0), 0.0)
            c.drawString(40, y, f"seed_id={sid} | utilization={int(round(util))}% | total_min={int(round(tot))}")
            y -= 12
            if y < 60:
                break
    c.showPage()

    # ---- Page 3: Underutilized ----
    c.setFont("Helvetica-Bold", 12)
    c.drawString(40, height - 40, "Top 10 Underutilized Polygons (by utilization)")
    c.setFont("Helvetica", 9)
    y = height - 60
    if top_under is None or top_under.empty:
        c.drawString(40, y, "No data.")
    else:
        for _, row in top_under.head(10).iterrows():
            sid = row.get("seed_id", "")
            util = _safe_num(row.get("utilization_pct", row.get("utilization", 0.0)), 0.0)
            tot = _safe_num(row.get("total_min", 0.0), 0.0)
            c.drawString(40, y, f"seed_id={sid} | utilization={int(round(util))}% | total_min={int(round(tot))}")
            y -= 12
            if y < 60:
                break

    c.save()
