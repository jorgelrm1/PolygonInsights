from __future__ import annotations

import base64
import re
from pathlib import Path
from typing import Any, Dict, Optional


def _file_to_data_url(path: Path, mime: str) -> Optional[str]:
    """Read a file and return a data: URL (base64)."""
    try:
        if not path.exists() or not path.is_file():
            return None
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{b64}"
    except Exception:
        return None


def _first_hex(s: str) -> Optional[str]:
    m = re.search(r"#([0-9a-fA-F]{6})", s)
    return f"#{m.group(1)}" if m else None


def _extract_qss_color(qss: str, selector: str, prop: str) -> Optional[str]:
    """Best-effort selector/property parse from a small QSS file."""
    try:
        # selector { ... prop: VALUE; ... }
        pattern = re.compile(rf"{re.escape(selector)}\s*\{{[^}}]*?{re.escape(prop)}\s*:\s*([^;}}]+)", re.DOTALL)
        m = pattern.search(qss)
        if not m:
            return None
        raw = m.group(1).strip()
        # normalize common values to hex if possible
        if raw.lower() in ("white", "#fff", "#ffffff"):
            return "#ffffff"
        if raw.lower() in ("black", "#000", "#000000"):
            return "#000000"
        hx = _first_hex(raw)
        return hx or raw
    except Exception:
        return None


def extract_theme_from_qss(qss_path: Path) -> Dict[str, str]:
    """Extract a small color palette from the shipped Qt stylesheet."""
    theme: Dict[str, str] = {}
    try:
        if not qss_path.exists():
            return theme
        qss = qss_path.read_text(encoding="utf-8", errors="ignore")

        bg = _extract_qss_color(qss, "QMainWindow", "background")
        primary = _extract_qss_color(qss, "QPushButton", "background")
        primary_hover = _extract_qss_color(qss, "QPushButton:hover", "background")
        border = _extract_qss_color(qss, "QGroupBox", "border")
        # border may return '1px solid #xxxxxx' -> take first hex
        if border:
            border = _first_hex(border) or border
        text = _extract_qss_color(qss, "QGroupBox::title", "color")
        panel_bg = _extract_qss_color(qss, "QGroupBox", "background")
        if panel_bg and panel_bg.lower() == "white":
            panel_bg = "#ffffff"
        muted = _extract_qss_color(qss, "QPlainTextEdit", "color")

        if bg:
            theme["bg"] = bg
        if panel_bg:
            theme["panel_bg"] = panel_bg
        if text:
            theme["text"] = text
        if border:
            theme["border"] = border
        if primary:
            theme["primary"] = primary
        if primary_hover:
            theme["primary_hover"] = primary_hover
        if muted:
            theme["muted"] = muted
    except Exception:
        return theme
    return theme


def build_branding_assets(settings: Any, logger: Any = None) -> Dict[str, Any]:
    """Build branding assets for HTML map.

    - logo_data_url: PNG/SVG logo to place before 'Explorer'
    - favicon_data_url: favicon.ico
    - theme: palette extracted from assets/style.qss

    This function is intentionally defensive: missing assets should never crash the app.
    """
    try:
        app_dir = Path(__file__).resolve().parent.parent
        inputs = app_dir / "Inputs"
        assets_dir = app_dir / "assets"

        # Logo candidates (user can drop-in their official file)
        logo_candidates = [
            inputs / "M Logo.png",
            inputs / "miebach_logo.png",
            inputs / "miebach_logo.svg",
            assets_dir / "miebach_logo.png",
            assets_dir / "miebach_logo.svg",
        ]
        logo_path = next((p for p in logo_candidates if p.exists()), None)

        # Favicon candidates
        fav_candidates = [
            inputs / "favicon.ico",
            assets_dir / "favicon.ico",
        ]
        fav_path = next((p for p in fav_candidates if p.exists()), None)

        # Theme from Qt stylesheet
        qss_candidates = [
            assets_dir / "style.qss",
            app_dir / "assets" / "style.qss",
        ]
        qss_path = next((p for p in qss_candidates if p.exists()), None)
        theme = extract_theme_from_qss(qss_path) if qss_path else {}

        logo_data_url = None
        if logo_path:
            if logo_path.suffix.lower() == ".svg":
                logo_data_url = _file_to_data_url(logo_path, "image/svg+xml")
            else:
                logo_data_url = _file_to_data_url(logo_path, "image/png")

        fav_data_url = _file_to_data_url(fav_path, "image/x-icon") if fav_path else None

        out: Dict[str, Any] = {
            "logo_data_url": logo_data_url,
            "favicon_data_url": fav_data_url,
            "theme": theme,
        }

        # Helpful hint in logs (no crash)
        if logger is not None:
            try:
                if not logo_data_url:
                    logger.info("Branding: no logo found. Put Inputs/M Logo.png (or Inputs/miebach_logo.png) to show it in the HTML map.")
                if not fav_data_url:
                    logger.info("Branding: no favicon found. Put Inputs/favicon.ico to use it in the HTML map.")
            except Exception:
                pass

        return out
    except Exception as e:
        if logger is not None:
            try:
                logger.warn(f"Branding asset build failed; continuing. Reason: {e}")
            except Exception:
                pass
        return {"logo_data_url": None, "favicon_data_url": None, "theme": {}}
