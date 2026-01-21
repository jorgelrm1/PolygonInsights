from __future__ import annotations

from pathlib import Path
from typing import Dict, Any
import json


def export_leaflet_html(template_path: Path, out_html: Path, app_data: Dict[str, Any]) -> None:
    """Export a Leaflet HTML using the shared template.

    We inject the JSON into both window.__APP_DATA__ and a legacy __APP_DATA__ variable,
    because different template versions may reference either.
    """
    tpl = template_path.read_text(encoding="utf-8")
    injected = (
        "<script>\n"
        "window.__APP_DATA__ = " + json.dumps(app_data) + ";\n"
        "var __APP_DATA__ = window.__APP_DATA__;\n"
        "</script>\n"
    )

    if '<div id="map"></div>' in tpl:
        pre, post = tpl.split('<div id="map"></div>', 1)
        out = pre + '<div id="map"></div>\n' + injected + post
    else:
        out = injected + tpl

    out_html.write_text(out, encoding="utf-8")
