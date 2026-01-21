from __future__ import annotations

import sys
import os
import json
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PySide6.QtCore import Qt, QThread, Signal, QObject, QUrl, QSize, QTimer
from PySide6.QtGui import QIcon, QPalette, QColor
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QSplitter,
    QTabWidget, QGroupBox, QLabel, QPushButton, QFileDialog, QLineEdit,
    QSpinBox, QDoubleSpinBox, QComboBox, QListWidget, QListWidgetItem,
    QPlainTextEdit, QMessageBox, QFormLayout, QCheckBox, QFrame, QGridLayout,
    QProgressBar, QRadioButton, QButtonGroup, QScrollArea, QToolButton
)
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWebEngineCore import QWebEngineSettings, QWebEngineProfile

from core.pipeline import AppSettings, ModeSettings, run_polygon_generator, Cancelled
from core.speed_model import HOURS
from core.timeframes import TimeframePlan

APP_DIR = Path(__file__).resolve().parent
ASSETS = APP_DIR / "assets"


# === Map template UI patcher (idempotent) ===
# PG_PATCH_UI_V1

def _file_to_data_uri(path: Path, mime: str) -> str:
    try:
        b = path.read_bytes()
        import base64
        return f"data:{mime};base64," + base64.b64encode(b).decode('ascii')
    except Exception:
        return ""


def _ensure_map_template_patched() -> None:
    """Patch assets/map_template.html for:
      - Leaflet zoom control to top-right
      - Responsive Explorer panel (collapsed by default on narrow viewports)
      - White/green (Miebach) look and feel
      - Logo in Explorer header + favicon

    We do this here (in main_app.py) so users can drop-in a single file update.
    """
    try:
        import re
        tpl = ASSETS / "map_template.html"
        if not tpl.exists():
            return

        html = tpl.read_text(encoding="utf-8")
        if "PG_PATCH_UI_V1" in html:
            return

        inputs = APP_DIR / "Inputs"
        logo = inputs / "M Logo.png"
        fav = inputs / "favicon.ico"
        logo_uri = _file_to_data_uri(logo, "image/png")
        fav_uri = _file_to_data_uri(fav, "image/x-icon")

        # 1) Favicon
        if fav_uri and "rel=\"icon\"" not in html:
            html = re.sub(
                r"(<title>.*?</title>)",
                r"\\1\n    <link rel=\"icon\" type=\"image/x-icon\" href=\"" + fav_uri + r"\">",
                html,
                flags=re.DOTALL,
            )

        # 2) Explorer header logo
        if logo_uri:
            html = html.replace(
                "<h3>Explorer</h3>",
                "<h3 class=\"pg-explorer-title\"><img class=\"pg-logo\" src=\"" + logo_uri + "\" alt=\"M\">Explorer</h3>",
                1,
            )

        # 3) Add CSS overrides
        css_patch = """
/* PG_PATCH_UI_V1 */
:root {{ --pg-accent: #00A99D; }}
body {{ background: #ffffff !important; }}
.custom-panel h3, .custom-panel b {{ color: var(--pg-accent) !important; }}
.custom-panel input[type=\"checkbox\"],
.custom-panel input[type=\"radio\"] {{ accent-color: var(--pg-accent); }}
.custom-panel label {{ user-select: none; }}
.pg-explorer-title {{ display:flex; align-items:center; gap:8px; }}
.pg-logo {{ width:18px; height:18px; border-radius:4px; }}

/* Toggle button (hamburger) */
.pg-panel-toggle {{
  position: absolute;
  top: 20px;
  left: 20px;
  z-index: 2000;
  width: 36px;
  height: 36px;
  border-radius: 10px;
  background: rgba(255,255,255,0.95);
  border: 1px solid rgba(0,0,0,0.10);
  display: flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  font-size: 18px;
  box-shadow: 0 6px 16px rgba(0,0,0,0.10);
}}
.pg-panel-toggle:hover {{ background: rgba(255,255,255,1.0); }}

/* Ensure zoom controls live top-right */
.leaflet-control-zoom {{
  right: 20px !important;
  left: auto !important;
}}
"""

        # append inside first <style>...</style>
        if "</style>" in html:
            html = html.replace("</style>", css_patch + "\n</style>", 1)

        # 4) JS patch: move zoom control + responsive panel toggle
        # Insert inside initMap() after map creation
        html = html.replace(
            'map = L.map("map", { preferCanvas: true });',
            'map = L.map("map", { preferCanvas: true });\n      try { if (map && map.zoomControl) { map.zoomControl.setPosition("topright"); } } catch(e) {}',
            1,
        )

        # Insert toggle logic right after panel.addTo(map);
        toggle_js = """
      // PG_PATCH_UI_V1: responsive Explorer panel (collapsed by default on narrow viewports)
      try {{
        const rootPanel = document.querySelector('.leaflet-control.custom-panel');
        if (rootPanel) {{
          const btn = document.createElement('div');
          btn.className = 'pg-panel-toggle';
          btn.setAttribute('title','Toggle Explorer');
          btn.innerHTML = '&#9776;';
          document.body.appendChild(btn);

          let collapsed = (window.innerWidth < 1100);
          const apply = () => {{
            rootPanel.style.display = collapsed ? 'none' : 'block';
          }};
          apply();

          btn.addEventListener('click', () => {{
            collapsed = !collapsed;
            apply();
          }});

          window.addEventListener('resize', () => {{
            // Only auto-collapse when becoming narrow. Don't auto-open.
            if (window.innerWidth < 1100) {{
              collapsed = true;
              apply();
            }}
          }});
        }}
      }} catch(e) {{ console.warn('PG panel toggle failed', e); }}
"""

        if "panel.addTo(map);" in html:
            html = html.replace("panel.addTo(map);", "panel.addTo(map);\n" + toggle_js, 1)

        tpl.write_text(html, encoding="utf-8")
    except Exception:
        # Never block the UI if patching fails
        return
INPUTS = APP_DIR / "Inputs"

# --- MIEBACH PALETTE (LIGHT VERSION) ---
UI_PALETTES = {
    "miebach": {
        "bg": "#ffffff",         # Main background
        "card": "#ffffff",       # Panel background
        "text": "#1b262c",       # Text
        "accent": "#00bfa5",     # Brand teal
        "accent_text": "#ffffff",
        "action": "#ff6e40",     # Action orange
        "input": "#ffffff",
        "border": "#cfd8dc",
    }
}

MAP_OPTIONS = {
    "Standard Light":           {"ui": "miebach", "map_id": "light"},
    "City Roads (White/Black)": {"ui": "miebach", "map_id": "cityroads"},
    "Dark Mode":                {"ui": "miebach", "map_id": "dark"},
    "Pretty Maps":              {"ui": "miebach", "map_id": "pretty"},
}


class Worker(QObject):
    progress = Signal(int)
    step = Signal(int, str, str)
    log = Signal(str)
    finished = Signal(dict)
    failed = Signal(str)

    def __init__(self, settings: AppSettings):
        super().__init__()
        self.settings = settings
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            result = run_polygon_generator(
                self.settings,
                progress_cb=lambda v: self.progress.emit(v),
                step_cb=lambda i, n, s: self.step.emit(i, n, s),
                cancel_flag=lambda: self._cancel,
                ui_log_cb=lambda line: self.log.emit(line),
            )
            self.finished.emit(result)
        except Cancelled:
            self.failed.emit("Cancelled by user.")
        except Exception as e:
            self.failed.emit(f"Failed: {e}\n\n{traceback.format_exc()}")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Polygon Insights by Miebach")
        self.resize(1600, 1000)

        # App icon (expected in Inputs/ alongside main_app.py)
        try:
            ico = INPUTS / "favicon.ico"
            if not ico.exists():
                ico = ASSETS / "favicon.ico"
            if ico.exists():
                self.setWindowIcon(QIcon(str(ico)))
        except Exception:
            pass

        # WebEngine cache for smooth map experience
        try:
            cache_root = (APP_DIR / "outputs" / "_web_cache").resolve()
            cache_root.mkdir(parents=True, exist_ok=True)
            prof = QWebEngineProfile.defaultProfile()
            prof.setCachePath(str(cache_root))
            prof.setPersistentStoragePath(str(cache_root))
        except Exception:
            pass

        # Base QSS (optional) + dynamic palette injected in apply_style()
        try:
            self.qss_template = (ASSETS / "style.qss").read_text(encoding="utf-8")
        except Exception:
            self.qss_template = ""

        self.worker_thread: Optional[QThread] = None
        self.worker: Optional[Worker] = None
        self.last_result: Optional[dict] = None

        self._build_immersive_ui()
        self._init_steps()

        # Apply initial theme + load map
        QTimer.singleShot(100, lambda: self.apply_style("Standard Light"))
        self._load_map_blank()

    # ---------- UI helpers ----------
    def _groupbox(self, title: str) -> QGroupBox:
        gb = QGroupBox(title)
        gb.setLayout(QVBoxLayout())
        return gb

    def _btn(self, text: str, fn):
        b = QPushButton(text)
        b.clicked.connect(fn)
        return b

    def _row_with_btn(self, widget, btn):
        row = QWidget()
        l = QHBoxLayout(row)
        l.setContentsMargins(0, 0, 0, 0)
        l.addWidget(widget)
        l.addWidget(btn)
        return row

    def _scroll(self, page: QWidget) -> QScrollArea:
        """Wrap a tab page in a scroll area so the UI can fit on smaller screens."""
        sa = QScrollArea()
        sa.setWidgetResizable(True)
        sa.setFrameShape(QFrame.Shape.NoFrame)
        sa.setWidget(page)
        return sa

    # ---------- Theming ----------
    def apply_style(self, style_name: str):
        """Apply an app palette + small QSS overrides, and switch the Leaflet basemap."""
        if style_name not in MAP_OPTIONS:
            return
        config = MAP_OPTIONS[style_name]
        theme = UI_PALETTES[config["ui"]]

        app = QApplication.instance()
        pal = QPalette()
        pal.setColor(QPalette.Window, QColor(theme["bg"]))
        pal.setColor(QPalette.Base, QColor(theme["card"]))
        pal.setColor(QPalette.AlternateBase, QColor(theme["input"]))
        pal.setColor(QPalette.Text, QColor(theme["text"]))
        pal.setColor(QPalette.Button, QColor(theme["action"]))
        pal.setColor(QPalette.ButtonText, QColor(theme["accent_text"]))
        pal.setColor(QPalette.Highlight, QColor(theme["accent"]))
        pal.setColor(QPalette.HighlightedText, QColor(theme["accent_text"]))
        pal.setColor(QPalette.Midlight, QColor(theme["border"]))
        app.setPalette(pal)

        extra_qss = f"""
            /* PG_PATCH_UI_V1 Qt polish */
            QSplitter::handle {{ background: {theme['border']}; width: 1px; }}
            QMainWindow, QWidget {{ background: {theme['bg']}; }}
            QScrollArea {{ background: {theme['bg']}; border: 0px; }}

            QTabWidget::pane {{ border: 0px; }}
            QTabBar::tab {{
                background: {theme['bg']};
                color: {theme['text']};
                border: 1px solid {theme['border']};
                border-bottom: 0px;
                border-top-left-radius: 8px;
                border-top-right-radius: 8px;
                padding: 6px 12px;
                margin-right: 4px;
            }}
            QTabBar::tab:selected {{
                background: {theme['accent']};
                color: {theme['accent_text']};
                border: 1px solid {theme['accent']};
            }}
            QTabBar::tab:!selected {{ margin-top: 2px; }}

            QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
                border: 1px solid {theme['border']};
                background: {theme['input']};
                color: {theme['text']};
                border-radius: 8px;
                padding: 4px 8px;
            }}
            QComboBox::drop-down {{ border: 0px; }}

            QLabel {{ color: {theme['text']}; }}

            QGroupBox {{
                border: 1px solid {theme['border']};
                margin-top: 1.5em;
                border-radius: 10px;
                background: {theme['bg']};
            }}
            QGroupBox::title {{ color: {theme['accent']}; font-weight: 700; }}

            /* Checkboxes / radios - use built-in accent without hiding the mark */
            QCheckBox::indicator, QRadioButton::indicator {{ width: 18px; height: 18px; }}
            QCheckBox, QRadioButton {{ spacing: 8px; }}

            QPushButton:checked, QToolButton:checked {{
                background: {theme['accent']};
                color: {theme['accent_text']};
            }}

            QProgressBar {{
                border: 1px solid {theme['border']};
                border-radius: 10px;
                text-align: center;
                height: 18px;
                background: {theme['bg']};
            }}
            QProgressBar::chunk {{ border-radius: 10px; }}
        """
        self.setStyleSheet(self.qss_template + extra_qss)

        # Keep combo in sync
        if hasattr(self, "style_combo") and self.style_combo.currentText() != style_name:
            self.style_combo.blockSignals(True)
            self.style_combo.setCurrentText(style_name)
            self.style_combo.blockSignals(False)

        # Switch Leaflet basemap
        if hasattr(self, "web") and self.web is not None:
            js = f"if(window.setMapStyle) window.setMapStyle('{config['map_id']}');"
            self.web.page().runJavaScript(js)

    # ---------- Build UI (immersive / overlay) ----------
    def _build_immersive_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        self.main_layout = QGridLayout(central)
        self.main_layout.setContentsMargins(0, 0, 0, 0)

        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.setHandleWidth(1)
        self.splitter.setChildrenCollapsible(False)

        # --- Sidebar ---
        self.sidebar = QFrame()
        self.sidebar.setStyleSheet("border-right: 1px solid palette(midlight); background: palette(window);")
        inner = QVBoxLayout(self.sidebar)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.setSpacing(0)

        # Header
        header = QWidget()
        header.setStyleSheet("background: palette(window); border-bottom: 1px solid palette(midlight);")
        hl = QHBoxLayout(header)
        hl.setContentsMargins(72, 10, 16, 10)
        hl.setSpacing(10)
        title_box = QVBoxLayout(); title_box.setSpacing(2); title_box.setContentsMargins(0, 0, 0, 0)
        lbl_main = QLabel("Polygon Insights")
        lbl_main.setStyleSheet("font-size: 18px; font-weight: 800; color: palette(text);")
        lbl_sub = QLabel("by Miebach")
        lbl_sub.setStyleSheet("font-size: 11px; font-weight: 500; color: palette(midlight);")
        title_box.addWidget(lbl_main)
        title_box.addWidget(lbl_sub)
        hl.addLayout(title_box)
        hl.addStretch(1)

        self.style_combo = QComboBox()
        self.style_combo.setFixedWidth(170)
        for name in MAP_OPTIONS.keys():
            self.style_combo.addItem(name)
        self.style_combo.currentTextChanged.connect(self.apply_style)
        hl.addWidget(self.style_combo)
        inner.addWidget(header)

        # Tabs
        self.tabs = QTabWidget()
        inner.addWidget(self.tabs, 1)

        # Build tabs (keep official content/fields; only re-skin / re-layout)
        self._build_tab_data()
        self._build_tab_filters()
        self._build_tab_aggregation()
        self._build_tab_speeds()
        self._build_tab_params()
        self._build_tab_timeframes()
        self._build_tab_hubs()
        self._build_tab_run_export()
        self._build_tab_inspector()
        self._build_tab_summary()
        self._build_tab_logs()

        # Footer actions
        footer = QFrame()
        fl = QVBoxLayout(footer)
        fl.setContentsMargins(20, 10, 20, 20)

        self.btn_run = QPushButton("RUN GENERATOR")
        self.btn_run.setMinimumHeight(50)
        self.btn_run.setCursor(Qt.PointingHandCursor)
        self.btn_run.setStyleSheet(
            "QPushButton { background-color: #ff6e40; color: #fff; font-weight: 700; border-radius: 8px; font-size: 13px; border: none; }"
            "QPushButton:hover { background-color: #ff8a50; }"
        )

        self.btn_cancel = QPushButton("STOP")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.setCursor(Qt.PointingHandCursor)
        self.btn_cancel.setStyleSheet(
            "QPushButton { background: palette(midlight); color: #fff; border-radius: 8px; border: none; padding: 8px; }"
        )

        row_act = QHBoxLayout()
        row_act.addWidget(self.btn_run, 3)
        row_act.addWidget(self.btn_cancel, 1)
        fl.addLayout(row_act)

        self.progress = QProgressBar()
        self.progress.setFixedHeight(18)
        self.progress.setTextVisible(True)
        self.progress.setFormat("%p%")
        self.progress.setStyleSheet(
            "QProgressBar { border: 1px solid palette(mid); border-radius: 9px; background: palette(base); text-align: center; color: #0f172a; } "
            "QProgressBar::chunk { border-radius: 9px; background: #00bfa5; }"
        )
        fl.addWidget(self.progress)

        self.progress_label = QLabel("Ready")
        self.progress_label.setAlignment(Qt.AlignCenter)
        self.progress_label.setStyleSheet("font-size: 11px; opacity: 0.7; margin-top: 4px; color: palette(text);")
        fl.addWidget(self.progress_label)

        self.btn_export_html = QPushButton("View Map")
        self.btn_open_out = QPushButton("Open Folder")
        for b in (self.btn_export_html, self.btn_open_out):
            b.setEnabled(False)
            b.setCursor(Qt.PointingHandCursor)
            b.setStyleSheet(
                "QPushButton { background: #ffffff; border: 1px solid #cbd5e1; padding: 8px; color: #0f172a; border-radius: 8px; }"
                "QPushButton:hover:!disabled { background: #f1f5f9; }"
                "QPushButton:disabled { background: #f8fafc; color: #94a3b8; border-color: #e2e8f0; }"
            )
        row_lnk = QHBoxLayout()
        row_lnk.addWidget(self.btn_export_html)
        row_lnk.addWidget(self.btn_open_out)
        fl.addLayout(row_lnk)

        inner.addWidget(footer)

        # --- Map ---
        self.web = QWebEngineView()
        try:
            s = self.web.settings()
            s.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, True)
            s.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessFileUrls, True)
        except Exception:
            pass
        self.web.loadFinished.connect(self._sync_map_style)

        self.splitter.addWidget(self.sidebar)
        self.splitter.addWidget(self.web)

        half = self.width() // 2
        self.splitter.setSizes([half, half])

        self.main_layout.addWidget(self.splitter, 0, 0)

        # Floating logo toggle
        self.toggle_btn = QToolButton()
        self.toggle_btn.setFixedSize(54, 54)
        self.toggle_btn.setIconSize(QSize(36, 36))
        self.toggle_btn.setCursor(Qt.PointingHandCursor)
        logo_path = INPUTS / "M Logo.png"
        if logo_path.exists():
            self.toggle_btn.setIcon(QIcon(str(logo_path)))
        self.toggle_btn.setStyleSheet(
            "QToolButton { background-color: #ffffff; border: 1px solid #cfd8dc; border-radius: 12px; margin: 8px; }"
            "QToolButton:hover { background-color: #f1f5f9; border-color: #00bfa5; }"
        )
        self.toggle_btn.clicked.connect(self._toggle_sidebar)
        self.main_layout.addWidget(self.toggle_btn, 0, 0, Qt.AlignTop | Qt.AlignLeft)
        self.toggle_btn.raise_()

        # Wiring
        self.btn_run.clicked.connect(self.on_run)
        self.btn_cancel.clicked.connect(self.on_cancel)
        self.btn_export_html.clicked.connect(self.on_export_html)
        self.btn_open_out.clicked.connect(self.on_open_outdir)

    def _toggle_sidebar(self):
        visible = self.sidebar.isVisible()
        self.sidebar.setVisible(not visible)
        if not visible and self.splitter.sizes()[0] == 0:
            half = self.width() // 2
            self.splitter.setSizes([half, half])

    def _sync_map_style(self, ok: bool = True):
        # Re-apply current style after the map (re)loads, so the basemap matches the UI.
        try:
            self.apply_style(self.style_combo.currentText())
        except Exception:
            pass

    def _build_tab_data(self):
        w = QWidget()
        layout = QVBoxLayout(w)

        gb = self._groupbox("Data Sources")
        form = QFormLayout()
        gb.layout().addLayout(form)

        self.in_area = QLineEdit()
        self.in_del_folder = QLineEdit()
        self.in_pup_folder = QLineEdit()
        self.in_bench = QLineEdit()
        self.in_out_base = QLineEdit(str((APP_DIR / "outputs").resolve()))

        def pick_file(le: QLineEdit, title: str):
            p, _ = QFileDialog.getOpenFileName(self, title, "", "CSV files (*.csv)")
            if p:
                le.setText(p)

        def pick_folder(le: QLineEdit, title: str):
            p = QFileDialog.getExistingDirectory(self, title)
            if p:
                le.setText(p)

        form.addRow("AOI CSV:", self._row_with_btn(self.in_area, self._btn("Browse", lambda: pick_file(self.in_area, "Select Area.csv (AOI polygon)"))))
        form.addRow("Deliveries folder:", self._row_with_btn(self.in_del_folder, self._btn("Browse", lambda: pick_folder(self.in_del_folder, "Select Deliveries folder"))))
        form.addRow("Pickups folder:", self._row_with_btn(self.in_pup_folder, self._btn("Browse", lambda: pick_folder(self.in_pup_folder, "Select Pickups folder"))))
        form.addRow("Benchmark CSV:", self._row_with_btn(self.in_bench, self._btn("Browse", lambda: pick_file(self.in_bench, "Select Benchmark polygons CSV (optional)"))))
        form.addRow("Output base:", self._row_with_btn(self.in_out_base, self._btn("Browse", lambda: pick_folder(self.in_out_base, "Select Output base folder"))))


        # --- Territory sizing + time assumptions ---
        gb2 = QGroupBox("Territory sizing + time assumptions")
        f2 = QFormLayout(gb2)

        # Default: 12h shift with a realistic overhead buffer; user can adjust.
        # Fix11 defaults: 12h shift, overhead buffer in minutes (user requested 60m).
        self.overhead_min = QSpinBox(); self.overhead_min.setRange(0, 600); self.overhead_min.setValue(60)
        f2.addRow("Overhead buffer (minutes)", self.overhead_min)

        self.depart_hour = QSpinBox(); self.depart_hour.setRange(0, 23); self.depart_hour.setValue(7)
        f2.addRow("Hub departure hour (0-23)", self.depart_hour)

        # Fix11 defaults (from user): delivery=3m, pickup=4m
        self.service_del = QDoubleSpinBox(); self.service_del.setRange(0.0, 60.0); self.service_del.setDecimals(1); self.service_del.setValue(3.0)
        f2.addRow("Service time per stop (Delivery, min)", self.service_del)

        self.service_pup = QDoubleSpinBox(); self.service_pup.setRange(0.0, 60.0); self.service_pup.setDecimals(1); self.service_pup.setValue(4.0)
        f2.addRow("Service time per stop (Pickup, min)", self.service_pup)

        self.terr_per_route = QSpinBox(); self.terr_per_route.setRange(1, 10); self.terr_per_route.setValue(3)
        f2.addRow("Territories per route (stability)", self.terr_per_route)

        # Fix12: stem cap per leg (as % of shift).
        # Default requested: 10% of the 12h shift (72 minutes).
        self.stem_cap_pct = QDoubleSpinBox(); self.stem_cap_pct.setRange(0.0, 50.0); self.stem_cap_pct.setDecimals(1); self.stem_cap_pct.setValue(10.0)
        f2.addRow("Stem cap per leg (% of shift)", self.stem_cap_pct)

        # Fix9: time-balance band thresholds (percent-of-target shift minutes).
        band_row = QHBoxLayout()
        # Default balancing tolerance is ±10% around the 12h shift target (720m).
        # (Hard feasibility cap remains at 720m; this band is used to decide when to increase/decrease K.)
        self.band_low_pct = QSpinBox(); self.band_low_pct.setRange(50, 100); self.band_low_pct.setValue(90)
        self.band_high_pct = QSpinBox(); self.band_high_pct.setRange(100, 150); self.band_high_pct.setValue(110)
        band_row.addWidget(QLabel("Low"))
        band_row.addWidget(self.band_low_pct)
        band_row.addWidget(QLabel("%"))
        band_row.addSpacing(12)
        band_row.addWidget(QLabel("High"))
        band_row.addWidget(self.band_high_pct)
        band_row.addWidget(QLabel("%"))
        band_w = QWidget(); band_w.setLayout(band_row)
        f2.addRow("Time-balance band (% of target shift)", band_w)

        kmode_box = QGroupBox("Territory count (K)")
        km_lay = QVBoxLayout(kmode_box)

        # Territory count modes: only two remain.
        self.k_mode_demand = QRadioButton("Demand-based (default)")
        self.k_mode_bench = QRadioButton("Benchmark (use benchmark polygon count)")
        self.k_mode_demand.setChecked(True)

        bgk = QButtonGroup(self)
        bgk.addButton(self.k_mode_demand)
        bgk.addButton(self.k_mode_bench)

        km_lay.addWidget(self.k_mode_demand)
        km_lay.addWidget(self.k_mode_bench)

        self.grid_res = QSpinBox(); self.grid_res.setRange(50, 1000); self.grid_res.setValue(150)
        f2.addRow("Network Voronoi grid (meters)", self.grid_res)

        layout.addWidget(gb2)
        layout.addWidget(kmode_box)

        layout.addWidget(gb)
        layout.addStretch(1)
        self.tabs.addTab(self._scroll(w), "Data")

    def _build_tab_filters(self):
        w = QWidget()
        layout = QVBoxLayout(w)

        gb = self._groupbox("Time Filters (per-year months)")
        outer = QVBoxLayout()
        gb.layout().addLayout(outer)

        # Deliveries
        outer.addWidget(QLabel("Deliveries (Entrega)"))
        self.del_year_month_checks: Dict[Tuple[int, int], QCheckBox] = {}
        del_grid = QWidget()
        g = QGridLayout(del_grid)
        g.setContentsMargins(0, 0, 0, 0)

        years = [2023, 2024, 2025, 2026]
        # header row
        g.addWidget(QLabel("Year"), 0, 0)
        for m in range(1, 13):
            g.addWidget(QLabel(str(m)), 0, m)
        for r, y in enumerate(years, start=1):
            g.addWidget(QLabel(str(y)), r, 0)
            for m in range(1, 13):
                cb = QCheckBox("")
                self.del_year_month_checks[(y, m)] = cb
                g.addWidget(cb, r, m)

        outer.addWidget(del_grid)

        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)
        outer.addWidget(line)

        # Pickups
        outer.addWidget(QLabel("Pickups (Recolecta)"))
        self.pup_year_month_checks: Dict[Tuple[int, int], QCheckBox] = {}
        pup_grid = QWidget()
        g2 = QGridLayout(pup_grid)
        g2.setContentsMargins(0, 0, 0, 0)
        g2.addWidget(QLabel("Year"), 0, 0)
        for m in range(1, 13):
            g2.addWidget(QLabel(str(m)), 0, m)
        for r, y in enumerate(years, start=1):
            g2.addWidget(QLabel(str(y)), r, 0)
            for m in range(1, 13):
                cb = QCheckBox("")
                self.pup_year_month_checks[(y, m)] = cb
                g2.addWidget(cb, r, m)

        outer.addWidget(pup_grid)
        outer.addWidget(QLabel("Tip: If you leave everything unchecked, the app will default to using all months for 2024–2025."))

        layout.addWidget(gb)
        layout.addStretch(1)
        self.tabs.addTab(self._scroll(w), "Filters")

    def _build_tab_aggregation(self):
        w = QWidget()
        layout = QVBoxLayout(w)

        gb = self._groupbox("Aggregation & Capacity Metric")
        form = QFormLayout()
        gb.layout().addLayout(form)

        self.agg_del = QComboBox()
        self.agg_del.addItems(["One physical visit", "One physical visit + sum of pieces"])
        self.agg_pup = QComboBox()
        self.agg_pup.addItems(["One physical visit", "One physical visit + sum of pieces"])
        self.agg_mix = QComboBox()
        self.agg_mix.addItems(["One physical visit", "One physical visit + sum of pieces"])

        self.cap_del = QComboBox()
        self.cap_del.addItems(["Stops", "Pieces"])
        self.cap_pup = QComboBox()
        self.cap_pup.addItems(["Stops", "Pieces"])
        self.cap_mix = QComboBox()
        self.cap_mix.addItems(["Stops", "Pieces"])

        form.addRow("Delivery aggregation:", self.agg_del)
        form.addRow("Delivery capacity metric:", self.cap_del)
        form.addRow("Pickup aggregation:", self.agg_pup)
        form.addRow("Pickup capacity metric:", self.cap_pup)
        form.addRow("Mixed aggregation:", self.agg_mix)
        form.addRow("Mixed capacity metric:", self.cap_mix)

        layout.addWidget(gb)
        layout.addStretch(1)
        self.tabs.addTab(self._scroll(w), "Aggregation")

    def _build_tab_speeds(self):
        w = QWidget()
        layout = QVBoxLayout(w)

        gb = self._groupbox("Speeds & Sequencing")
        form = QFormLayout()
        gb.layout().addLayout(form)

        self.shift_hours = QDoubleSpinBox()
        self.shift_hours.setRange(1, 24)
        # Default shift length for this project is 12h.
        self.shift_hours.setValue(12.0)
        self.shift_hours.setSingleStep(0.5)

        self.time_gap = QSpinBox()
        self.time_gap.setRange(5, 240)
        self.time_gap.setValue(90)

        self.use_manual = QCheckBox("Use manual hourly speeds (07:00–18:00)")
        self.use_manual.stateChanged.connect(self._toggle_manual_speed_inputs)

        self.manual_grid = QWidget()
        grid = QGridLayout(self.manual_grid)
        grid.setContentsMargins(0, 0, 0, 0)
        self.speed_inputs: Dict[int, QDoubleSpinBox] = {}
        for i, h in enumerate(HOURS):
            lbl = QLabel(f"{h:02d}:00")
            sp = QDoubleSpinBox()
            sp.setRange(1, 80)
            sp.setValue(20.0)
            sp.setSuffix(" km/h")
            self.speed_inputs[h] = sp
            grid.addWidget(lbl, i // 4, (i % 4) * 2)
            grid.addWidget(sp, i // 4, (i % 4) * 2 + 1)
        self.manual_grid.setEnabled(False)

        form.addRow("Shift hours (all modes):", self.shift_hours)
        form.addRow("Time-gap break (minutes):", self.time_gap)
        form.addRow("", self.use_manual)
        form.addRow("Manual speeds:", self.manual_grid)

        layout.addWidget(gb)
        layout.addStretch(1)
        self.tabs.addTab(self._scroll(w), "Speeds")

    def _toggle_manual_speed_inputs(self):
        self.manual_grid.setEnabled(self.use_manual.isChecked())

    def _build_tab_params(self):
        w = QWidget()
        layout = QVBoxLayout(w)

        gb = self._groupbox("Polygon Parameters")
        form = QFormLayout()
        gb.layout().addLayout(form)

        # Fix11: radii can be entered either as minutes (legacy) or km (Euclidean).
        self.radii_km_toggle = QCheckBox("COG/MegaCOG radii input in km (Euclidean)")
        self.radii_km_toggle.setChecked(True)
        form.addRow("", self.radii_km_toggle)

        self.suggest_toggle = QCheckBox("Suggest mode (auto-fill radii/capacities)")
        # Default OFF so user-entered COG/MegaCOG params are used.
        self.suggest_toggle.setChecked(False)
        form.addRow("", self.suggest_toggle)

        self._radius_fields = []  # list[(radius_sp, mega_sp)] for unit toggling

        def _apply_radius_units(radius_sp: QDoubleSpinBox, mega_sp: QDoubleSpinBox):
            if self.radii_km_toggle.isChecked():
                radius_sp.setRange(0.1, 50.0)
                radius_sp.setSuffix(" km")
                mega_sp.setRange(0.1, 50.0)
                mega_sp.setSuffix(" km")
            else:
                radius_sp.setRange(1, 240)
                radius_sp.setSuffix(" min")
                mega_sp.setRange(1, 480)
                mega_sp.setSuffix(" min")

        def _on_units_changed():
            for r_sp, m_sp in self._radius_fields:
                _apply_radius_units(r_sp, m_sp)

        self.radii_km_toggle.stateChanged.connect(_on_units_changed)

        def mode_block(title: str):
            box = QGroupBox(title)
            fl = QFormLayout()
            box.setLayout(fl)

            radius = QDoubleSpinBox()

            cap = QDoubleSpinBox()
            cap.setRange(1, 100000)
            # Fix11 default: 60 visits
            cap.setValue(60.0)

            mega = QDoubleSpinBox()

            # Initialize radii based on current unit mode.
            _apply_radius_units(radius, mega)
            if self.radii_km_toggle.isChecked():
                radius.setValue(1.5)
                mega.setValue(1.2)
            else:
                radius.setValue(20.0)
                mega.setValue(40.0)

            self._radius_fields.append((radius, mega))

            override = QCheckBox("Override suggested values")
            override.setChecked(False)

            fl.addRow("COG radius:", radius)
            fl.addRow("COG capacity:", cap)
            fl.addRow("MegaCOG radius:", mega)
            fl.addRow("", override)

            def sync():
                enabled = (not self.suggest_toggle.isChecked()) or override.isChecked()
                radius.setEnabled(enabled)
                cap.setEnabled(enabled)
                mega.setEnabled(enabled)

            self.suggest_toggle.stateChanged.connect(sync)
            override.stateChanged.connect(sync)
            sync()
            return box, radius, cap, mega, override

        self.box_del, self.del_radius, self.del_cap, self.del_mega, self.del_override = mode_block("Delivery")
        self.box_pup, self.pup_radius, self.pup_cap, self.pup_mega, self.pup_override = mode_block("Pickup")
        self.box_mix, self.mix_radius, self.mix_cap, self.mix_mega, self.mix_override = mode_block("Mixed")
        gb.layout().addWidget(self.box_del)
        gb.layout().addWidget(self.box_pup)
        gb.layout().addWidget(self.box_mix)

        # Phase 3: Cleanup + benchmark optimization + leakage
        gb_clean = QGroupBox("Cleanup & benchmark")
        flc = QFormLayout(gb_clean)

        self.cmb_cleanup_mode = QComboBox()
        self.cmb_cleanup_mode.addItems(["A&B", "A", "B"])
        self.cmb_cleanup_mode.setCurrentText("A")
        flc.addRow("Cleanup mode", self.cmb_cleanup_mode)

        self.hole_thr = QSpinBox(); self.hole_thr.setRange(0, 10_000_000); self.hole_thr.setValue(5000)
        self.hole_thr.setSuffix(" m²")
        flc.addRow("Fill holes <", self.hole_thr)

        self.tiny_merge_pct = QDoubleSpinBox(); self.tiny_merge_pct.setRange(0.0, 1.0); self.tiny_merge_pct.setDecimals(3); self.tiny_merge_pct.setSingleStep(0.01); self.tiny_merge_pct.setValue(0.05)
        flc.addRow("Merge polygons < (pct of median area)", self.tiny_merge_pct)

        self.bench_merge_pct = QDoubleSpinBox(); self.bench_merge_pct.setRange(0.0, 1.0); self.bench_merge_pct.setDecimals(3); self.bench_merge_pct.setSingleStep(0.01); self.bench_merge_pct.setValue(0.05)
        flc.addRow("Benchmark merge pct", self.bench_merge_pct)

        self.bench_hole_thr = QSpinBox(); self.bench_hole_thr.setRange(0, 10_000_000); self.bench_hole_thr.setValue(5000); self.bench_hole_thr.setSuffix(" m²")
        flc.addRow("Benchmark hole fill <", self.bench_hole_thr)

        self.cmb_leakage = QComboBox()
        self.cmb_leakage.addItems(["pieces", "stops", "both"])
        flc.addRow("Leakage metric", self.cmb_leakage)

        
        # Phase 6: boundary refinement + barrier-aware discouragement (assignment only)
        self.cmb_boundary_method = QComboBox()
        self.cmb_boundary_method.addItems(["graph_hull", "grid"])
        self.cmb_boundary_method.setCurrentText("graph_hull")
        flc.addRow("Territory boundary method", self.cmb_boundary_method)

        self.alpha_radius = QSpinBox(); self.alpha_radius.setRange(100, 5000); self.alpha_radius.setValue(600); self.alpha_radius.setSuffix(" m")
        flc.addRow("Alpha-shape radius (graph hull)", self.alpha_radius)

        self.chk_boundary_bias = QCheckBox("Bias assignments to major roads/bridges (cleaner boundaries)")
        self.chk_boundary_bias.setChecked(True)
        flc.addRow("", self.chk_boundary_bias)

        self.major_pen_pct = QSpinBox(); self.major_pen_pct.setRange(0, 500); self.major_pen_pct.setValue(50); self.major_pen_pct.setSuffix(" %")
        flc.addRow("Major road penalty", self.major_pen_pct)

        self.bridge_pen_pct = QSpinBox(); self.bridge_pen_pct.setRange(0, 500); self.bridge_pen_pct.setValue(100); self.bridge_pen_pct.setSuffix(" %")
        flc.addRow("Bridge penalty", self.bridge_pen_pct)

        def _sync_phase6_controls():
            is_graph = (self.cmb_boundary_method.currentText().strip().lower() == "graph_hull")
            self.alpha_radius.setEnabled(is_graph)
            use_bias = self.chk_boundary_bias.isChecked()
            self.major_pen_pct.setEnabled(use_bias)
            self.bridge_pen_pct.setEnabled(use_bias)

        self.cmb_boundary_method.currentIndexChanged.connect(_sync_phase6_controls)
        self.chk_boundary_bias.stateChanged.connect(_sync_phase6_controls)
        _sync_phase6_controls()

        # Phase 4: boundary smoothing + intra-travel settings
        self.chk_simplify_auto = QCheckBox("Auto simplify tolerance from grid")
        self.chk_simplify_auto.setChecked(True)
        flc.addRow("", self.chk_simplify_auto)

        self.simplify_tol = QSpinBox(); self.simplify_tol.setRange(0, 500); self.simplify_tol.setValue(35); self.simplify_tol.setSuffix(" m")
        self.simplify_tol.setEnabled(False)
        flc.addRow("Simplify tolerance", self.simplify_tol)

        def _sync_simplify():
            self.simplify_tol.setEnabled(not self.chk_simplify_auto.isChecked())
        self.chk_simplify_auto.stateChanged.connect(_sync_simplify)
        _sync_simplify()

        self.smooth_buf = QSpinBox(); self.smooth_buf.setRange(0, 300); self.smooth_buf.setValue(25); self.smooth_buf.setSuffix(" m")
        flc.addRow("Boundary smooth (buffer in/out)", self.smooth_buf)

        self.smooth_iter = QSpinBox(); self.smooth_iter.setRange(1, 5); self.smooth_iter.setValue(1)
        flc.addRow("Smoothing iterations", self.smooth_iter)

        self.intra_network = QCheckBox("Network-aware intra-travel estimate")
        self.intra_network.setChecked(True)
        flc.addRow("", self.intra_network)

        self.intra_sample = QSpinBox(); self.intra_sample.setRange(20, 200); self.intra_sample.setValue(60)
        flc.addRow("Intra-travel sample points / polygon", self.intra_sample)

        # Phase 7: HTML map point rendering (heat + clustering)
        self.chk_clusters = QCheckBox("Enable clustering layers in HTML map (Leaflet.markercluster)")
        self.chk_clusters.setChecked(False)
        flc.addRow("", self.chk_clusters)

        self.max_heat_pts = QSpinBox(); self.max_heat_pts.setRange(0, 200_000); self.max_heat_pts.setValue(5000)
        flc.addRow("Max heat points per layer", self.max_heat_pts)

        self.max_cluster_pts = QSpinBox(); self.max_cluster_pts.setRange(0, 500_000); self.max_cluster_pts.setValue(5000)
        flc.addRow("Max cluster points per layer", self.max_cluster_pts)

        gb.layout().addWidget(gb_clean)

        layout.addWidget(gb)
        layout.addStretch(1)
        self.tabs.addTab(self._scroll(w), "Parameters")
    def _build_tab_timeframes(self):
        w = QWidget()
        layout = QVBoxLayout(w)

        gb = self._groupbox("Timeframes")
        form = QFormLayout()
        gb.layout().addLayout(form)

        self.tf_overall = QCheckBox("Overall (start–end)")
        self.tf_overall.setChecked(True)
        self.tf_month_avg = QCheckBox("Month Average (aggregate across years)")
        self.tf_month = QCheckBox("Month (year–month)")
        self.tf_quarter_avg = QCheckBox("Quarter Average (aggregate across years)")
        self.tf_quarter = QCheckBox("Quarter (year–quarter)")
        self.tf_semester_avg = QCheckBox("Semester Average (aggregate across years)")
        self.tf_semester = QCheckBox("Semester (year–semester)")

        form.addRow("", self.tf_overall)
        form.addRow("", self.tf_month_avg)
        form.addRow("", self.tf_month)
        form.addRow("", self.tf_quarter_avg)
        form.addRow("", self.tf_quarter)
        form.addRow("", self.tf_semester_avg)
        form.addRow("", self.tf_semester)

        # Month selector (optional). If none selected, engine will use all months present in the data.
        months_box = QGroupBox("Months (optional)")
        months_grid = QGridLayout(months_box)
        self.tf_month_checks = {}
        for i in range(1, 13):
            cb = QCheckBox(str(i))
            self.tf_month_checks[i] = cb
            r = (i - 1) // 6
            c = (i - 1) % 6
            months_grid.addWidget(cb, r, c)
        gb.layout().addWidget(months_box)

        # Quarter selector (optional)
        quarters_box = QGroupBox("Quarters (optional)")
        qgrid = QGridLayout(quarters_box)
        self.tf_quarter_checks = {}
        for q in range(1, 5):
            cb = QCheckBox(f"Q{q}")
            self.tf_quarter_checks[q] = cb
            qgrid.addWidget(cb, 0, q - 1)
        gb.layout().addWidget(quarters_box)

        # Semester selector (optional)
        semesters_box = QGroupBox("Semesters (optional)")
        sgrid = QGridLayout(semesters_box)
        self.tf_semester_checks = {}
        for s in (1, 2):
            cb = QCheckBox(f"S{s}")
            self.tf_semester_checks[s] = cb
            sgrid.addWidget(cb, 0, s - 1)
        gb.layout().addWidget(semesters_box)

        hint = QLabel("If you leave month/quarter/semester selections empty, the engine will include all that exist in the selected data.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #6b7280;")
        gb.layout().addWidget(hint)

        layout.addWidget(gb)
        layout.addStretch(1)
        self.tabs.addTab(self._scroll(w), "Timeframes")


    def _build_tab_run_export(self):
        w = QWidget()
        layout = QVBoxLayout(w)

        gb = self._groupbox("Run / Export")
        form = QFormLayout()
        gb.layout().addLayout(form)

        # Cache + performance
        self.chk_enable_cache = QCheckBox("Enable caching (recommended)")
        self.chk_enable_cache.setChecked(True)

        self.max_legs = QSpinBox()
        self.max_legs.setRange(200, 200000)
        self.max_legs.setValue(5000)

        form.addRow(self.chk_enable_cache)
        form.addRow("Speed learning max legs (sample cap):", self.max_legs)

        self.speed_scope = QComboBox()
        self.speed_scope.addItem("Per scenario (delivery/pickup/mixed)", "per_scenario")
        self.speed_scope.addItem("Overall (all scenarios combined)", "overall")
        self.speed_scope.setCurrentIndex(0)
        self.speed_scope.setToolTip("Controls whether the speed-learning sampled legs are taken separately per scenario, or pooled overall.")
        form.addRow("Speed learning scope:", self.speed_scope)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setFrameShadow(QFrame.Sunken)
        gb.layout().addWidget(sep)

        # Export toggles
        gb.layout().addWidget(QLabel("Exports"))
        self.chk_export_geo = QCheckBox("Export GeoJSONs")
        self.chk_export_geo.setChecked(True)

        self.chk_export_tables = QCheckBox("Export CSV tables (incl. benchmarkoptimized.csv)")
        self.chk_export_tables.setChecked(True)

        self.chk_export_point_map = QCheckBox("Export points→polygon map CSV")
        self.chk_export_point_map.setChecked(True)

        self.chk_export_html = QCheckBox("Export HTML map (standalone)")
        self.chk_export_html.setChecked(True)

        self.chk_export_pdf = QCheckBox("Export PDF summary")
        self.chk_export_pdf.setChecked(True)

        gb.layout().addWidget(self.chk_export_geo)
        gb.layout().addWidget(self.chk_export_tables)
        gb.layout().addWidget(self.chk_export_point_map)
        gb.layout().addWidget(self.chk_export_html)
        gb.layout().addWidget(self.chk_export_pdf)

        hint = QLabel(
            "Disabling exports can speed up iteration.\n"
            "Cache files are stored under outputs/_cache (or custom cache dir if configured)."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #6b7280;")
        gb.layout().addWidget(hint)

        layout.addWidget(gb)
        layout.addStretch(1)
        self.tabs.addTab(self._scroll(w), "Run / Export")



    def _build_tab_hubs(self):
        w = QWidget()
        layout = QVBoxLayout(w)

        gb = self._groupbox("Hubs")
        form = QFormLayout()
        gb.layout().addLayout(form)

        # Main hub
        self.hub_lat = QDoubleSpinBox()
        self.hub_lat.setRange(-90, 90)
        self.hub_lat.setDecimals(6)
        self.hub_lat.setValue(14.6)

        self.hub_lon = QDoubleSpinBox()
        self.hub_lon.setRange(-180, 180)
        self.hub_lon.setDecimals(6)
        self.hub_lon.setValue(-90.5)

        self.ignore_radius = QDoubleSpinBox()
        self.ignore_radius.setRange(0, 10000)
        self.ignore_radius.setValue(300.0)
        self.ignore_radius.setSuffix(" m")

        self.suggested_k = QSpinBox()
        self.suggested_k.setRange(0, 50)
        self.suggested_k.setValue(0)

        self.reshape_with_user = QCheckBox("Reshape polygons when user minihubs are provided (Planner mode)")
        self.reshape_with_user.setChecked(True)

        form.addRow("Main hub latitude:", self.hub_lat)
        form.addRow("Main hub longitude:", self.hub_lon)
        form.addRow("Ignore radius near hub:", self.ignore_radius)
        form.addRow("Suggested minihubs (count):", self.suggested_k)
        form.addRow("", self.reshape_with_user)

        # User minihubs (planner)
        user_box = QGroupBox("User minihubs (Planner mode)")
        user_layout = QVBoxLayout(user_box)
        user_row = QWidget()
        uhl = QHBoxLayout(user_row)
        uhl.setContentsMargins(0, 0, 0, 0)

        self.mini_lat = QDoubleSpinBox(); self.mini_lat.setRange(-90, 90); self.mini_lat.setDecimals(6); self.mini_lat.setValue(14.6)
        self.mini_lon = QDoubleSpinBox(); self.mini_lon.setRange(-180, 180); self.mini_lon.setDecimals(6); self.mini_lon.setValue(-90.5)
        self.mini_cap = QDoubleSpinBox(); self.mini_cap.setRange(0, 1e9); self.mini_cap.setDecimals(2); self.mini_cap.setValue(0.0)

        btn_add_mini = QPushButton("Add minihub")
        btn_remove_mini = QPushButton("Remove selected")
        btn_clear_mini = QPushButton("Clear")

        uhl.addWidget(QLabel("Lat:")); uhl.addWidget(self.mini_lat)
        uhl.addWidget(QLabel("Lon:")); uhl.addWidget(self.mini_lon)
        uhl.addWidget(QLabel("Cap:")); uhl.addWidget(self.mini_cap)
        uhl.addWidget(btn_add_mini)
        user_layout.addWidget(user_row)

        self.minihubs_list = QListWidget()
        user_layout.addWidget(self.minihubs_list)

        mini_btn_row = QWidget()
        mbl = QHBoxLayout(mini_btn_row); mbl.setContentsMargins(0,0,0,0)
        mbl.addWidget(btn_remove_mini); mbl.addWidget(btn_clear_mini); mbl.addStretch(1)
        user_layout.addWidget(mini_btn_row)

        def add_mini():
            lat = float(self.mini_lat.value()); lon = float(self.mini_lon.value()); cap = float(self.mini_cap.value())
            self.minihubs_list.addItem(QListWidgetItem(f"{lat:.6f}, {lon:.6f}, {cap:.2f}"))

        def remove_mini():
            for it in self.minihubs_list.selectedItems():
                self.minihubs_list.takeItem(self.minihubs_list.row(it))

        def clear_mini():
            self.minihubs_list.clear()

        btn_add_mini.clicked.connect(add_mini)
        btn_remove_mini.clicked.connect(remove_mini)
        btn_clear_mini.clicked.connect(clear_mini)

        gb.layout().addWidget(user_box)

        # Additional hubs (metadata only)
        extra_box = QGroupBox("Additional hubs (metadata only)")
        extra_layout = QVBoxLayout(extra_box)
        extra_row = QWidget()
        ehl = QHBoxLayout(extra_row)
        ehl.setContentsMargins(0, 0, 0, 0)

        self.extra_lat = QDoubleSpinBox(); self.extra_lat.setRange(-90, 90); self.extra_lat.setDecimals(6); self.extra_lat.setValue(14.6)
        self.extra_lon = QDoubleSpinBox(); self.extra_lon.setRange(-180, 180); self.extra_lon.setDecimals(6); self.extra_lon.setValue(-90.5)

        btn_add_extra = QPushButton("Add hub")
        btn_remove_extra = QPushButton("Remove selected")
        btn_clear_extra = QPushButton("Clear")

        ehl.addWidget(QLabel("Lat:")); ehl.addWidget(self.extra_lat)
        ehl.addWidget(QLabel("Lon:")); ehl.addWidget(self.extra_lon)
        ehl.addWidget(btn_add_extra)
        extra_layout.addWidget(extra_row)

        self.extra_hubs_list = QListWidget()
        extra_layout.addWidget(self.extra_hubs_list)

        extra_btn_row = QWidget()
        ebl = QHBoxLayout(extra_btn_row); ebl.setContentsMargins(0,0,0,0)
        ebl.addWidget(btn_remove_extra); ebl.addWidget(btn_clear_extra); ebl.addStretch(1)
        extra_layout.addWidget(extra_btn_row)

        def add_extra():
            lat = float(self.extra_lat.value()); lon = float(self.extra_lon.value())
            self.extra_hubs_list.addItem(QListWidgetItem(f"{lat:.6f}, {lon:.6f}"))

        def remove_extra():
            for it in self.extra_hubs_list.selectedItems():
                self.extra_hubs_list.takeItem(self.extra_hubs_list.row(it))

        def clear_extra():
            self.extra_hubs_list.clear()

        btn_add_extra.clicked.connect(add_extra)
        btn_remove_extra.clicked.connect(remove_extra)
        btn_clear_extra.clicked.connect(clear_extra)

        gb.layout().addWidget(extra_box)

        layout.addWidget(gb)
        layout.addStretch(1)
        self.tabs.addTab(self._scroll(w), "Hubs")

    # ---------- Sidebar tabs (Inspector / Summary / Logs) ----------
    def _build_tab_inspector(self):
        w = QWidget()
        layout = QVBoxLayout(w)
        self.poly_details = QPlainTextEdit()
        self.poly_details.setReadOnly(True)
        self.poly_details.setPlainText("Polygon details will appear here when you click a polygon on the map.")
        layout.addWidget(self.poly_details)
        self.tabs.addTab(w, "Inspector")

    def _build_tab_summary(self):
        w = QWidget()
        layout = QVBoxLayout(w)
        self.summary = QPlainTextEdit()
        self.summary.setReadOnly(True)
        self.summary.setPlainText("Run the generator to see KPIs here.")
        layout.addWidget(self.summary)
        self.tabs.addTab(w, "Summary")

    def _build_tab_logs(self):
        w = QWidget()
        layout = QVBoxLayout(w)
        self.logs = QPlainTextEdit()
        self.logs.setReadOnly(True)
        self.logs.setStyleSheet("font-family: Consolas, monospace; font-size: 11px; background: #fafafa; color: #333;")
        layout.addWidget(self.logs)
        layout.addWidget(QLabel("Steps"))
        self.steps_list = QListWidget()
        layout.addWidget(self.steps_list)
        self.tabs.addTab(w, "Logs")

    def _init_steps(self):
        self.steps_list.clear()
        self.step_items = []
        # pipeline currently uses 16 steps
        for i in range(16):
            it = QListWidgetItem(f"⏳ {i+1:02d}. (pending)")
            self.steps_list.addItem(it)
            self.step_items.append(it)

    def _append_log(self, line: str):
        self.logs.appendPlainText(line)
        sb = self.logs.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _set_step(self, idx: int, name: str, status: str):
        if idx >= len(self.step_items):
            it = QListWidgetItem("")
            self.steps_list.addItem(it)
            self.step_items.append(it)
        icon = "⏳" if status == "running" else ("✅" if status == "done" else "⚠️")
        self.step_items[idx].setText(f"{icon} {idx+1:02d}. {name}")

    # ---------- Map ----------

    def _build_bootstrap_map_data(self) -> dict:
        """Create minimal app_data so the embedded map shows a basemap + AOI + main hub even before any run."""
        import json
        from shapely.geometry import box
        
        lat = float(self.hub_lat.value())
        lon = float(self.hub_lon.value())

        # AOI (best effort): try reading AOI CSV; otherwise create a small box around main hub.
        aoi_fc = None
        aoi_path = Path(self.in_aoi.text().strip()) if hasattr(self, 'in_aoi') else None
        try:
            if aoi_path and aoi_path.exists():
                from core.aoi import load_aoi
                aoi = load_aoi(aoi_path)
                aoi_fc = json.loads(aoi.aoi_gdf.to_json())
        except Exception:
            aoi_fc = None

        if aoi_fc is None:
            # ~2km-ish box in degrees (rough; just for a visual preview)
            d = 0.02
            aoi_poly = box(lon - d, lat - d, lon + d, lat + d)
            aoi_fc = {
                "type": "FeatureCollection",
                "features": [{
                    "type": "Feature",
                    "properties": {"name": "AOI"},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[
                            [aoi_poly.bounds[0], aoi_poly.bounds[1]],
                            [aoi_poly.bounds[2], aoi_poly.bounds[1]],
                            [aoi_poly.bounds[2], aoi_poly.bounds[3]],
                            [aoi_poly.bounds[0], aoi_poly.bounds[3]],
                            [aoi_poly.bounds[0], aoi_poly.bounds[1]],
                        ]]
                    }
                }]
            }

        hubs_fc = {
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "properties": {"kind": "main", "name": "Main Hub"},
                "geometry": {"type": "Point", "coordinates": [lon, lat]}
            }]
        }

        tf_id = "preview"
        return {
            "version": "preview",
            "timeframes": [{"id": tf_id, "label": "Preview"}],
            "default_timeframe": tf_id,
            "frames": {
                tf_id: {
                    "aoi": aoi_fc,
                    "polygons": {"delivery": None, "pickup": None, "mixed": None},
                    "megacogs": {"delivery": None, "pickup": None, "mixed": None},
                    "heat": {"delivery": None, "pickup": None, "mixed": None},
                    "clusters": {"delivery": None, "pickup": None, "mixed": None},
                    "hubs": hubs_fc,
                    "barriers": None,
                    "meta": {"note": "Preview map (no run yet)"},
                }
            }
        }

    def _load_map_blank(self):
        # Render a simple preview map (basemap + AOI + main hub) even before any run.
        try:
            app_data = self._build_bootstrap_map_data()
            outdir = Path(self.output_base.text().strip()) if hasattr(self, 'output_base') else Path.cwd() / 'outputs'
            if not outdir.exists():
                outdir.mkdir(parents=True, exist_ok=True)
            cache_dir = outdir / '_cache'
            cache_dir.mkdir(parents=True, exist_ok=True)
            self._load_map_with_data(app_data, str(cache_dir))
        except Exception:
            # Fallback: at least load the template
            self.web.setUrl(QUrl.fromLocalFile(str((ASSETS / "map_template.html").resolve())))


    def _load_map_with_data(self, app_data: dict, outdir: str):
        out_html = Path(outdir) / "_embedded_map.html"
        tpl = (ASSETS / "map_template.html").read_text(encoding="utf-8")
        injected = (
            "<script>\n"
            "window.__APP_DATA__ = " + json.dumps(app_data) + ";\n"
            "var __APP_DATA__ = window.__APP_DATA__;\n"
            "</script>\n"
        )
        if "<div id=\"map\"></div>" in tpl:
            pre, post = tpl.split("<div id=\"map\"></div>", 1)
            out_html.write_text(pre + "<div id=\"map\"></div>\n" + injected + post, encoding="utf-8")
        else:
            out_html.write_text(injected + tpl, encoding="utf-8")
        self.web.setUrl(QUrl.fromLocalFile(str(out_html.resolve())))

    # ---------- Settings collection ----------
    def _collect_year_months_matrix(self, checks: Dict[Tuple[int, int], QCheckBox]) -> Dict[int, List[int]]:
        out: Dict[int, List[int]] = {}
        for (y, m), cb in checks.items():
            if cb.isChecked():
                out.setdefault(y, []).append(m)
        for y in out:
            out[y] = sorted(out[y])
        return out

    def _mode_settings(self, agg_cb: QComboBox, cap_cb: QComboBox,
                       radius: QDoubleSpinBox, cap: QDoubleSpinBox, mega: QDoubleSpinBox, override: QCheckBox) -> ModeSettings:
        group_mode = "visit" if agg_cb.currentIndex() == 0 else "visit_sum_pieces"
        cap_metric = "stops" if cap_cb.currentIndex() == 0 else "pieces"
        if self.suggest_toggle.isChecked() and not override.isChecked():
            return ModeSettings(group_mode=group_mode, capacity_metric=cap_metric)
        if getattr(self, "radii_km_toggle", None) is not None and self.radii_km_toggle.isChecked():
            return ModeSettings(
                group_mode=group_mode,
                capacity_metric=cap_metric,
                cog_radius_km=float(radius.value()),
                cog_capacity=float(cap.value()),
                megacog_radius_km=float(mega.value()),
            )
        return ModeSettings(
            group_mode=group_mode,
            capacity_metric=cap_metric,
            cog_radius_min=float(radius.value()),
            cog_capacity=float(cap.value()),
            megacog_radius_min=float(mega.value()),
        )

    def _collect_additional_hubs(self) -> List[Tuple[float, float]]:
        """Lat/lon only (used for stem-time metadata)."""
        hubs = []
        for i in range(self.extra_hubs_list.count()):
            txt = self.extra_hubs_list.item(i).text()
            try:
                parts = [p.strip() for p in txt.split(",")]
                lat = float(parts[0]); lon = float(parts[1])
                hubs.append((lat, lon))
            except Exception:
                continue
        return hubs

    def _collect_user_minihubs(self) -> List[Tuple[float, float, float]]:
        """Lat/lon/capacity (used for planner-mode polygon reshaping)."""
        hubs = []
        for i in range(self.minihubs_list.count()):
            txt = self.minihubs_list.item(i).text()
            try:
                parts = [p.strip() for p in txt.split(",")]
                lat = float(parts[0]); lon = float(parts[1])
                cap = float(parts[2]) if len(parts) >= 3 else 0.0
                hubs.append((lat, lon, cap))
            except Exception:
                continue
        return hubs

    # ---------- Actions ----------
    def on_run(self):
        if not self.in_area.text().strip():
            QMessageBox.warning(self, "Missing AOI", "Select the AOI Area.csv file.")
            return
        if not self.in_del_folder.text().strip() or not self.in_pup_folder.text().strip():
            QMessageBox.warning(self, "Missing folders", "Select both Deliveries and Pickups folders.")
            return

        ym_del = self._collect_year_months_matrix(self.del_year_month_checks)
        ym_pup = self._collect_year_months_matrix(self.pup_year_month_checks)

        # default if empty
        if not ym_del:
            ym_del = {2024: list(range(1, 13)), 2025: list(range(1, 13))}
        if not ym_pup:
            ym_pup = {2024: list(range(1, 13)), 2025: list(range(1, 13))}
        manual = {h: float(self.speed_inputs[h].value()) for h in HOURS}
        del_settings = self._mode_settings(
            self.agg_del, self.cap_del, self.del_radius, self.del_cap, self.del_mega, self.del_override
        )

        pup_settings = self._mode_settings(
            self.agg_pup, self.cap_pup, self.pup_radius, self.pup_cap, self.pup_mega, self.pup_override
        )

        mix_settings = self._mode_settings(
            self.agg_mix, self.cap_mix, self.mix_radius, self.mix_cap, self.mix_mega, self.mix_override
        )

        timeframe_plan = TimeframePlan(
            include_overall=self.tf_overall.isChecked(),
            include_month_avg=self.tf_month_avg.isChecked(),
            include_month=self.tf_month.isChecked(),
            include_quarter_avg=self.tf_quarter_avg.isChecked(),
            include_quarter=self.tf_quarter.isChecked(),
            include_semester_avg=self.tf_semester_avg.isChecked(),
            include_semester=self.tf_semester.isChecked(),
            months_selected=[m for m, cb in self.tf_month_checks.items() if cb.isChecked()],
            quarters_selected=[q for q, cb in self.tf_quarter_checks.items() if cb.isChecked()],
            semesters_selected=[s for s, cb in self.tf_semester_checks.items() if cb.isChecked()],
        )

        settings = AppSettings(
            area_csv=Path(self.in_area.text().strip()),
            delivery_folder=Path(self.in_del_folder.text().strip()),
            pickup_folder=Path(self.in_pup_folder.text().strip()),
            benchmark_csv=Path(self.in_bench.text().strip()) if self.in_bench.text().strip() else None,
            output_base=Path(self.in_out_base.text().strip()),
            years_months_delivery=ym_del,
            years_months_pickup=ym_pup,
            shift_hours=float(self.shift_hours.value()),
            use_manual_speeds=self.use_manual.isChecked(),
            manual_speeds_kmh=manual,
            time_gap_minutes=int(self.time_gap.value()),
            main_hub_lat=float(self.hub_lat.value()),
            main_hub_lon=float(self.hub_lon.value()),
            ignore_hub_radius_m=float(self.ignore_radius.value()),
            radii_in_km=(self.radii_km_toggle.isChecked() if hasattr(self, "radii_km_toggle") else False),
            additional_hubs=self._collect_additional_hubs(),
            user_minihubs=self._collect_user_minihubs(),
            suggested_minihubs_k=int(self.suggested_k.value()),
            reshape_polygons_with_user_minihubs=self.reshape_with_user.isChecked(),
            suggest_mode=self.suggest_toggle.isChecked(),
            mode_delivery=del_settings,
            mode_pickup=pup_settings,
            mode_mixed=mix_settings,
            overhead_minutes=int(self.overhead_min.value()),
            hub_departure_hour=int(self.depart_hour.value()),
            service_time_delivery_min=float(self.service_del.value()),
            service_time_pickup_min=float(self.service_pup.value()),
            territories_per_route=int(self.terr_per_route.value()),
            time_band_low_pct=float(self.band_low_pct.value()),
            stem_cap_pct=float(self.stem_cap_pct.value()),
            time_band_high_pct=float(self.band_high_pct.value()),
            k_mode=("benchmark" if self.k_mode_bench.isChecked() else "demand_based"),
            # Manual K override disabled per requirements
            k_manual_enabled=False,
            k_manual_value=0,
            grid_resolution_m=float(self.grid_res.value()),

            # Phase 6
            territory_boundary_method=str(self.cmb_boundary_method.currentText()),
            alpha_shape_radius_m=float(self.alpha_radius.value()),
            use_boundary_bias=self.chk_boundary_bias.isChecked(),
            major_road_penalty_pct=float(self.major_pen_pct.value()) / 100.0,
            bridge_penalty_pct=float(self.bridge_pen_pct.value()) / 100.0,


            cleanup_mode=str(self.cmb_cleanup_mode.currentText()),
            hole_fill_threshold_m2=float(self.hole_thr.value()),
            tiny_polygon_merge_pct=float(self.tiny_merge_pct.value()),
            benchmark_merge_pct=float(self.bench_merge_pct.value()),
            benchmark_hole_fill_threshold_m2=float(self.bench_hole_thr.value()),
            leakage_mode=str(self.cmb_leakage.currentText()),
            timeframe_plan=timeframe_plan,

            # Phase 4
            simplify_tolerance_m=(None if self.chk_simplify_auto.isChecked() else float(self.simplify_tol.value())),
            smooth_buffer_m=float(self.smooth_buf.value()),
            smooth_iterations=int(self.smooth_iter.value()),
            intra_network_enabled=self.intra_network.isChecked(),
            intra_sample_points=int(self.intra_sample.value()),

            # Phase 7: HTML map points
            map_enable_clusters=self.chk_clusters.isChecked(),
            map_max_heat_points=int(self.max_heat_pts.value()),
            map_max_cluster_points=int(self.max_cluster_pts.value()),

            # Phase 8: exports + cache controls
            enable_cache=(self.chk_enable_cache.isChecked() if hasattr(self, 'chk_enable_cache') else True),
            speed_learning_max_legs=int(self.max_legs.value()) if hasattr(self, 'max_legs') else 2000,
            export_geojson=(self.chk_export_geo.isChecked() if hasattr(self, 'chk_export_geo') else True),
            export_tables=(self.chk_export_tables.isChecked() if hasattr(self, 'chk_export_tables') else True),
            export_point_map=(self.chk_export_point_map.isChecked() if hasattr(self, 'chk_export_point_map') else True),
            export_html_map=(self.chk_export_html.isChecked() if hasattr(self, 'chk_export_html') else True),
            export_pdf_report=(self.chk_export_pdf.isChecked() if hasattr(self, 'chk_export_pdf') else True),

            # Step 3: Parquet DB + Dedicated Clients
            use_parquet_db=True,
            parquet_db_dir=(APP_DIR / "parquet_db"),
            parquet_merge_batch_files=10,
            parquet_keep_parts=False,
            use_dedicated_clients=True,
            dedicated_clients_csv=None,
        )

        self.logs.clear()
        self._init_steps()
        self.progress.setValue(0)
        self.progress_label.setText("Running...")
        self.btn_run.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.btn_export_html.setEnabled(False)
        self.btn_open_out.setEnabled(False)

        self.worker_thread = QThread()
        self.worker = Worker(settings)
        self.worker.moveToThread(self.worker_thread)

        self.worker_thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.progress.setValue)
        self.worker.step.connect(self._set_step)
        self.worker.log.connect(self._append_log)
        self.worker.finished.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)

        self.worker.finished.connect(self.worker_thread.quit)
        self.worker.failed.connect(self.worker_thread.quit)

        self.worker_thread.finished.connect(self.worker.deleteLater)
        self.worker_thread.finished.connect(self.worker_thread.deleteLater)

        self.worker_thread.start()

    def on_cancel(self):
        if self.worker:
            self.worker.cancel()
            self._append_log("[UI] Cancel requested.")

    def _on_finished(self, result: dict):
        self.last_result = result
        outdir = result.get("outdir")
        self.progress_label.setText(f"Done. Output: {outdir}")

        self.btn_run.setEnabled(True)
        self.progress.setValue(100)
        self.btn_cancel.setEnabled(False)
        map_html = result.get("map_html")
        self.btn_export_html.setEnabled(bool(map_html and Path(map_html).exists()))
        self.btn_open_out.setEnabled(True)
        cache_stats = result.get("cache_stats", {}) or {}
        self.summary.setPlainText(
            f"Output folder: {outdir}\n"
            f"Timeframes: {len(result.get('timeframes') or [])}\n"
            f"HTML map: {result.get('map_html')}\n"
            f"Points→Polygon CSV: {result.get('points_polygon_map_csv')}\n"
            f"PDF Report: {result.get('report_pdf')}\n"
            f"Cache: {cache_stats.get('hits', 0)} hits / {cache_stats.get('saves', 0)} saves\n"
            f"Cache notes: {', '.join(cache_stats.get('notes', []))}\n"
        )

        try:
            self._load_map_with_data(result.get("app_data", {}), outdir)
        except Exception as e:
            self._append_log(f"[UI] Failed to load embedded map: {e}")

    def _on_failed(self, msg: str):
        self.progress_label.setText("Failed.")
        self.btn_run.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.btn_export_html.setEnabled(False)
        self.btn_open_out.setEnabled(False)

        QMessageBox.critical(self, "Run failed", msg)
        self._append_log(msg)

    def on_export_html(self):
        if not self.last_result:
            return
        html = self.last_result.get("map_html")
        if html and Path(html).exists():
            import webbrowser
            webbrowser.open_new_tab(Path(html).as_uri())
            self._append_log(f"[UI] Opened HTML map: {html}")
        else:
            QMessageBox.warning(self, "No HTML map", "No HTML map found for the last run.")

    def on_open_outdir(self):
        if not self.last_result:
            return
        outdir = self.last_result.get("outdir")
        if outdir and Path(outdir).exists():
            os.startfile(outdir)


def main():
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()