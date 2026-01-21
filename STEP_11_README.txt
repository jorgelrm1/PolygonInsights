STEP 11 - Branding + SA/A Priority Markers (Planner Overlay)

What this step adds
-------------------
1) Branding injection into the HTML map (logo + favicon + palette)
   - The pipeline now builds a `branding` payload and injects it into APP_DATA.
   - Sources (optional):
       Inputs/M Logo.png   (shown before “Explorer”)
       Inputs/favicon.ico  (browser favicon)
       Assets/style.qss    (palette extraction, best-effort)

2) SA/A (priority) markers overlay
   - Reads Inputs/Tomorrow_Deliveries.csv (best-effort) and builds point markers.
   - If Tomorrow_Deliveries is missing, the app continues normally.
   - If Tomorrow_Deliveries has a Guia column but no Lat/Lon, we try to join Lat/Lon
     from a cached guide lookup built from historical deliveries.

3) Map template improvements
   - Zoom control is top-right.
   - Planner overlays are actually drawn (Transfers, Add-routes, SA/A markers).
   - FitBounds happens only once per refresh (no constant re-centering while toggling).
   - The map uses CSS variables (set from the app palette when available).

Files changed / added
---------------------
- polygon_generator_app/core/branding.py
- polygon_generator_app/core/priority_markers.py
- polygon_generator_app/core/pipeline.py
- polygon_generator_app/assets/map_template.html

How to use
----------
1) Put your files here (optional but recommended):
   - Inputs/M Logo.png
   - Inputs/favicon.ico
   - Assets/style.qss

2) Provide tomorrow plan:
   - Inputs/Tomorrow_Deliveries.csv

3) Run the app as usual.
   - After the run, open Outputs/<run_id>/map.html
   - Enable “Planner overlays -> SA/A markers” in the panel.

Notes / assumptions
-------------------
- Column names are discovered automatically (case-insensitive). If your columns are
  unusual, send me a sample header row and I will hard-map them.
- Guia->Lat/Lon cache:
  - Saved to polygon_generator_app/parquet_db/guia_coords.parquet
  - Built from historical deliveries (Entrega*) first (pickups can be added later).
