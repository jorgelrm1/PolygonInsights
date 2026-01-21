STEP 10 - Planner Visualization Overlays (Leaflet HTML)

What changed:
- Leaflet zoom control moved to top-right.
- Explorer header supports a logo image before the word "Explorer".
- Planner overlays are available in the Explorer panel:
  * Planner Status outline: styles polygons by load status (under/over/severe).
  * Planner Transfers: draws dashed lines for recommended transfers (neighbor help).
  * Planner Add routes: shows a +N marker on polygons needing additional routes.

Where data comes from:
- Status outline uses polygon properties merged from Step 8/9 outputs:
  utilization_pct_available, over_min, severe_overload, recommended_additional_routes, etc.
- Transfers/Add routes use planner recommendations collected in the run outputs.

How to test:
1) Run the app and generate polygons.
2) Open the exported HTML map.
3) In the Explorer panel, toggle Planner overlays on/off.

Notes:
- SA/A markers are supported by the template but require lat/lon for those customers.
