STEP 07 — Route Planner Base (Hub Selection + Workload Budget Skeleton)

What this step adds
-------------------
This step generates a new exported table called:

  - Outputs/<RunID>/planner_base.csv
  - Outputs/<RunID>/planner_base.parquet

And (per timeframe) if CSV tables export is enabled:

  - Outputs/<RunID>/timeframes/<TFID>/tables/planner_base_delivery.csv
  - Outputs/<RunID>/timeframes/<TFID>/tables/planner_base_pickup.csv
  - Outputs/<RunID>/timeframes/<TFID>/tables/planner_base_mixed.csv

What’s inside planner_base
--------------------------
For each polygon (seed_id) we compute a deterministic "workload budget" base:

  - Nearest hub selection (Main Hub + Extra Hubs + User Minihubs + optional Inputs/Configuration/Hubs.csv)
  - Stem time (hub -> polygon centroid): raw and capped
  - Return time (polygon centroid -> hub): raw and capped
  - Overhead buffer (percent of shift)
  - Available operational minutes = shift - overhead - stem(cap) - return(cap)

The table also merges Step 06 operational metrics (speed/density/service times)
because the later Route Planner engine will need those for demand-to-minutes
calculation.

Routing backend
---------------
Preferred: uses the cached OSMNX/NetworkX drive graph (same graph used in polygon
generation) to compute a network shortest-path length in meters.

Fallback: if the graph is unavailable (missing packages or failed graph load),
hub distances are approximated using haversine.

Defaults (can be overridden via advanced settings)
-------------------------------------------------
  - shift_minutes: settings.shift_hours * 60
  - stem_cap_pct: 12.5% of shift
  - return_cap_pct: 12.5% of shift
  - overhead_pct: 5% of shift

Optional Inputs/Configuration/Hubs.csv
------------------------------------
If present, it will be read automatically.

Expected columns: HubName, Lat, Lon

Notes
-----
This step does not yet allocate demand or build routes.
It only builds the per-polygon time budget base that the Route Planner will use
starting in Step 08.
