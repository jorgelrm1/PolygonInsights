STEP 09 - Route Planner: Balancing Recommendations
==================================================

What you get
------------
This step turns the Step 08 workload minutes into *actionable recommendations*.

Core idea:
- If a polygon is OVER capacity, try to redistribute work to nearby polygons
  that have spare minutes ("Neighbor Help").
- If a polygon is severely overloaded (>= 150% utilized) OR cannot be resolved
  via neighbor help, recommend splitting the route (deploy additional vehicle).

This is intentionally deterministic and explainable. It is *not* a VRP solver.

New outputs
-----------
Per timeframe (Outputs/<run_id>/timeframes/<timeframe_id>/tables/):
- planner_recommendations_delivery.csv
- planner_recommendations_pickup.csv
- planner_recommendations_mixed.csv
- planner_recommendations_benchmark_original.csv
- planner_recommendations_benchmark_optimized.csv

- planner_balance_summary_delivery.csv
- planner_balance_summary_pickup.csv
- planner_balance_summary_mixed.csv
- planner_balance_summary_benchmark_original.csv
- planner_balance_summary_benchmark_optimized.csv

Run-level combined tables (Outputs/<run_id>/):
- planner_recommendations.csv
- planner_recommendations.parquet
- planner_balance_summary.csv
- planner_balance_summary.parquet

(These are also referenced in run_context.json -> outputs.)

How it works
------------
Inputs:
- planner_load_*.csv (Step 08)
- polygon geometries for the same timeframe/scenario

Neighbor graph:
- Polygons are considered neighbors if:
  1) They touch/intersect (geometry adjacency), OR
  2) Their centroids are within planner_neighbor_radius_km
- A fallback expanded radius is used if the first pass yields no neighbors.

Transfers (Neighbor Help):
- For each OVER_CAPACITY polygon, we allocate its over_min to neighbors with spare_min
  (largest spare first, then closest).
- Transfers are in *minutes*, with an estimated stops transfer:
    transfer_stops_est = transfer_min / (total_load_min / avg_stops_per_day)

Split Route (Add Vehicle):
- If utilization_pct_available >= planner_split_threshold_pct (default 150)
  OR there is unresolved over_min after transfers:
  recommend adding routes:
    routes_needed = ceil(total_load_min / available_operational_min)
    recommended_additional_routes = max(1, routes_needed - 1)

Tuning knobs (optional)
----------------------
These settings are read via getattr(settings, ...). If they are not present,
defaults are used.

Neighbor search:
- planner_neighbor_radius_km (default 5.0)
- planner_neighbor_expand_pct (default 0.25)
- planner_neighbor_max_neighbors (default 5)

Transfer limits:
- planner_transfer_max_share_of_neighbor_spare (default 0.80)
- planner_transfer_min_minutes (default 5.0)

Split threshold:
- planner_split_threshold_pct (default 150.0)

Enable/disable:
- export_planner_balance (default True)

Notes
-----
- Transfers are *estimates* (minutes + estimated stops) because we do not yet
  have stop-level reassignment.
- Step 10+ can use planner_recommendations to drive map icons (e.g., 2x truck)
  and to guide actual stop transfers once stop-level routing is introduced.
