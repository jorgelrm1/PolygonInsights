STEP 08 - Route Planner: Work Content / Load (minutes)
======================================================

What you get
------------
This step adds a *workload* estimate per polygon based on the philosophy:

    Capacity is not a number of stops; it is a budget of minutes.

It computes, per polygon and per timeframe/scenario:
- Intra-route travel minutes (between stops inside the polygon)
- Service minutes (deliveries, pickups tail, and an initial dynamic model for pickup head)
- Total load minutes
- Utilization vs. available operational minutes (from Step 07)
- Spare minutes / Over minutes
- Status: UNDER_CAPACITY / OVER_CAPACITY

New outputs
-----------
Per timeframe (Outputs/<run_id>/timeframes/<timeframe_id>/tables/):
- planner_load_delivery.csv
- planner_load_pickup.csv
- planner_load_mixed.csv
- planner_load_benchmark_original.csv
- planner_load_benchmark_optimized.csv

Run-level combined tables (Outputs/<run_id>/):
- planner_load.csv
- planner_load.parquet

(These are also referenced in run_context.json -> outputs.)

How load is calculated
----------------------
- Stops/day and pieces/day come from polygon_metrics_*.csv
- Operational profiles come from Step 06 and are already merged into planner_base_*:
  speed_profile_kmh, density_profile_km, service_time_delivery_min, service_time_pickup_tail_min

Intra-route travel:
  legs = max(stops_per_day - 1, 0)
  intra_travel_km  = legs * density_profile_km
  intra_travel_min = intra_travel_km / speed_profile_kmh * 60

Delivery service:
  delivery_service_min = stops_per_day * service_time_delivery_min

Pickup service (first-pass dynamic head model):
- Head stops = stops_per_day * pickup_head_share_pct (rounded, min 1 when stops>0)
- Tail stops = stops_per_day - head_stops
- Ratio proxy = pieces_per_day / head_stops
- Head service per stop = linear interpolation between floor and ceiling, clamped:
    ratio_low  -> service_floor_min
    ratio_high -> service_ceiling_min
- Tail service per stop uses service_time_pickup_tail_min

Mixed service (simple approximation for now):
- Split stops into delivery vs pickup using mixed_delivery_share
- Apply delivery service time to delivery share and pickup tail service time to pickup share

Tuning knobs (optional)
----------------------
These settings are read via getattr(settings, ...). If they are not present,
defaults are used.

Pickup head model:
- pickup_head_share_pct   (default 0.20)
- pickup_head_ratio_low   (default 5)
- pickup_head_ratio_high  (default 50)
- pickup_head_floor_min   (default 4)
- pickup_head_ceiling_min (default 15)

Mixed split:
- mixed_delivery_share (default 0.50)

Enable/disable:
- export_planner_load (default True)

Notes
-----
- The pickup head model is a first approximation until you add explicit SA/A tagging.
  The structure is ready so we can plug real SA/A flags later.
- Step 09 will use these tables for neighbor-help and split-route recommendations.
