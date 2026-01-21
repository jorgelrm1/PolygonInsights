STEP 06 - Operational Metrics Export (Route-Planner-ready)
=========================================================

What you get
------------
This step adds a new export that creates *operational profiles* per polygon and per timeframe.
These are the metrics your Route Planner module will consume later.

Per polygon we export:
- speed_profile_kmh            (historical in-polygon inter-stop speed)
- density_profile_km           (average km between consecutive stops)
- service_time_delivery_min     (estimated service time per delivery stop)
- service_time_pickup_tail_min  (estimated pickup service time, tail-trimmed)

Where it is written
-------------------
1) Per timeframe (inside the run folder):
   Outputs/<RunID>/timeframes/<timeframe_id>/tables/
     - operational_metrics_delivery.csv
     - operational_metrics_pickup.csv
     - operational_metrics_mixed.csv
     - (if benchmarks exist) operational_metrics_benchmark_original.csv
     - (if benchmarks exist) operational_metrics_benchmark_optimized.csv

2) Combined (run-level):
   Outputs/<RunID>/
     - operational_metrics.csv
     - operational_metrics.parquet   (best for fast loading)

How service time is estimated
-----------------------------
We infer service time from consecutive stop "legs":

  observed_dt_min  = time between two consecutive scan/events in a route
  travel_dt_min    = (OSM network distance) / (hourly speed model) * 60
  service_dt_min   = max(observed_dt_min - travel_dt_min, 0)

Robustness rules:
- service_dt_min is clipped to [0, 30] minutes by default.
- pickup tail is trimmed by default at the 85th percentile per polygon (removes extreme dwell).
- if a polygon has too few samples, it falls back to the existing polygon_metrics.service_min.

Optional tuning knobs (advanced)
--------------------------------
You can add these optional settings to your settings/config in code later (not required for default behavior):
- operational_metrics_max_legs           (default 30000)
- operational_metrics_tail_trim_q        (default 0.85)
- operational_metrics_service_cap_min    (default 30.0)

Notes
-----
- The GeoJSON exports now also carry these operational metric fields on each polygon feature (so you can validate visually / via tables).
- No UI changes are required in this step.
