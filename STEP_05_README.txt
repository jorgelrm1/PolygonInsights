STEP 5 - Ingestion Validation Report (ingestion_report.json)

What you get in this step
-------------------------
1) A per-run JSON report written to:
   Outputs/<Run_ID>/ingestion_report.json

2) The report summarizes ingestion quality for each mode:
   - delivery
   - pickup

It includes:
- Whether the mode used parquet (loaded/rebuilt) or raw CSV ingestion.
- Row counts at each filter stage (missing coords/time, bbox, within AOI, hub-radius removal, geofence removal).
- Final aggregated visit count (visits_out) and speed sample size.
- Per-file stats (rows + visits produced) for parquet rebuilds and CSV ingestion.

Notes
-----
- If parquet_db is enabled and up-to-date, the report will say "parquet_loaded" and will include
  totals for visits/speed loaded (and after applying the year/month UI filter).
- If parquet_db is missing/outdated, it will rebuild one CSV at a time (low-RAM friendly) and produce
  per-file stats in the report.
- If Parquet fails for any reason, the pipeline falls back to CSV ingestion and still produces a report.

Where to look
-------------
- Outputs/<Run_ID>/ingestion_report.json
- Outputs/<Run_ID>/run.log  (high-level counts + warnings)

