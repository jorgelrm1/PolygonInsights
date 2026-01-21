from __future__ import annotations
from dataclasses import dataclass
from typing import Dict
import numpy as np
import pandas as pd

HOURS = list(range(7, 19))

@dataclass
class SpeedModel:
    speed_by_hour: Dict[int, float]
    source: str  # 'learned' or 'manual'

    def speed(self, hour: int) -> float:
        if hour in self.speed_by_hour:
            return float(self.speed_by_hour[hour])
        if not self.speed_by_hour:
            return 20.0
        hs = sorted(self.speed_by_hour.keys())
        nearest = min(hs, key=lambda h: abs(h - hour))
        return float(self.speed_by_hour[nearest])

def learn_hourly_speeds_from_legs(
    legs_df: pd.DataFrame,
    logger=None,
    service_time_min: float = 0.0,
) -> SpeedModel:
    df = legs_df.copy()
    df = df.dropna(subset=["length_m", "dt_min", "hour"])

    # The raw timestamps are typically captured at the moment of a delivery/pickup event,
    # so the delta between two consecutive geolocations often includes (some) service time.
    # If we use that raw delta, we bias speeds downward and inflate travel times.
    if service_time_min and service_time_min > 0:
        df["dt_min"] = (df["dt_min"] - float(service_time_min)).clip(lower=0.2)

    df = df[(df["dt_min"] > 0.2) & (df["length_m"] > 20)]
    df["speed_kmh"] = (df["length_m"] / df["dt_min"]) * 60.0 / 1000.0
    df = df[(df["speed_kmh"] >= 2) & (df["speed_kmh"] <= 80)]
    speed_by_hour = {}
    for h in HOURS:
        sub = df[df["hour"] == h]
        if len(sub) >= 20:
            speed_by_hour[h] = float(sub["speed_kmh"].median())
    global_med = float(df["speed_kmh"].median()) if not df.empty else 20.0
    for h in HOURS:
        speed_by_hour.setdefault(h, global_med)
    if logger:
        logger.info("Learned hourly speeds (km/h): " + ", ".join([f"{h:02d}={speed_by_hour[h]:.1f}" for h in HOURS]))
    return SpeedModel(speed_by_hour=speed_by_hour, source="learned")

def manual_speed_model(speeds: Dict[int, float], logger=None) -> SpeedModel:
    filled = {}
    for h in HOURS:
        v = speeds.get(h, 20.0)
        if v <= 0:
            v = 20.0
        filled[h] = float(v)
    if logger:
        logger.info("Using manual hourly speeds (km/h): " + ", ".join([f"{h:02d}={filled[h]:.1f}" for h in HOURS]))
    return SpeedModel(speed_by_hour=filled, source="manual")
