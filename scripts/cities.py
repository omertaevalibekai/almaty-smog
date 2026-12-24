"""City configuration shared by all scripts."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

# Ground truth: US diplomatic PM2.5 monitors, from the public OpenAQ S3 archive.
# "mountain" is a point on the nearest slope, ~1500 m above the city: the
# temperature difference mountain - city is our (rough) inversion proxy.
CITIES = {
    "almaty": dict(
        name="Алматы", openaq_id=8876, lat=43.2529, lon=76.9312,
        mountain=dict(latitude=43.10, longitude=76.93, elevation=2300),
    ),
    "bishkek": dict(
        name="Бишкек", openaq_id=8827, lat=42.8276, lon=74.5838,
        mountain=dict(latitude=42.62, longitude=74.58, elevation=2300),
    ),
    "tashkent": dict(
        name="Ташкент", openaq_id=8881, lat=41.3672, lon=69.2725,
        mountain=dict(latitude=41.55, longitude=69.95, elevation=2000),
    ),
}


def utc_offset_hours(city, t):
    """Local UTC offset for each timestamp (naive UTC Series/Index)."""
    if city == "almaty":
        # Kazakhstan moved from UTC+6 to UTC+5 on 2024-03-01
        return np.where(t < pd.Timestamp("2024-02-29T18:00"), 6, 5)
    if city == "bishkek":
        return np.full(len(t), 6)
    if city == "tashkent":
        return np.full(len(t), 5)
    raise KeyError(city)


def to_local(city, t):
    return t + pd.to_timedelta(utc_offset_hours(city, t), unit="h")
