"""Benchmark constants. Changing anything here changes the benchmark: bump DATA/BENCHMARK versions."""

import os
from pathlib import Path

import numpy as np
import pandas as pd

BENCHMARK_VERSION = "1.0"

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("SMOGBENCH_DATA", ROOT / "data" / "raw"))
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

# Frozen data snapshot used by CI and by everyone who reproduces the results
DATA_SNAPSHOT = {
    "version": "data-v1",
    "url": "https://github.com/omertaevalibekai/almaty-smog/releases/download/data-v1/smogbench-data-v1.tar.gz",
    "sha256": "8a2adfd3727c6b7f76302e64043a63b1e002c4678bfd5d606496dedccec55a21",
}

# Ground truth: US diplomatic PM2.5 monitors (OpenAQ archive).
# "mountain": a point ~1500 m above the city on the nearest slope; the temperature
# difference mountain - city is a rough inversion proxy.
CITIES = {
    "almaty": dict(
        name="Алматы",
        openaq_id=8876,
        lat=43.2529,
        lon=76.9312,
        mountain=dict(latitude=43.10, longitude=76.93, elevation=2300),
    ),
    "bishkek": dict(
        name="Бишкек",
        openaq_id=8827,
        lat=42.8276,
        lon=74.5838,
        mountain=dict(latitude=42.62, longitude=74.58, elevation=2300),
    ),
    "tashkent": dict(
        name="Ташкент",
        openaq_id=8881,
        lat=41.3672,
        lon=69.2725,
        mountain=dict(latitude=41.55, longitude=69.95, elevation=2000),
    ),
}

DIRTY = 55.5  # µg/m³: US AQI "Unhealthy" threshold for 24 h PM2.5
TEST_FROM = pd.Timestamp("2024-02-05")  # first day with archived day-ahead weather forecasts
HEATING_MONTHS = (11, 12, 1, 2, 3)


def utc_offset_hours(city: str, t) -> np.ndarray:
    """Local UTC offset for naive-UTC timestamps."""
    t = pd.DatetimeIndex(t)
    if city == "almaty":  # Kazakhstan moved from UTC+6 to UTC+5 on 2024-03-01
        return np.where(t < pd.Timestamp("2024-02-29T18:00"), 6, 5)
    if city == "bishkek":
        return np.full(len(t), 6)
    if city == "tashkent":
        return np.full(len(t), 5)
    raise KeyError(city)


def to_local(city: str, t: pd.Series) -> pd.Series:
    return t + pd.to_timedelta(utc_offset_hours(city, t), unit="h")
