"""One row per forecast day D: what is known by the end of D, plus the target (mean PM2.5 of D+1).

Columns
  target            mean PM2.5 of day D+1 (removed before models see the test period)
  pm_today, pm_yday, pm_7d    PM2.5 measured on D, D-1 and the 7-day mean
  doy_sin, doy_cos, tomorrow_dow, tomorrow_month, week   calendar of D+1
  era5_<var>        ERA5 reanalysis for D+1 (= a perfect weather forecast: oracle)
  fc_<var>          ECMWF forecast for D+1 issued the day before (from 2024-02-05)
  cams_tomorrow     CAMS PM2.5 forecast for D+1, daily mean (from 2022-08)
"""

import numpy as np
import pandas as pd

WEATHER = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "cloud_cover",
    "surface_pressure",
    "wind_speed_10m",
    "inversion",
    "inversion_max",
]
TODAY_FEATS = ["pm_today", "pm_yday", "pm_7d", "doy_sin", "doy_cos", "tomorrow_dow"]
ERA5_FEATS = ["era5_" + c for c in WEATHER]
FORECAST_FEATS = ["fc_" + c for c in WEATHER]


def build(pm: pd.Series, era5: pd.DataFrame, fc: pd.DataFrame, cams: pd.Series) -> pd.DataFrame:
    days = pd.date_range(pm.index.min(), pm.index.max(), freq="D")
    pm = pm.reindex(days)
    tmr = days + pd.Timedelta(days=1)
    df = pd.DataFrame(index=days)
    df.index.name = "day"
    df["target"] = pm.shift(-1)
    df["pm_today"] = pm
    df["pm_yday"] = pm.shift(1)
    df["pm_7d"] = pm.rolling(7, min_periods=4).mean()
    doy = df.index.day_of_year
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df["tomorrow_dow"] = tmr.day_of_week
    df["tomorrow_month"] = tmr.month
    df["week"] = tmr.isocalendar().week.astype(int).values
    for src, prefix in [(era5, "era5_"), (fc, "fc_")]:
        for c in WEATHER:
            df[prefix + c] = src[c].reindex(tmr).values
    df["cams_tomorrow"] = cams.reindex(tmr).values
    return df.dropna(subset=["target", "pm_today"])


def past_targets(history: pd.DataFrame) -> pd.Series:
    """Targets that are already known at the last row of `history`.

    The target of day D-1 is the PM2.5 of day D, i.e. pm_today of row D. Only
    consecutive days are used, so nothing from the future can leak in.
    """
    s = history["pm_today"].asfreq("D")
    return s.shift(-1).dropna().rename("target")
