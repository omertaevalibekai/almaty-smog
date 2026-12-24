"""H10: precipitation washes smog out.

Preregistered before looking at any numbers:
  Data:      heating season (tomorrow in Nov-Feb), all three cities.
  Metric:    change from today to tomorrow, log(PM tomorrow / PM today), on
             "wet" days (tomorrow's precipitation >= 1 mm) minus "dry" days
             (< 0.1 mm), compared inside quintiles of the temperature change
             (tomorrow - today), weighted by day count. Reported as percent.
  Success:   wet days at least 15% lower than dry days in every city on
             training data, and lower (any amount) on the test period.
  Disproof:  use precipitation from the same calendar day one year earlier
             (unrelated weather, should show ~0); also check that wet days are
             not simply warmer (temperature change is controlled by the bins).

Run: python experiments/h10_precipitation_washout.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cities import CITIES  # noqa: E402
from evaluate import TEST_FROM, build, load  # noqa: E402

OUT = Path(__file__).with_suffix(".json")


def wet_minus_dry(df, edges, precip_col):
    bins = np.digitize(df["dtemp"], edges)
    diffs, ns = [], []
    for b in np.unique(bins):
        g = df[bins == b]
        wet, dry = g[g[precip_col] >= 1.0], g[g[precip_col] < 0.1]
        if len(wet) < 5 or len(dry) < 5:
            continue
        diffs.append(wet["log_change"].mean() - dry["log_change"].mean())
        ns.append(len(g))
    if not diffs:
        return None
    return round(float((np.exp(np.average(diffs, weights=ns)) - 1) * 100), 1)


def main():
    res = {}
    for city in CITIES:
        pm, era5, fc, cams = load(city)
        df = build(pm, era5, fc, cams)
        today_t = era5["temperature_2m"].reindex(df.index).values
        df["dtemp"] = df["era5_temperature_2m"] - today_t
        # scripts/evaluate.py averages hourly values per day; precipitation needs
        # the daily sum, and ERA5 has all 24 hours, so sum = mean * 24.
        df["precip_mm"] = df["era5_precipitation"] * 24
        df["precip_last_year"] = era5["precipitation"].reindex(
            df.index + pd.Timedelta(days=1) - pd.DateOffset(years=1)).values * 24
        df = df[df["tomorrow_month"].isin([11, 12, 1, 2])]
        df = df[(df["target"] > 0) & (df["pm_today"] > 0)].dropna(subset=["dtemp", "precip_mm"])
        df["log_change"] = np.log(df["target"] / df["pm_today"])
        train, test = df[df.index < TEST_FROM], df[df.index >= TEST_FROM]
        edges = np.quantile(train["dtemp"], [0.2, 0.4, 0.6, 0.8])
        r = {
            "n_train": len(train), "n_test": len(test),
            "wet_days_train": int((train["precip_mm"] >= 1).sum()),
            "wet_minus_dry_pct_train": wet_minus_dry(train, edges, "precip_mm"),
            "placebo_last_year_pct_train": wet_minus_dry(train.dropna(subset=["precip_last_year"]),
                                                         edges, "precip_last_year"),
            "wet_minus_dry_pct_test": wet_minus_dry(test, edges, "precip_mm"),
        }
        r["success_train"] = r["wet_minus_dry_pct_train"] is not None and r["wet_minus_dry_pct_train"] <= -15
        r["lower_on_test"] = r["wet_minus_dry_pct_test"] is not None and r["wet_minus_dry_pct_test"] < 0
        res[city] = r
        print(city, r)
    OUT.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
