"""H7: smog is lower on Sundays (less traffic), at the same weather.

Preregistered before looking at any numbers:
  Data:      all days, all three cities.
  Model:     OLS of log(PM2.5 tomorrow) on: a dummy per (year, month), tomorrow's
             mean temperature, max inversion, mean wind speed, precipitation,
             and day-of-week dummies (Tuesday-Thursday = reference).
  Metric:    Sunday coefficient, converted to a percent change.
  Success:   Sunday is at least 10% lower, with the 95% interval (bootstrap over
             whole weeks, 1000 resamples) excluding zero, in at least 2 of 3 cities
             on training data; and the same sign on the test period.
  Disproof:  the same model with day-of-week labels shifted by 3 days
             (a "fake Sunday" should show nothing); Saturday as a second check.

Run: python experiments/h7_weekend_effect.py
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
WEATHER = ["era5_temperature_2m", "era5_inversion_max", "era5_wind_speed_10m", "era5_precipitation"]


def design(df, dow):
    tmr = df.index + pd.Timedelta(days=1)
    ym = pd.get_dummies(tmr.strftime("%Y-%m"), drop_first=True).astype(float).values
    w = df[WEATHER].values
    w = (w - w.mean(0)) / w.std(0)
    d = np.column_stack([(dow == k).astype(float) for k in (0, 4, 5, 6)])  # Mon, Fri, Sat, Sun
    return np.column_stack([np.ones(len(df)), ym, w, d])


def fit(df, dow):
    X, y = design(df, dow), np.log(df["target"].values)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    return beta[-2], beta[-1]  # Saturday, Sunday


def pct(b):
    return round(float((np.exp(b) - 1) * 100), 1)


def bootstrap(df, dow, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    week = ((df.index - df.index.min()).days // 7).values
    ids = np.unique(week)
    sun = []
    for _ in range(n):
        pick = rng.choice(ids, len(ids))
        idx = np.concatenate([np.where(week == i)[0] for i in pick])
        try:
            sun.append(fit(df.iloc[idx], dow[idx])[1])
        except np.linalg.LinAlgError:
            continue
    return [pct(np.percentile(sun, 2.5)), pct(np.percentile(sun, 97.5))]


def run(df):
    dow = df["tomorrow_dow"].values
    sat, sun = fit(df, dow)
    fake = (dow + 3) % 7
    return {"n": len(df), "saturday_pct": pct(sat), "sunday_pct": pct(sun),
            "sunday_95ci_pct": bootstrap(df, dow),
            "fake_sunday_pct": pct(fit(df, fake)[1])}


def main():
    res = {}
    for city in CITIES:
        df = build(*load(city)).dropna(subset=WEATHER)
        df = df[df["target"] > 0]
        r = {"train": run(df[df.index < TEST_FROM]), "test": run(df[df.index >= TEST_FROM])}
        ci = r["train"]["sunday_95ci_pct"]
        r["success_train"] = r["train"]["sunday_pct"] <= -10 and ci[1] < 0
        r["same_sign_test"] = r["test"]["sunday_pct"] < 0
        res[city] = r
        print(city, json.dumps(r))
    OUT.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
