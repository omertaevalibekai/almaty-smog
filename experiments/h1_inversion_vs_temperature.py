"""H1: temperature inversion raises smog beyond what cold alone explains.

Preregistered before looking at any numbers:
  Data:      heating season days (tomorrow in Nov-Feb), all three cities.
  Metric:    Spearman rho between tomorrow's PM2.5 and tomorrow's max inversion
             (mountain minus city temperature), computed inside quintiles of
             tomorrow's mean temperature (quintile edges from training data),
             then averaged over quintiles weighted by day count.
  Success:   within-temperature rho >= 0.20 in every city on training data,
             and >= 0.10 with the same sign on the test period.
  Also:      the same rho for log(tomorrow / today), i.e. does the inversion
             tell us something "today's level" does not.
  Disproof:  shuffle the inversion inside each quintile (rho should be ~0);
             repeat on the first and second half of the training years.

Run: python experiments/h1_inversion_vs_temperature.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from smogbench.config import CITIES, TEST_FROM
from smogbench.data import load
from smogbench.features import build

OUT = Path(__file__).with_suffix(".json")


def within_bins_rho(df, edges, x, y, shuffle=False, seed=0):
    rng = np.random.default_rng(seed)
    bins = np.digitize(df["era5_temperature_2m"], edges)
    rhos, ns = [], []
    for b in np.unique(bins):
        g = df[bins == b]
        if len(g) < 15:
            continue
        xs = g[x].values.copy()
        if shuffle:
            rng.shuffle(xs)
        rhos.append(pd.Series(xs).corr(pd.Series(g[y].values), method="spearman"))
        ns.append(len(g))
    return round(float(np.average(rhos, weights=ns)), 2)


def main():
    res = {}
    for city in CITIES:
        df = build(*load(city))
        df = df[df["tomorrow_month"].isin([11, 12, 1, 2])].dropna(subset=["era5_inversion_max"])
        df = df[(df["target"] > 0) & (df["pm_today"] > 0)].copy()
        df["log_change"] = np.log(df["target"] / df["pm_today"])
        train, test = df[df.index < TEST_FROM], df[df.index >= TEST_FROM]
        edges = np.quantile(train["era5_temperature_2m"], [0.2, 0.4, 0.6, 0.8])
        mid = train.index[len(train) // 2]
        r = {
            "n_train": len(train),
            "n_test": len(test),
            "rho_level_train": within_bins_rho(train, edges, "era5_inversion_max", "target"),
            "rho_change_train": within_bins_rho(train, edges, "era5_inversion_max", "log_change"),
            "rho_level_train_shuffled": within_bins_rho(train, edges, "era5_inversion_max", "target", shuffle=True),
            "rho_level_train_first_half": within_bins_rho(
                train[train.index < mid], edges, "era5_inversion_max", "target"
            ),
            "rho_level_train_second_half": within_bins_rho(
                train[train.index >= mid], edges, "era5_inversion_max", "target"
            ),
            "rho_level_test": within_bins_rho(test, edges, "era5_inversion_max", "target"),
            "rho_change_test": within_bins_rho(test, edges, "era5_inversion_max", "log_change"),
        }
        r["success_train"] = r["rho_level_train"] >= 0.20
        r["success_test"] = r["rho_level_test"] >= 0.10
        res[city] = r
        print(city, r)
    OUT.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
