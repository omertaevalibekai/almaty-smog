"""Reusable building blocks for model files in models/."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .calibration import apply_quantile_map, fit_quantile_map
from .features import past_targets


class GBM:
    """Gradient boosting on a fixed feature list.

    `test_features` lets a model train on one source and predict with another of the
    same meaning, e.g. train on ERA5 weather (long history) and predict with the
    archived ECMWF forecast (what is actually available the evening before).
    """

    def __init__(self, features: list[str], test_features: list[str] | None = None, dropna: list[str] = ()):
        self.features = features
        self.test_features = test_features or features
        self.dropna = list(dropna)

    def fit(self, train: pd.DataFrame, city: str) -> None:
        train = train.dropna(subset=self.dropna) if self.dropna else train
        self.model = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=15, loss="absolute_error", random_state=0
        )
        self.model.fit(train[self.features], train["target"])

    def predict(self, history: pd.DataFrame) -> float:
        x = history[self.test_features].iloc[[-1]].copy()
        x.columns = self.features
        return float(self.model.predict(x)[0])


class WalkForwardCalibratedCAMS:
    """CAMS after seasonal quantile mapping, refitted every month on the previous 365 days.

    Refitting matters: the CAMS level itself shifts over time (e.g. Bishkek, late 2024).
    """

    window = pd.Timedelta(days=365)

    def fit(self, train: pd.DataFrame, city: str) -> None:
        self._month = None

    def predict(self, history: pd.DataFrame) -> float:
        day = history.index[-1]
        month = day.to_period("M")
        if month != self._month:
            start = month.start_time
            pairs = pd.concat(
                [history["cams_tomorrow"], history["tomorrow_month"], past_targets(history)], axis=1
            ).dropna()
            pairs = pairs[(pairs.index < start) & (pairs.index >= start - self.window)]
            self._table = fit_quantile_map(pairs["cams_tomorrow"], pairs["target"], pairs["tomorrow_month"])
            self._month = month
        row = history.iloc[-1]
        return float(apply_quantile_map(self._table, [row["cams_tomorrow"]], [row["tomorrow_month"]])[0])


def column(history: pd.DataFrame, name: str) -> float:
    v = history[name].iloc[-1]
    return float(v) if pd.notna(v) else float("nan")


__all__ = ["GBM", "WalkForwardCalibratedCAMS", "column", "np"]
