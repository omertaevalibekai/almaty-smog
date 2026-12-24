"""The scorer must never show a model the test target or any row after the forecast day."""

import numpy as np
import pandas as pd

from smogbench import scoring
from smogbench.config import TEST_FROM
from smogbench.features import build


class Spy:
    NAME = "spy"
    DESCRIPTION = "records what it sees"

    class Model:
        seen = []

        def fit(self, train, city):
            assert "target" in train
            assert train.index.max() < TEST_FROM

        def predict(self, history):
            assert "target" not in history.columns
            type(self).seen.append(history.index.max())
            return 0.0


def test_scorer_walks_forward_without_targets(monkeypatch):
    days = pd.date_range("2023-01-01", "2024-06-30", freq="D")
    pm = pd.Series(np.linspace(5, 80, len(days)), index=days)
    w = pd.DataFrame(
        {
            c: 1.0
            for c in [
                "temperature_2m",
                "relative_humidity_2m",
                "precipitation",
                "cloud_cover",
                "surface_pressure",
                "wind_speed_10m",
                "inversion",
                "inversion_max",
            ]
        },
        index=days,
    )
    df = build(pm, w, w, pd.Series(10.0, index=days))
    monkeypatch.setattr(
        scoring, "city_frames", lambda city, data_dir=None: (df, df[df.index < TEST_FROM], df[df.index >= TEST_FROM])
    )
    preds = scoring.predict_city(Spy, "almaty")
    seen = Spy.Model.seen
    test_days = list(df[df.index >= TEST_FROM].index)
    assert seen == test_days  # one call per test day, history ends exactly at that day
    assert list(preds.index) == test_days
