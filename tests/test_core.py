"""Unit tests on synthetic data: no network, no real data needed."""

import numpy as np
import pandas as pd
import pytest

from smogbench.calibration import apply_quantile_map, fit_quantile_map
from smogbench.config import DIRTY, to_local, utc_offset_hours
from smogbench.data import daily
from smogbench.features import build, past_targets
from smogbench.metrics import block_bootstrap, score, skill


def test_score_counts():
    y = [10, 60, 70, 20]
    p = [60, 61, 10, 20]
    s = score(y, p)
    assert s["dirty_days"] == 2
    assert s["dirty_caught"] == 1
    assert s["false_alarms"] == 1
    assert s["mae"] == pytest.approx(np.mean([50, 1, 60, 0]))


def test_threshold_is_inclusive():
    assert score([DIRTY], [DIRTY])["dirty_caught"] == 1


def test_skill():
    assert skill(5.0, 10.0) == 0.5
    assert skill(10.0, 10.0) == 0.0


def test_bootstrap_identical_forecasts_give_zero_interval():
    y = np.arange(100.0)
    assert block_bootstrap(y, y + 1, y + 1) == [0.0, 0.0]


def test_bootstrap_clearly_better_forecast_is_below_zero():
    rng = np.random.default_rng(1)
    y = rng.normal(50, 10, 300)
    lo, hi = block_bootstrap(y, y + rng.normal(0, 1, 300), y + rng.normal(0, 10, 300))
    assert hi < 0


def test_almaty_timezone_switch():
    t = pd.Series(pd.to_datetime(["2024-02-29T17:00", "2024-02-29T18:00"]))
    assert list(utc_offset_hours("almaty", t)) == [6, 5]
    assert list(to_local("bishkek", t).dt.hour) == [23, 0]


def test_daily_mean_and_sum_and_min_hours():
    t = pd.date_range("2025-01-01T00:00", periods=48, freq="h")  # UTC; Tashkent is UTC+5
    df = pd.DataFrame({"time": t, "x": 1.0})
    d = daily("tashkent", df, "sum", min_hours=0)
    assert d.loc["2025-01-01", "x"] == 19  # 05:00..23:00 local
    assert len(daily("tashkent", df, min_hours=18)) == 2  # 19 h and 24 h days kept, 5 h day dropped


def _synthetic():
    days = pd.date_range("2023-01-01", "2024-12-31", freq="D")
    pm = pd.Series(np.arange(len(days), dtype=float) % 50 + 5, index=days)
    weather = pd.DataFrame(
        {
            c: 0.0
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
    cams = pd.Series(10.0, index=days)
    return pm, weather, cams


def test_build_target_is_next_day():
    pm, w, cams = _synthetic()
    df = build(pm, w, w, cams)
    d = pd.Timestamp("2023-06-01")
    assert df.loc[d, "target"] == pm[d + pd.Timedelta(days=1)]
    assert df.loc[d, "pm_today"] == pm[d]
    assert df.loc[d, "pm_yday"] == pm[d - pd.Timedelta(days=1)]


def test_past_targets_never_include_the_forecast_day():
    pm, w, cams = _synthetic()
    df = build(pm, w, w, cams).drop(columns="target")
    history = df.loc[:"2023-06-01"]
    known = past_targets(history)
    assert known.index.max() == pd.Timestamp("2023-05-31")
    assert known.loc["2023-05-31"] == pm["2023-06-01"]


def test_quantile_map_identity_and_stretch():
    months = np.array([1] * 200 + [7] * 200)
    x = np.linspace(1, 100, 400)
    same = fit_quantile_map(x, x, months)
    assert np.allclose(apply_quantile_map(same, [20.0, 70.0], [1, 7]), [20.0, 70.0], atol=1.0)
    doubled = fit_quantile_map(x, 2 * x, months)
    assert apply_quantile_map(doubled, [25.0], [1])[0] > 40


def test_quantile_map_extrapolation_is_additive():
    months = np.array([1] * 100)
    t = fit_quantile_map(np.linspace(0, 10, 100), np.linspace(0, 100, 100), months)
    top_c, top_o = t["heating"]["cams"][-1], t["heating"]["obs"][-1]
    assert apply_quantile_map(t, [top_c + 5], [1])[0] == pytest.approx(top_o + 5)
