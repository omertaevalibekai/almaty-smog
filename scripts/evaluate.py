"""Task: at the end of day D, predict the mean PM2.5 of day D+1 in Almaty.

Ground truth: US Consulate monitor (daily mean of hourly values, local time,
days with >= 18 hours). Train 2020-2023, test 2024-2025 (never tuned on).

Compared:
  persistence     tomorrow = today
  climatology     mean of the same calendar week in the training years
  cams            CAMS forecast (Open-Meteo) for tomorrow, daily mean
  model_today     gradient boosting on what is known today (no weather forecast)
  model_weather   + tomorrow's weather. NOTE: uses ERA5 reanalysis, i.e. a
                  perfect weather forecast. An upper bound, not a real forecast.

Run: python scripts/evaluate.py   -> results/metrics.json, results/*.png
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

DIRTY = 55.5  # µg/m³, US AQI "Unhealthy" threshold for 24h PM2.5
TEST_FROM = pd.Timestamp("2024-01-01")


def to_local(t):
    # Kazakhstan moved from UTC+6 to UTC+5 on 2024-03-01
    off = np.where(t < pd.Timestamp("2024-02-29T18:00"), 6, 5)
    return t + pd.to_timedelta(off, unit="h")


def daily(df, how="mean", min_hours=18):
    df = df.copy()
    df["day"] = to_local(df["time"]).dt.floor("D")
    g = df.drop(columns="time").groupby("day")
    out = g.agg(how)
    if min_hours:
        out = out[g.size() >= min_hours]
    return out


def load():
    pm = pd.read_csv(RAW / "pm25_consulate.csv", parse_dates=["time"])
    pm = pm[(pm.pm25 >= 0) & (pm.pm25 < 1000)]
    pm_d = daily(pm)

    w = pd.read_csv(RAW / "weather_city.csv", parse_dates=["time"])
    m = pd.read_csv(RAW / "weather_mountain.csv", parse_dates=["time"])
    w["inversion"] = m["temperature_2m"].values - w["temperature_2m"].values
    w["calm"] = (w["wind_speed_10m"] < 5).astype(float)
    w_d = daily(w, min_hours=0)
    w_d["inversion_max"] = daily(w[["time", "inversion"]], "max", 0)["inversion"]
    w_d["blh_min"] = daily(w[["time", "boundary_layer_height"]], "min", 0)["boundary_layer_height"]

    cams = pd.read_csv(RAW / "cams_pm25.csv", parse_dates=["time"]).dropna()
    cams_d = daily(cams)["pm2_5"]
    return pm_d["pm25"], w_d, cams_d


def build(pm, w, cams):
    days = pd.date_range(pm.index.min(), pm.index.max(), freq="D")
    pm = pm.reindex(days)
    df = pd.DataFrame(index=days)
    df["target"] = pm.shift(-1)
    df["pm_today"] = pm
    df["pm_yday"] = pm.shift(1)
    df["pm_7d"] = pm.rolling(7, min_periods=4).mean()
    doy = df.index.dayofyear
    df["doy_sin"], df["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    df["tomorrow_dow"] = (df.index + pd.Timedelta(days=1)).dayofweek
    wt = w.reindex(days + pd.Timedelta(days=1))
    wt.index = days
    for c in ["temperature_2m", "wind_speed_10m", "calm", "boundary_layer_height", "blh_min",
              "inversion", "inversion_max", "relative_humidity_2m", "precipitation",
              "snow_depth", "cloud_cover", "surface_pressure"]:
        df["tmr_" + c] = wt[c]
    df["cams_tomorrow"] = cams.reindex(days + pd.Timedelta(days=1)).values
    df["week"] = (df.index + pd.Timedelta(days=1)).isocalendar().week.astype(int).values
    return df.dropna(subset=["target", "pm_today"])


TODAY_FEATS = ["pm_today", "pm_yday", "pm_7d", "doy_sin", "doy_cos", "tomorrow_dow"]


def score(y, p):
    y, p = np.asarray(y), np.asarray(p)
    dirty, said = y >= DIRTY, p >= DIRTY
    tp = int((dirty & said).sum())
    return {
        "n_days": int(len(y)),
        "mae": round(float(np.mean(np.abs(y - p))), 1),
        "dirty_days": int(dirty.sum()),
        "dirty_caught": tp,
        "false_alarms": int((~dirty & said).sum()),
        "recall": round(tp / max(dirty.sum(), 1), 2),
        "precision": round(tp / max(said.sum(), 1), 2),
    }


def main():
    pm, w, cams = load()
    df = build(pm, w, cams)
    weather_feats = TODAY_FEATS + [c for c in df.columns if c.startswith("tmr_")]
    train, test = df[df.index < TEST_FROM], df[df.index >= TEST_FROM]
    print(f"train {len(train)} days, test {len(test)} days")

    clim = train.groupby("week")["target"].mean()
    preds = {
        "persistence": test["pm_today"],
        "climatology": test["week"].map(clim).fillna(train["target"].mean()),
    }
    for name, feats in [("model_today", TODAY_FEATS), ("model_weather", weather_feats)]:
        mdl = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                            max_leaf_nodes=15, loss="absolute_error",
                                            random_state=0)
        mdl.fit(train[feats], train["target"])
        preds[name] = pd.Series(mdl.predict(test[feats]), index=test.index)

    # model_cams: what is known today + CAMS forecast for tomorrow (a real forecast).
    # CAMS history starts 2022-08, so this model trains on fewer days.
    assert test["cams_tomorrow"].notna().all(), "test days without CAMS"
    tr_c = train.dropna(subset=["cams_tomorrow"])
    mdl = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                        loss="absolute_error", random_state=0)
    mdl.fit(tr_c[TODAY_FEATS + ["cams_tomorrow"]], tr_c["target"])
    preds["model_cams"] = pd.Series(mdl.predict(test[TODAY_FEATS + ["cams_tomorrow"]]), index=test.index)
    preds["cams"] = test["cams_tomorrow"]

    metrics = {"test_period": f"{test.index.min().date()} .. {test.index.max().date()}",
               "train_days": len(train), "train_days_with_cams": len(tr_c),
               "all_days": {k: score(test["target"], v) for k, v in preds.items()}}

    # Hypothesis H1: inversion proxy vs PM2.5 in the heating season (train years only)
    heat = train[train.index.month.isin([11, 12, 1, 2])]
    metrics["h1_spearman_heating_season_train"] = {
        c: round(float(heat["target"].corr(heat[c], method="spearman")), 2)
        for c in ["tmr_inversion_max", "tmr_wind_speed_10m", "tmr_blh_min",
                  "tmr_temperature_2m", "tmr_snow_depth", "pm_today"]
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(json.dumps(metrics, indent=2, ensure_ascii=False))

    test_out = pd.DataFrame({"actual": test["target"], **preds})
    test_out.to_csv(OUT / "test_predictions.csv", index_label="day_before")
    plot(test_out)


def plot(t):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    win = t.loc["2024-11-01":"2025-02-28"]
    win.index = win.index + pd.Timedelta(days=1)  # label by the predicted day
    fig, ax = plt.subplots(figsize=(11, 4.8), dpi=150)
    ax.axhspan(DIRTY, max(win["actual"].max(), 120) * 1.05, color="#f3d9d6", lw=0)
    ax.plot(win.index, win["actual"], color="#1d1d1f", lw=2, label="Факт (датчик консульства США)")
    ax.plot(win.index, win["cams"], color="#d1495b", lw=1.4, label="Прогноз CAMS")
    ax.plot(win.index, win["model_today"], color="#2e86ab", lw=1.4, label="Наша модель: только замеры до сегодня")
    ax.text(win.index[2], DIRTY + 3, "вредно для всех, > 55 мкг/м³", color="#a33", fontsize=9)
    ax.set_ylabel("PM2.5 за сутки, мкг/м³")
    ax.set_title("Алматы, зима 2024/25: прогноз смога на завтра", loc="left", fontsize=13)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_ylim(0, None)
    fig.tight_layout()
    fig.savefig(OUT / "winter_2024_25.png")
    print("saved", OUT / "winter_2024_25.png")


if __name__ == "__main__":
    main()
