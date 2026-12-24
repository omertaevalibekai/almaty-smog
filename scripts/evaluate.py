"""Task: at the end of day D, predict the mean PM2.5 of day D+1.

Ground truth: US diplomatic monitors (daily mean of hourly values, local time,
days with >= 18 hours). Train: everything before TEST_FROM. Test: from
TEST_FROM to the end of each city's data. The test period is never used for
tuning.

Forecasts compared (all known by the evening of day D unless noted):
  persistence      tomorrow = today
  climatology      mean of the same calendar week in the training years
  cams             CAMS (Copernicus) PM2.5 forecast for tomorrow, daily mean
  cams_calibrated  CAMS after seasonal quantile mapping fitted on training days
  model_today      gradient boosting on PM2.5 measured up to today + calendar
  model_cams       model_today + CAMS for tomorrow
  model_forecast   model_today + ECMWF weather forecast issued the day before
                   (trained on ERA5, applied to real archived forecasts)
  model_era5       model_today + ERA5 weather for tomorrow = a perfect weather
                   forecast. Upper bound, not achievable in practice.

Run: python scripts/evaluate.py   -> results/metrics.json, results/*.png, model/*.json
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from cities import CITIES, RAW, ROOT, to_local

OUT = ROOT / "results"
MODEL = ROOT / "model"
DIRTY = 55.5  # µg/m³, US AQI "Unhealthy" threshold for 24h PM2.5
TEST_FROM = pd.Timestamp("2024-02-05")  # first day with archived weather forecasts
HEATING = [11, 12, 1, 2, 3]
WEATHER = ["temperature_2m", "relative_humidity_2m", "precipitation",
           "cloud_cover", "surface_pressure", "wind_speed_10m",
           "inversion", "inversion_max"]
TODAY_FEATS = ["pm_today", "pm_yday", "pm_7d", "doy_sin", "doy_cos", "tomorrow_dow"]
METHODS = ["cams", "cams_calibrated", "persistence", "climatology",
           "model_today", "model_cams", "model_forecast", "model_era5"]


def daily(city, df, how="mean", min_hours=18):
    df = df.copy()
    df["day"] = to_local(city, df["time"]).dt.floor("D")
    g = df.drop(columns="time").groupby("day")
    out = g.agg(how)
    if min_hours:
        out = out[g.size() >= min_hours]
    return out


def weather_daily(city, city_file, mountain_file):
    w = pd.read_csv(RAW / city / city_file, parse_dates=["time"])
    m = pd.read_csv(RAW / city / mountain_file, parse_dates=["time"])
    w = w.merge(m[["time", "temperature_2m"]].rename(columns={"temperature_2m": "t_mountain"}),
                on="time", how="left")
    w["inversion"] = w["t_mountain"] - w["temperature_2m"]
    d = daily(city, w.drop(columns=["t_mountain"]), min_hours=0)
    # Precipitation and snowfall are amounts: the daily value is the sum, not the mean
    for c in ["precipitation", "snowfall"]:
        if c in w:
            d[c] = daily(city, w[["time", c]], "sum", 0)[c]
    d["inversion_max"] = daily(city, w[["time", "inversion"]], "max", 0)["inversion"]
    return d


def load(city):
    pm = pd.read_csv(RAW / city / "pm25.csv", parse_dates=["time"])
    pm = pm[(pm.pm25 >= 0) & (pm.pm25 < 1000)]
    cams = pd.read_csv(RAW / city / "cams_pm25.csv", parse_dates=["time"]).dropna()
    return (daily(city, pm)["pm25"],
            weather_daily(city, "weather_city.csv", "weather_mountain.csv"),
            weather_daily(city, "forecast_city.csv", "forecast_mountain.csv"),
            daily(city, cams)["pm2_5"])


def build(pm, era5, fc, cams):
    days = pd.date_range(pm.index.min(), pm.index.max(), freq="D")
    pm = pm.reindex(days)
    tmr = days + pd.Timedelta(days=1)
    df = pd.DataFrame(index=days)
    df["target"] = pm.shift(-1)
    df["pm_today"] = pm
    df["pm_yday"] = pm.shift(1)
    df["pm_7d"] = pm.rolling(7, min_periods=4).mean()
    doy = df.index.day_of_year
    df["doy_sin"], df["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    df["tomorrow_dow"] = tmr.day_of_week
    df["tomorrow_month"] = tmr.month
    df["week"] = tmr.isocalendar().week.astype(int).values
    for src, prefix in [(era5, "era5_"), (fc, "fc_")]:
        for c in WEATHER:
            df[prefix + c] = src[c].reindex(tmr).values
    df["cams_tomorrow"] = cams.reindex(tmr).values
    return df.dropna(subset=["target", "pm_today"])


def gbm():
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                         loss="absolute_error", random_state=0)


def fit_quantile_map(cams, obs, months):
    """Seasonal empirical quantile mapping CAMS -> observed, fitted on train days."""
    q = np.linspace(0.01, 0.99, 99)
    table = {}
    for season, is_heat in [("heating", True), ("warm", False)]:
        sel = np.isin(months, HEATING) == is_heat
        table[season] = {"cams": np.quantile(cams[sel], q).round(2).tolist(),
                         "obs": np.quantile(obs[sel], q).round(2).tolist(),
                         "n_days": int(sel.sum())}
    return table


def apply_quantile_map(table, cams, months):
    out = np.empty(len(cams))
    for i, (x, mth) in enumerate(zip(cams, months)):
        t = table["heating" if mth in HEATING else "warm"]
        qc, qo = np.array(t["cams"]), np.array(t["obs"])
        if x > qc[-1]:  # above the top quantile: keep the top offset (additive, stable)
            out[i] = qo[-1] + (x - qc[-1])
        else:
            out[i] = np.interp(x, qc, qo)
    return out


CALIB_WINDOW = pd.Timedelta(days=365)


def walk_forward_calibration(df, test):
    """Refit the quantile map at the start of every test month on the previous
    365 days only (CAMS itself changes over time, e.g. a level jump in late 2024)."""
    pairs = df.dropna(subset=["cams_tomorrow", "target"])
    out = pd.Series(index=test.index, dtype=float)
    for month_start, chunk in test.groupby(test.index.to_period("M")):
        t0 = month_start.start_time
        past = pairs[(pairs.index < t0) & (pairs.index >= t0 - CALIB_WINDOW)]
        table = fit_quantile_map(past["cams_tomorrow"].values, past["target"].values,
                                 past["tomorrow_month"].values)
        out[chunk.index] = apply_quantile_map(table, chunk["cams_tomorrow"].values,
                                              chunk["tomorrow_month"].values)
    return out


def block_bootstrap(y, p, base, n=2000, block=7, seed=0):
    """95% interval for MAE(p) - MAE(base), resampling whole weeks."""
    rng = np.random.default_rng(seed)
    err = np.abs(np.asarray(y) - np.asarray(p)) - np.abs(np.asarray(y) - np.asarray(base))
    blocks = [err[i:i + block] for i in range(0, len(err), block)]
    stats = [np.mean(np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))]))
             for _ in range(n)]
    return [round(float(np.percentile(stats, 2.5)), 2), round(float(np.percentile(stats, 97.5)), 2)]


def score(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    dirty, said = y >= DIRTY, p >= DIRTY
    tp = int((dirty & said).sum())
    return {"n_days": int(len(y)), "mae": round(float(np.mean(np.abs(y - p))), 1),
            "dirty_days": int(dirty.sum()), "dirty_caught": tp,
            "false_alarms": int((~dirty & said).sum()),
            "recall": round(tp / max(dirty.sum(), 1), 2),
            "precision": round(tp / max(said.sum(), 1), 2)}


def evaluate_city(city):
    pm, era5, fc, cams = load(city)
    df = build(pm, era5, fc, cams)
    train, test = df[df.index < TEST_FROM], df[df.index >= TEST_FROM]
    test = test.dropna(subset=["cams_tomorrow", "fc_temperature_2m"])
    tr_c = train.dropna(subset=["cams_tomorrow"])

    preds = {"cams": test["cams_tomorrow"], "persistence": test["pm_today"]}
    clim = train.groupby("week")["target"].mean()
    preds["climatology"] = test["week"].map(clim).fillna(train["target"].mean())

    preds["cams_calibrated"] = walk_forward_calibration(df, test)
    # Table for the live forecast: the latest 365 days with ground truth
    recent = df.dropna(subset=["cams_tomorrow", "target"])
    recent = recent[recent.index >= recent.index.max() - CALIB_WINDOW]
    qm = fit_quantile_map(recent["cams_tomorrow"].values, recent["target"].values,
                          recent["tomorrow_month"].values)
    qm["fitted_on"] = f"{recent.index.min().date()} .. {recent.index.max().date()}"

    era5_feats = TODAY_FEATS + ["era5_" + c for c in WEATHER]
    fc_feats = TODAY_FEATS + ["fc_" + c for c in WEATHER]
    for name, tr, feats, test_feats in [
        ("model_today", train, TODAY_FEATS, TODAY_FEATS),
        ("model_cams", tr_c, TODAY_FEATS + ["cams_tomorrow"], TODAY_FEATS + ["cams_tomorrow"]),
        ("model_era5", train, era5_feats, era5_feats),
        # trained on ERA5 (the only long history), applied to real forecasts
        ("model_forecast", train, era5_feats, fc_feats),
    ]:
        m = gbm().fit(tr[feats], tr["target"])
        X = test[test_feats].copy()
        X.columns = feats
        preds[name] = pd.Series(m.predict(X), index=test.index)

    heat = train[train["tomorrow_month"].isin([11, 12, 1, 2])]
    corr = {c: round(float(heat["target"].corr(heat["era5_" + c], method="spearman")), 2)
            for c in ["inversion_max", "wind_speed_10m", "temperature_2m"]}
    corr["pm_today"] = round(float(heat["target"].corr(heat["pm_today"], method="spearman")), 2)
    dirty = test[test["target"] >= DIRTY]
    res = {
        "name": CITIES[city]["name"],
        "train": f"{train.index.min().date()} .. {train.index.max().date()} ({len(train)} days)",
        "test": f"{test.index.min().date()} .. {test.index.max().date()} ({len(test)} days)",
        "train_days_with_cams": len(tr_c),
        "scores": {k: score(test["target"], preds[k]) for k in METHODS},
        "mae_minus_persistence_95ci": {
            k: block_bootstrap(test["target"], preds[k], test["pm_today"])
            for k in METHODS if k != "persistence"},
        "cams_rank_corr_test": round(float(test["target"].corr(test["cams_tomorrow"], method="spearman")), 2),
        "cams_on_dirty_days_median": round(float(dirty["cams_tomorrow"].median()), 1) if len(dirty) else None,
        "cams_test_max": round(float(test["cams_tomorrow"].max()), 1),
        "spearman_heating_season_train": corr,
    }
    MODEL.mkdir(exist_ok=True)
    (MODEL / f"cams_qm_{city}.json").write_text(json.dumps(qm))
    out = pd.DataFrame({"actual": test["target"], **{k: preds[k] for k in METHODS}})
    out.index.name = "day_before"
    out.round(1).to_csv(OUT / f"test_predictions_{city}.csv")
    return res, out


def plot_winters(outs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(outs), 1, figsize=(11, 3.3 * len(outs)), dpi=150, sharex=True)
    for ax, (city, t) in zip(axes, outs.items()):
        win = t.loc["2024-11-01":"2025-02-28"].copy()
        win = win.reindex(pd.date_range("2024-11-01", "2025-02-28"))  # gaps break the lines
        win.index = win.index + pd.Timedelta(days=1)  # label by the predicted day
        top = max(win["actual"].max(), 120) * 1.05
        ax.axhspan(DIRTY, top, color="#f3d9d6", lw=0)
        ax.plot(win.index, win["actual"], color="#1d1d1f", lw=2, label="Факт (датчик консульства США)")
        ax.plot(win.index, win["cams"], color="#d1495b", lw=1.4, label="CAMS (Copernicus)")
        ax.plot(win.index, win["cams_calibrated"], color="#2e86ab", lw=1.4,
                label="CAMS после калибровки по замерам")
        ax.set_title(CITIES[city]["name"], loc="left", fontsize=12)
        ax.set_ylim(0, top)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylabel("PM2.5, мкг/м³")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Прогноз смога на завтра, зима 2024/25. Розовая зона - вредно для всех (> 55 мкг/м³)",
                 x=0.01, ha="left", fontsize=13)
    fig.legend(handles, labels, frameon=False, fontsize=9, ncol=3, loc="upper left",
               bbox_to_anchor=(0.01, 0.965))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "winter_2024_25.png")


def plot_caught(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    show = [("cams", "CAMS", "#d1495b"), ("cams_calibrated", "CAMS + калибровка", "#2e86ab"),
            ("persistence", "«Завтра как сегодня»", "#8d8d8d"),
            ("model_forecast", "Модель + прогноз погоды", "#1d1d1f")]
    cities = list(results)
    x = np.arange(len(cities))
    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=150)
    w = 0.2
    for i, (k, label, color) in enumerate(show):
        vals = [results[c]["scores"][k]["recall"] * 100 for c in cities]
        bars = ax.bar(x + (i - 1.5) * w, vals, w, label=label, color=color)
        ax.bar_label(bars, labels=[f"{v:.0f}%\n{results[c]['scores'][k]['false_alarms']} л.т."
                                   for v, c in zip(vals, cities)], fontsize=7.5, padding=2)
    ax.set_xticks(x, [f"{results[c]['name']}\n{results[c]['scores']['cams']['dirty_days']} грязных дней"
                      for c in cities])
    ax.set_ylabel("Сколько грязных дней предсказано")
    ax.set_ylim(0, 115)
    ax.set_yticks(range(0, 101, 20))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, ncol=4, loc="upper left")
    ax.set_title("Какая доля дней со смогом (> 55 мкг/м³) была предсказана накануне\n"
                 "л.т. - ложные тревоги: обещали смог, а его не было", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "dirty_days_caught.png")


def main():
    OUT.mkdir(exist_ok=True)
    cities = sys.argv[1:] or list(CITIES)
    results, outs = {}, {}
    for c in cities:
        results[c], outs[c] = evaluate_city(c)
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    for c, r in results.items():
        print(f"\n{r['name']}  test {r['test']}  dirty {r['scores']['cams']['dirty_days']}")
        for k, s in r["scores"].items():
            ci = r["mae_minus_persistence_95ci"].get(k, "")
            print(f"  {k:16s} mae {s['mae']:5.1f}  caught {s['dirty_caught']:3d}  "
                  f"false {s['false_alarms']:3d}  vs persistence {ci}")
    if set(cities) == set(CITIES):
        plot_winters(outs)
        plot_caught(results)
    for f in ["test_predictions.csv"]:  # leftovers from the single-city version
        (OUT / f).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
