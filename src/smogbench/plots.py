"""Figures for the README, built from results/ only (no data access needed)."""

import json

import matplotlib
import numpy as np
import pandas as pd

from .config import CITIES, DIRTY, RESULTS_DIR

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"cams": "#d1495b", "cams_calibrated": "#2e86ab", "persistence": "#8d8d8d", "gbm_forecast": "#1d1d1f"}
LABELS = {
    "cams": "CAMS",
    "cams_calibrated": "CAMS + калибровка",
    "persistence": "«Завтра как сегодня»",
    "gbm_forecast": "Модель + прогноз погоды",
}


def _preds(name):
    df = pd.read_csv(RESULTS_DIR / "predictions" / f"{name}.csv", parse_dates=["day"])
    return df.set_index(["city", "day"])


def winter(out):
    fact = _preds("cams")["actual"]
    lines = {k: _preds(k)["predicted"] for k in ("cams", "cams_calibrated")}
    fig, axes = plt.subplots(len(CITIES), 1, figsize=(11, 3.3 * len(CITIES)), dpi=150, sharex=True)
    days = pd.date_range("2024-11-01", "2025-02-28")
    for ax, city in zip(axes, CITIES, strict=True):

        def series(s, city=city):
            s = s.xs(city).reindex(days)  # gaps break the lines
            s.index = s.index + pd.Timedelta(days=1)  # label by the forecast day
            return s

        f = series(fact)
        top = max(f.max(), 120) * 1.05
        ax.axhspan(DIRTY, top, color="#f3d9d6", lw=0)
        ax.plot(f.index, f, color="#1d1d1f", lw=2, label="Факт (датчик консульства США)")
        for k, s in lines.items():
            s = series(s)
            ax.plot(s.index, s, color=COLORS[k], lw=1.4, label=LABELS[k])
        ax.set_title(CITIES[city]["name"], loc="left", fontsize=12)
        ax.set_ylim(0, top)
        ax.set_ylabel("PM2.5, мкг/м³")
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(
        "Прогноз PM2.5 на завтра, зима 2024/25. Розовая зона - вредно для всех (> 55 мкг/м³)",
        x=0.01,
        ha="left",
        fontsize=13,
    )
    fig.legend(handles, labels, frameon=False, fontsize=9, ncol=3, loc="upper left", bbox_to_anchor=(0.01, 0.965))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out)
    plt.close(fig)


def caught(out):
    res = {k: json.loads((RESULTS_DIR / "models" / f"{k}.json").read_text(encoding="utf-8")) for k in COLORS}
    cities = list(CITIES)
    x = np.arange(len(cities))
    w = 0.2
    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=150)
    for i, k in enumerate(COLORS):
        vals = [res[k]["cities"][c]["recall"] * 100 for c in cities]
        bars = ax.bar(x + (i - 1.5) * w, vals, w, label=LABELS[k], color=COLORS[k])
        ax.bar_label(
            bars,
            labels=[f"{v:.0f}%\n{res[k]['cities'][c]['false_alarms']} л.т." for v, c in zip(vals, cities, strict=True)],
            fontsize=7.5,
            padding=2,
        )
    ax.set_xticks(x, [f"{CITIES[c]['name']}\n{res['cams']['cities'][c]['dirty_days']} дней со смогом" for c in cities])
    ax.set_ylabel("Доля предсказанных дней со смогом")
    ax.set_ylim(0, 115)
    ax.set_yticks(range(0, 101, 20))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, ncol=4, loc="upper left")
    ax.set_title(
        "Какая доля дней со смогом (> 55 мкг/м³) была предсказана накануне\n"
        "л.т. - ложные тревоги: обещали смог, а его не было",
        loc="left",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def all_figures():
    d = RESULTS_DIR / "figures"
    d.mkdir(parents=True, exist_ok=True)
    winter(d / "winter_2024_25.png")
    caught(d / "dirty_days_caught.png")
    return d
