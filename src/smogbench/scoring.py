"""Score a model file on the frozen test period, leak-proof by construction.

A model file (see models/README.md) defines NAME, DESCRIPTION, ORACLE and a class
`Model` with two methods:

    fit(train, city)      train: all rows before TEST_FROM, *with* the target
    predict(history)      history: every row up to and including day D, *without*
                          the target column; return the forecast for D+1

The scorer walks through the test period one day at a time, so a model never sees
a row after the day it forecasts, and never sees a test target directly. Targets
of past days are still available the honest way: through pm_today (features.past_targets).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .config import BENCHMARK_VERSION, CITIES, DATA_DIR, RESULTS_DIR, TEST_FROM
from .data import load, sha256
from .features import build
from .metrics import block_bootstrap, score, skill

REFERENCE = "persistence"
TOLERANCE = {"mae": 0.05, "ci": 0.1, "counts": 1}


def load_model_module(path: Path):
    spec = importlib.util.spec_from_file_location(f"smogbench_model_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for attr in ("NAME", "DESCRIPTION", "Model"):
        if not hasattr(mod, attr):
            raise ValueError(f"{path}: missing {attr}")
    return mod


def city_frames(city: str, data_dir: Path = DATA_DIR):
    df = build(*load(city, data_dir))
    test_mask = (df.index >= TEST_FROM) & df["cams_tomorrow"].notna() & df["fc_temperature_2m"].notna()
    return df, df[df.index < TEST_FROM], df[test_mask]


def predict_city(mod, city: str, data_dir: Path = DATA_DIR) -> pd.Series:
    df, train, test = city_frames(city, data_dir)
    model = mod.Model()
    model.fit(train.copy(), city)
    visible = df.drop(columns="target")
    preds = {}
    for day in test.index:
        history = visible.loc[:day]
        preds[day] = float(model.predict(history))
    return pd.Series(preds, name=mod.NAME)


def score_model(
    path: Path, data_dir: Path = DATA_DIR, reference_preds: dict | None = None
) -> tuple[dict, pd.DataFrame]:
    mod = load_model_module(path)
    result = {
        "name": mod.NAME,
        "description": mod.DESCRIPTION,
        "oracle": bool(getattr(mod, "ORACLE", False)),
        "file": path.name,
        "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest()[:16],
        "benchmark_version": BENCHMARK_VERSION,
        "smogbench_version": __version__,
        "data_manifest_sha256": sha256(data_dir / "manifest.json")[:16]
        if (data_dir / "manifest.json").exists()
        else None,
        "cities": {},
    }
    predictions = []
    for city in CITIES:
        _, _, test = city_frames(city, data_dir)
        p = predict_city(mod, city, data_dir)
        y = test["target"]
        ref = test["pm_today"] if reference_preds is None else reference_preds[city]
        s = score(y, p)
        s["skill_vs_persistence"] = skill(s["mae"], float(np.mean(np.abs(y - ref))))
        s["mae_minus_persistence_95ci"] = block_bootstrap(y, p, ref)
        s["test_period"] = f"{test.index.min().date()} .. {test.index.max().date()}"
        result["cities"][city] = s
        predictions.append(
            pd.DataFrame(
                {"city": city, "day": test.index.date, "actual": y.round(2).values, "predicted": p.round(2).values}
            )
        )
    result["mean_skill"] = round(float(np.mean([c["skill_vs_persistence"] for c in result["cities"].values()])), 3)
    return result, pd.concat(predictions, ignore_index=True)


def save(result: dict, predictions: pd.DataFrame, out_dir: Path = RESULTS_DIR):
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)
    (out_dir / "models" / f"{result['name']}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    predictions.to_csv(out_dir / "predictions" / f"{result['name']}.csv", index=False)


def compare(committed: dict, fresh: dict) -> list[str]:
    """Differences beyond tolerance between a committed result and a fresh run."""
    problems = []
    for city, a in committed["cities"].items():
        b = fresh["cities"].get(city)
        if b is None:
            problems.append(f"{city}: missing")
            continue
        if abs(a["mae"] - b["mae"]) > TOLERANCE["mae"]:
            problems.append(f"{city}: mae {a['mae']} vs {b['mae']}")
        for k in ("dirty_caught", "false_alarms"):
            if abs(a[k] - b[k]) > TOLERANCE["counts"]:
                problems.append(f"{city}: {k} {a[k]} vs {b[k]}")
        for i in (0, 1):
            if abs(a["mae_minus_persistence_95ci"][i] - b["mae_minus_persistence_95ci"][i]) > TOLERANCE["ci"]:
                problems.append(f"{city}: ci {a['mae_minus_persistence_95ci']} vs {b['mae_minus_persistence_95ci']}")
                break
    return problems


def leaderboard(results_dir: Path = RESULTS_DIR) -> str:
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((results_dir / "models").glob("*.json"))]
    rows.sort(key=lambda r: (r["oracle"], -r["mean_skill"]))
    cities = list(CITIES)
    head = (
        "| # | Модель | Средний skill | "
        + " | ".join(f"{CITIES[c]['name']}: MAE · поймано · ложн." for c in cities)
        + " |"
    )
    lines = [
        "# Таблица результатов",
        "",
        "Генерируется командой `smogbench leaderboard`, не редактировать вручную.",
        "",
        "Skill = 1 - MAE / MAE(«завтра как сегодня»): 0 - не лучше простого правила, больше - лучше. "
        "Поймано - сколько дней со смогом (> 55 мкг/м³) предсказано накануне; ложн. - ложные тревоги. "
        "**Жирным** отмечено, где 95% интервал разницы MAE с «завтра как сегодня» целиком ниже нуля.",
        "",
        head,
        "|" + "---|" * (3 + len(cities)),
    ]
    rank = 0
    for r in rows:
        cells = []
        for c in cities:
            s = r["cities"][c]
            mae = f"**{s['mae']:.1f}**" if s["mae_minus_persistence_95ci"][1] < 0 else f"{s['mae']:.1f}"
            cells.append(f"{mae} · {s['dirty_caught']}/{s['dirty_days']} · {s['false_alarms']}")
        if r["oracle"]:
            pos, name = "-", f"[`{r['name']}`](models/{r['file']}) *(оракул)*"
        else:
            rank += 1
            pos, name = str(rank), f"[`{r['name']}`](models/{r['file']})"
        lines.append(f"| {pos} | {name} | {r['mean_skill']:+.3f} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "*Оракул* использует данные, недоступные в момент прогноза (фактическую погоду завтра). "
        "Это верхняя граница, в рейтинге не участвует.",
        "",
    ]
    return "\n".join(lines)
