"""Daily live forecast: CAMS PM2.5 for tomorrow, raw and calibrated.

Runs every evening in GitHub Actions (.github/workflows/live.yml):
  1. For each city, take the CAMS forecast for tomorrow (local day) and apply
     the latest calibration table from model/cams_qm_<city>.json.
  2. Append to forecasts/log.csv. A forecast is never rewritten after it is published.
  3. If OPENAQ_API_KEY is set, fill in the observed daily mean for past days
     (median over OpenAQ PM2.5 stations within 15 km of the city point).
  4. Render docs/index.html (GitHub Pages).

Run: python scripts/live.py
"""
import html
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

from cities import CITIES, ROOT, to_local, utc_offset_hours
from evaluate import DIRTY, apply_quantile_map

LOG = ROOT / "forecasts" / "log.csv"
DOCS = ROOT / "docs"
COLUMNS = ["issued_utc", "city", "day", "cams", "cams_calibrated", "observed", "observed_stations"]
OPENAQ = "https://api.openaq.org/v3"


def category(v):
    if v is None or pd.isna(v):
        return ("нет данных", "na")
    if v >= DIRTY:
        return ("вредно для всех", "bad")
    if v >= 35.5:
        return ("вредно для чувствительных", "mid")
    return ("приемлемо", "ok")


def tomorrow_local(city, now):
    off = int(utc_offset_hours(city, pd.DatetimeIndex([now.replace(tzinfo=None)]))[0])
    return (now + timedelta(hours=off)).date() + timedelta(days=1)


def cams_tomorrow(city, cfg, day):
    r = requests.get("https://air-quality-api.open-meteo.com/v1/air-quality", timeout=60, params=dict(
        latitude=cfg["lat"], longitude=cfg["lon"], hourly="pm2_5", forecast_days=3, timezone="GMT"))
    r.raise_for_status()
    h = pd.DataFrame(r.json()["hourly"])
    h["time"] = pd.to_datetime(h["time"])
    h["day"] = to_local(city, h["time"]).dt.date
    v = h.loc[h["day"] == day, "pm2_5"].dropna()
    if len(v) < 18:
        return None
    return float(v.mean())


def calibrate(city, value, day):
    table = json.loads((ROOT / "model" / f"cams_qm_{city}.json").read_text())
    return float(apply_quantile_map(table, np.array([value]), np.array([day.month]))[0])


_last_call = [0.0]
MAX_SENSORS = 15  # per city and day; the free OpenAQ tier allows ~60 requests a minute
MIN_STATIONS = 3  # fewer stations = one sensor can be broken; report nothing


def openaq_get(path, key, **params):
    """GET with a pause between calls and a retry after HTTP 429 (rate limit)."""
    for attempt in range(4):
        wait = 1.1 - (time.monotonic() - _last_call[0])
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.monotonic()
        r = requests.get(f"{OPENAQ}{path}", headers={"X-API-Key": key}, params=params, timeout=60)
        if r.status_code == 429 and attempt < 3:
            reset = r.headers.get("x-ratelimit-reset", "")
            time.sleep(min(int(reset) if reset.isdigit() else 30, 90) + 1)
            continue
        r.raise_for_status()
        return r.json()["results"]


def observed_daily(city, cfg, day, key):
    """Median over nearby stations of the daily mean PM2.5 (local day, >= 18 hours)."""
    locs = openaq_get("/locations", key, coordinates=f"{cfg['lat']},{cfg['lon']}",
                      radius=15000, parameters_id=2, limit=100)
    start = pd.Timestamp(day) - pd.Timedelta(hours=7)
    end = pd.Timestamp(day) + pd.Timedelta(hours=31)
    # Only stations that reported after the start of the day, nearest first
    def last_seen(loc):
        last = (loc.get("datetimeLast") or {}).get("utc")
        return pd.Timestamp(last).tz_convert(None) if last else None

    alive = [loc for loc in locs if last_seen(loc) is not None and last_seen(loc) >= start]
    alive.sort(key=lambda loc: loc.get("distance") or 0)
    sensors = [s for loc in alive for s in loc.get("sensors", [])
               if s.get("parameter", {}).get("name") == "pm25"][:MAX_SENSORS]
    means = []
    for s in sensors:
        rows = openaq_get(f"/sensors/{s['id']}/hours", key, limit=100,
                          datetime_from=start.isoformat() + "Z", datetime_to=end.isoformat() + "Z")
        if not rows:
            continue
        t = pd.to_datetime([r["period"]["datetimeFrom"]["utc"] for r in rows], utc=True).tz_localize(None)
        df = pd.DataFrame({"time": t, "v": [r["value"] for r in rows]})
        df = df[(df["v"] >= 0) & (df["v"] < 1000)]
        df = df[to_local(city, df["time"]).dt.date == day]
        if len(df) >= 18:
            means.append(float(df["v"].mean()))
    if len(means) < MIN_STATIONS:
        return None, len(means)
    return float(np.median(means)), len(means)


def update_observations(log, key):
    today = datetime.now(timezone.utc).date()
    todo = log[log["observed"].isna() & (pd.to_datetime(log["day"]).dt.date < today)
               & (pd.to_datetime(log["day"]).dt.date >= today - timedelta(days=10))]
    for i, row in todo.iterrows():
        try:
            v, n = observed_daily(row["city"], CITIES[row["city"]],
                                  pd.Timestamp(row["day"]).date(), key)
        except requests.HTTPError as e:
            print(f"openaq {row['city']} {row['day']}: {e}")
            continue
        if v is not None:
            log.loc[i, ["observed", "observed_stations"]] = [round(v, 1), n]
    return log


def render(log):
    DOCS.mkdir(exist_ok=True)
    last = log.sort_values("issued_utc").groupby("city").tail(1).set_index("city")
    cards = []
    for c, cfg in CITIES.items():
        if c not in last.index:
            continue
        r = last.loc[c]
        label, cls = category(r["cams_calibrated"])
        cards.append(f"""<div class="card {cls}"><div class="city">{cfg['name']}</div>
<div class="day">прогноз на {pd.Timestamp(r['day']):%d.%m.%Y}</div>
<div class="value">{r['cams_calibrated']:.0f}<span> мкг/м³</span></div>
<div class="label">{label}</div>
<div class="raw">CAMS без калибровки: {r['cams']:.0f}</div></div>""")
    hist = log.sort_values(["day", "city"], ascending=[False, True]).head(60)
    rows = []
    for _, r in hist.iterrows():
        obs = "-" if pd.isna(r["observed"]) else f"{r['observed']:.0f}"
        rows.append(f"<tr><td>{pd.Timestamp(r['day']):%d.%m.%Y}</td><td>{html.escape(CITIES[r['city']]['name'])}</td>"
                    f"<td>{r['cams']:.0f}</td><td>{r['cams_calibrated']:.0f}</td><td>{obs}</td></tr>")
    checked = log.dropna(subset=["observed"])
    if len(checked):
        dirty = checked["observed"] >= DIRTY
        said = checked["cams_calibrated"] >= DIRTY
        track = (f"Проверено дней: {len(checked)}. Дней со смогом: {int(dirty.sum())}, из них предсказано: "
                 f"{int((dirty & said).sum())}. Ложных тревог: {int((~dirty & said).sum())}.")
    else:
        track = "Факт появится на следующий день после первого прогноза."
    page = f"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Смог завтра: Алматы, Бишкек, Ташкент</title>
<style>
body{{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#fafaf8;color:#1d1d1f}}
main{{max-width:880px;margin:0 auto;padding:32px 20px 60px}}
h1{{font-size:28px;margin:0 0 6px}} p{{line-height:1.5;color:#444}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px;margin:24px 0}}
.card{{background:#fff;border-radius:14px;padding:18px;border:1px solid #e6e6e3}}
.card.bad{{border-color:#d1495b;background:#fdf1f0}} .card.mid{{border-color:#e9a23b;background:#fdf7ec}}
.city{{font-weight:600;font-size:18px}} .day{{color:#777;font-size:13px}}
.value{{font-size:40px;font-weight:700;margin-top:8px}} .value span{{font-size:14px;font-weight:400;color:#777}}
.label{{font-weight:600}} .raw{{color:#777;font-size:13px;margin-top:6px}}
table{{border-collapse:collapse;width:100%;font-size:14px;background:#fff}}
th,td{{padding:6px 10px;border-bottom:1px solid #eee;text-align:left}} th{{color:#777;font-weight:500}}
img{{max-width:100%;border-radius:10px;border:1px solid #eee;margin:12px 0}}
.note{{font-size:13px;color:#777}}
</style></head><body><main>
<h1>Смог завтра</h1>
<p>Каждый вечер публикуем прогноз среднесуточного PM2.5 на завтра и больше его не меняем. Через месяц любой сможет проверить, насколько он был точен.
Прогноз - это глобальная модель CAMS (Copernicus), откалиброванная по историческим замерам датчиков консульств США. Почему калибровка нужна, видно на графике ниже.</p>
<div class="cards">{''.join(cards)}</div>
<p><b>Счёт попаданий.</b> {track}</p>
<img src="https://raw.githubusercontent.com/omertaevalibekai/almaty-smog/main/results/dirty_days_caught.png" alt="Доля дней со смогом, предсказанных накануне, в Алматы, Бишкеке и Ташкенте">
<h2>Журнал прогнозов</h2>
<table><thead><tr><th>День</th><th>Город</th><th>CAMS</th><th>После калибровки</th><th>Факт</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<p class="note">Факт - медиана среднесуточного PM2.5 по станциям OpenAQ в радиусе 15 км (нужно минимум 3 станции). Сейчас столько живых станций есть только в Алматы; в Бишкеке и Ташкенте факт не публикуется. Это в основном недорогие датчики, а калибровка обучена на датчике консульства США, поэтому сравнение приблизительное.<br>
Шкала: до 35 - приемлемо, 35-55 - вредно для чувствительных, больше 55 - вредно для всех (US AQI, 24 часа).
Это исследовательский проект, не медицинский совет. Официальные предупреждения: Казгидромет, Кыргызгидромет, Узгидромет.
Калибровка обучена на данных до {html.escape(json.loads((ROOT / 'model' / 'cams_qm_almaty.json').read_text())['fitted_on'].split(' .. ')[1])} (Алматы); если CAMS снова изменится, она устареет.
Код и данные: <a href="https://github.com/omertaevalibekai/almaty-smog">github.com/omertaevalibekai/almaty-smog</a>.
Обновлено {datetime.now(timezone.utc):%d.%m.%Y %H:%M} UTC.</p>
</main></body></html>
"""
    (DOCS / "index.html").write_text(page, encoding="utf-8")


def selftest():
    """Check the OpenAQ key and the observation code on yesterday's data. Prints no secrets."""
    key = os.environ.get("OPENAQ_API_KEY", "")
    print(f"OPENAQ_API_KEY: {'set, ' + str(len(key)) + ' chars' if key else 'EMPTY or missing'}")
    if not key:
        raise SystemExit(1)
    now = datetime.now(timezone.utc)
    ok = 0
    for c, cfg in CITIES.items():
        day = tomorrow_local(c, now) - timedelta(days=2)
        try:
            locs = openaq_get("/locations", key, coordinates=f"{cfg['lat']},{cfg['lon']}",
                              radius=15000, parameters_id=2, limit=100)
            v, n = observed_daily(c, cfg, day, key)
        except requests.HTTPError as e:
            print(f"{c}: HTTP error {e.response.status_code}")
            continue
        print(f"{c} {day}: {len(locs)} PM2.5 locations within 15 km ({sum(1 for l in locs if (l.get('datetimeLast') or {}).get('utc', '') >= str(day))} alive), "
              f"{n} with a full day, median daily mean = {v if v is None else round(v, 1)}")
        ok += v is not None
    print(f"cities with an observation: {ok}/{len(CITIES)}")


def main():
    if "--selftest" in sys.argv:
        return selftest()
    now = datetime.now(timezone.utc)
    log = pd.read_csv(LOG) if LOG.exists() else pd.DataFrame(columns=COLUMNS)
    for c, cfg in CITIES.items():
        day = tomorrow_local(c, now)
        if ((log["city"] == c) & (log["day"] == str(day))).any():
            print(f"{c} {day}: already published, not changing it")
            continue
        raw = cams_tomorrow(c, cfg, day)
        if raw is None:
            print(f"{c} {day}: CAMS incomplete, skipped")
            continue
        cal = calibrate(c, raw, day)
        log.loc[len(log)] = [now.strftime("%Y-%m-%dT%H:%MZ"), c, str(day), round(raw, 1), round(cal, 1), None, None]
        print(f"{c} {day}: CAMS {raw:.1f} -> calibrated {cal:.1f} ({category(cal)[0]})")
    key = os.environ.get("OPENAQ_API_KEY")
    if key:
        log = update_observations(log, key)
    LOG.parent.mkdir(exist_ok=True)
    log.to_csv(LOG, index=False)
    render(log)


if __name__ == "__main__":
    main()
