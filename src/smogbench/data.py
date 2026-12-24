"""Raw data: download from the original sources, freeze into a snapshot, load as daily series.

Sources (all free, no API keys, CC BY 4.0):
  pm25.csv              US diplomatic monitor, hourly (OpenAQ S3 archive)
  weather_city.csv      ERA5 reanalysis, hourly (Open-Meteo Historical API)
  weather_mountain.csv  ERA5 on the nearest slope (inversion proxy)
  forecast_city.csv     ECMWF IFS forecast issued the day before (Open-Meteo Previous Runs API)
  forecast_mountain.csv same, on the slope
  cams_pm25.csv         CAMS PM2.5 forecast (Open-Meteo Air Quality API)
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import re
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

from .config import CITIES, DATA_DIR, DATA_SNAPSHOT, to_local

S3 = "https://openaq-data-archive.s3.amazonaws.com"
START, END = "2019-01-01", "2025-12-31"
FORECAST_START = "2024-02-05"
CAMS_START = "2022-08-01"
FILES = [
    "pm25.csv",
    "weather_city.csv",
    "weather_mountain.csv",
    "forecast_city.csv",
    "forecast_mountain.csv",
    "cams_pm25.csv",
]
WEATHER_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "precipitation",
    "snowfall",
    "snow_depth",
    "cloud_cover",
    "surface_pressure",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "boundary_layer_height",
    "shortwave_radiation",
]
FORECAST_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "cloud_cover",
    "surface_pressure",
    "wind_speed_10m",
]
SUM_VARS = ("precipitation", "snowfall")  # amounts: daily value is a sum, not a mean


# ---------------------------------------------------------------- download


def _list_keys(session, prefix):
    keys, token = [], None
    while True:
        url = f"{S3}/?list-type=2&prefix={prefix}"
        if token:
            url += "&continuation-token=" + quote(token, safe="")
        xml = session.get(url, timeout=60).text
        keys += re.findall(r"<Key>([^<]+)</Key>", xml)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", xml)
        if not m:
            return keys
        token = m.group(1)


def _fetch_pm25(session, cfg, out):
    keys = _list_keys(session, f"records/csv.gz/locationid={cfg['openaq_id']}/")

    def get(key):
        r = session.get(f"{S3}/{key}", timeout=60)
        r.raise_for_status()
        return pd.read_csv(io.BytesIO(gzip.decompress(r.content)))

    with ThreadPoolExecutor(16) as ex:
        df = pd.concat(list(ex.map(get, keys)), ignore_index=True)
    df = df[df["parameter"] == "pm25"].copy()
    df["time"] = pd.to_datetime(df["datetime"], utc=True).dt.tz_localize(None)
    df = df[["time", "value"]].rename(columns={"value": "pm25"})
    df = df.drop_duplicates("time").sort_values("time")
    df.to_csv(out / "pm25.csv", index=False)
    print(f"  pm25.csv: {len(df)} rows, {df.time.min()} .. {df.time.max()}")


def _open_meteo(session, url, params, path):
    r = session.get(url, params=params, timeout=300)
    if r.status_code != 200:
        print(f"  {path.name}: HTTP {r.status_code} {r.text[:300]}", file=sys.stderr)
        r.raise_for_status()
    df = pd.DataFrame(r.json()["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    df.columns = [c.replace("_previous_day1", "") for c in df.columns]
    df.to_csv(path, index=False)
    print(f"  {path.name}: {len(df)} rows")


def fetch(cities=None, data_dir: Path = DATA_DIR):
    """Download everything from the original sources. Slow; prefer `download_snapshot`."""
    session = requests.Session()
    for key in cities or CITIES:
        cfg = CITIES[key]
        out = data_dir / key
        out.mkdir(parents=True, exist_ok=True)
        print(f"{key}:")
        city = dict(latitude=cfg["lat"], longitude=cfg["lon"])
        _fetch_pm25(session, cfg, out)
        era5 = "https://archive-api.open-meteo.com/v1/archive"
        span = dict(start_date=START, end_date=END, timezone="GMT")
        _open_meteo(session, era5, {**city, **span, "hourly": ",".join(WEATHER_VARS)}, out / "weather_city.csv")
        _open_meteo(
            session,
            era5,
            {**cfg["mountain"], **span, "hourly": "temperature_2m,wind_speed_10m"},
            out / "weather_mountain.csv",
        )
        prev = "https://previous-runs-api.open-meteo.com/v1/forecast"
        fspan = dict(start_date=FORECAST_START, end_date=END, timezone="GMT", models="ecmwf_ifs025")
        _open_meteo(
            session,
            prev,
            {**city, **fspan, "hourly": ",".join(v + "_previous_day1" for v in FORECAST_VARS)},
            out / "forecast_city.csv",
        )
        _open_meteo(
            session,
            prev,
            {**cfg["mountain"], **fspan, "hourly": "temperature_2m_previous_day1"},
            out / "forecast_mountain.csv",
        )
        aq = "https://air-quality-api.open-meteo.com/v1/air-quality"
        _open_meteo(
            session,
            aq,
            {**city, "start_date": CAMS_START, "end_date": END, "timezone": "GMT", "hourly": "pm2_5"},
            out / "cams_pm25.csv",
        )


# ---------------------------------------------------------------- snapshot


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest(data_dir: Path = DATA_DIR) -> dict:
    files = {f"{c}/{f}": sha256(data_dir / c / f) for c in CITIES for f in FILES}
    return {"version": DATA_SNAPSHOT["version"], "files": files}


def make_snapshot(out: Path, data_dir: Path = DATA_DIR) -> str:
    """Pack data_dir into a reproducible tar.gz with manifest.json. Returns its sha256."""
    m = manifest(data_dir)
    m["created_utc"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ")
    (data_dir / "manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    with tarfile.open(out, "w:gz") as tar:
        for name in ["manifest.json", *m["files"]]:
            info = tar.gettarinfo(data_dir / name, arcname=name)
            info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
            with open(data_dir / name, "rb") as f:
                tar.addfile(info, f)
    return sha256(out)


def verify(data_dir: Path = DATA_DIR) -> list[str]:
    """Files whose checksum differs from data_dir/manifest.json (empty list = all good)."""
    expected = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))["files"]
    return [name for name, h in expected.items() if not (data_dir / name).exists() or sha256(data_dir / name) != h]


def download_snapshot(data_dir: Path = DATA_DIR):
    data_dir.mkdir(parents=True, exist_ok=True)
    tmp = data_dir / "snapshot.tar.gz"
    with requests.get(DATA_SNAPSHOT["url"], stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    if DATA_SNAPSHOT["sha256"] and sha256(tmp) != DATA_SNAPSHOT["sha256"]:
        raise RuntimeError("snapshot checksum mismatch")
    with tarfile.open(tmp) as tar:
        tar.extractall(data_dir, filter="data")
    tmp.unlink()
    bad = verify(data_dir)
    if bad:
        raise RuntimeError(f"files differ from manifest: {bad}")


# ---------------------------------------------------------------- daily series


def daily(city: str, df: pd.DataFrame, how="mean", min_hours: int = 18) -> pd.DataFrame:
    """Aggregate hourly rows (naive UTC 'time') to local calendar days."""
    df = df.copy()
    df["day"] = to_local(city, df["time"]).dt.floor("D")
    g = df.drop(columns="time").groupby("day")
    out = g.agg(how)
    if min_hours:
        out = out[g.size() >= min_hours]
    return out


def _weather_daily(city, city_file, mountain_file, data_dir):
    w = pd.read_csv(data_dir / city / city_file, parse_dates=["time"])
    m = pd.read_csv(data_dir / city / mountain_file, parse_dates=["time"])
    w = w.merge(m[["time", "temperature_2m"]].rename(columns={"temperature_2m": "t_mountain"}), on="time", how="left")
    w["inversion"] = w["t_mountain"] - w["temperature_2m"]
    d = daily(city, w.drop(columns=["t_mountain"]), min_hours=0)
    for c in SUM_VARS:
        if c in w:
            d[c] = daily(city, w[["time", c]], "sum", 0)[c]
    d["inversion_max"] = daily(city, w[["time", "inversion"]], "max", 0)["inversion"]
    return d


def load(city: str, data_dir: Path = DATA_DIR):
    """Daily PM2.5 (>= 18 hours), ERA5 weather, day-ahead ECMWF forecast, CAMS daily mean."""
    pm = pd.read_csv(data_dir / city / "pm25.csv", parse_dates=["time"])
    pm = pm[(pm.pm25 >= 0) & (pm.pm25 < 1000)]
    cams = pd.read_csv(data_dir / city / "cams_pm25.csv", parse_dates=["time"]).dropna()
    return (
        daily(city, pm)["pm25"],
        _weather_daily(city, "weather_city.csv", "weather_mountain.csv", data_dir),
        _weather_daily(city, "forecast_city.csv", "forecast_mountain.csv", data_dir),
        daily(city, cams)["pm2_5"],
    )
