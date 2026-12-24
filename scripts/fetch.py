"""Download all raw data into data/raw/<city>/. Free sources, no API keys.

Per city:
  pm25.csv              US diplomatic monitor, hourly (OpenAQ S3 archive)
  weather_city.csv      ERA5 reanalysis, hourly (Open-Meteo Historical API)
  weather_mountain.csv  ERA5 on the nearest slope (inversion proxy)
  forecast_city.csv     ECMWF IFS forecast issued the day before (Open-Meteo
  forecast_mountain.csv Previous Runs API), available from 2024-02
  cams_pm25.csv         CAMS PM2.5 forecast (Open-Meteo Air Quality API)

Run: python scripts/fetch.py [city ...]
"""
import gzip
import io
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote

import pandas as pd
import requests

from cities import CITIES, RAW

S3 = "https://openaq-data-archive.s3.amazonaws.com"
START, END = "2019-01-01", "2025-12-31"
FORECAST_START = "2024-02-05"  # first day with archived day-ahead ECMWF runs

WEATHER_VARS = [
    "temperature_2m", "relative_humidity_2m", "dew_point_2m", "precipitation",
    "snowfall", "snow_depth", "cloud_cover", "surface_pressure",
    "wind_speed_10m", "wind_direction_10m", "wind_gusts_10m",
    "boundary_layer_height", "shortwave_radiation",
]
FORECAST_VARS = ["temperature_2m", "relative_humidity_2m", "precipitation",
                 "cloud_cover", "surface_pressure", "wind_speed_10m"]

session = requests.Session()


def list_keys(prefix):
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


def get_csv(key):
    r = session.get(f"{S3}/{key}", timeout=60)
    r.raise_for_status()
    return pd.read_csv(io.BytesIO(gzip.decompress(r.content)))


def fetch_pm25(cfg, out):
    keys = list_keys(f"records/csv.gz/locationid={cfg['openaq_id']}/")
    with ThreadPoolExecutor(16) as ex:
        frames = list(ex.map(get_csv, keys))
    df = pd.concat(frames, ignore_index=True)
    df = df[df["parameter"] == "pm25"].copy()
    df["time"] = pd.to_datetime(df["datetime"], utc=True).dt.tz_localize(None)
    df = df[["time", "value"]].rename(columns={"value": "pm25"})
    df = df.drop_duplicates("time").sort_values("time")
    df.to_csv(out / "pm25.csv", index=False)
    print(f"  pm25: {len(df)} hourly rows, {df.time.min()} .. {df.time.max()}")


def open_meteo(url, params, path):
    r = session.get(url, params=params, timeout=300)
    if r.status_code != 200:
        print(f"  {path.name}: HTTP {r.status_code} {r.text[:300]}", file=sys.stderr)
        r.raise_for_status()
    df = pd.DataFrame(r.json()["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    df.columns = [c.replace("_previous_day1", "") for c in df.columns]
    df.to_csv(path, index=False)
    print(f"  {path.name}: {len(df)} rows, min non-null {int(df.notna().sum().min())}")


def fetch_city(key):
    cfg = CITIES[key]
    out = RAW / key
    out.mkdir(parents=True, exist_ok=True)
    print(f"{key}:")
    city = dict(latitude=cfg["lat"], longitude=cfg["lon"])
    fetch_pm25(cfg, out)

    era5 = "https://archive-api.open-meteo.com/v1/archive"
    span = dict(start_date=START, end_date=END, timezone="GMT")
    open_meteo(era5, {**city, **span, "hourly": ",".join(WEATHER_VARS)}, out / "weather_city.csv")
    open_meteo(era5, {**cfg["mountain"], **span, "hourly": "temperature_2m,wind_speed_10m"},
               out / "weather_mountain.csv")

    prev = "https://previous-runs-api.open-meteo.com/v1/forecast"
    fspan = dict(start_date=FORECAST_START, end_date=END, timezone="GMT", models="ecmwf_ifs025")
    open_meteo(prev, {**city, **fspan, "hourly": ",".join(v + "_previous_day1" for v in FORECAST_VARS)},
               out / "forecast_city.csv")
    open_meteo(prev, {**cfg["mountain"], **fspan, "hourly": "temperature_2m_previous_day1"},
               out / "forecast_mountain.csv")

    aq = "https://air-quality-api.open-meteo.com/v1/air-quality"
    open_meteo(aq, {**city, "start_date": "2022-08-01", "end_date": END,
                    "timezone": "GMT", "hourly": "pm2_5"}, out / "cams_pm25.csv")


if __name__ == "__main__":
    for k in sys.argv[1:] or CITIES:
        fetch_city(k)
