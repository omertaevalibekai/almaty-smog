"""Download all raw data into data/raw/. Free sources, no API keys.

1. PM2.5 ground truth: US Consulate monitor in Almaty (OpenAQ location 8876),
   from the public OpenAQ S3 archive. Hourly, 2020-2025.
2. Weather: Open-Meteo historical API (ERA5) for the city and for a mountain
   point above the city (temperature difference = inversion proxy).
3. CAMS PM2.5 forecast for the same point, via Open-Meteo air-quality API:
   the "existing solution" we benchmark against.

Run: python scripts/fetch.py
"""
import gzip
import io
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

S3 = "https://openaq-data-archive.s3.amazonaws.com"
LOCATION_ID = 8876  # Almaty US Consulate, 43.2529, 76.9312
CITY = dict(latitude=43.2529, longitude=76.9312)
# Point on the slope south of the city, ~1500 m above it
MOUNTAIN = dict(latitude=43.10, longitude=76.93, elevation=2300)
START, END = "2020-01-01", "2025-12-31"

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


def fetch_pm25():
    keys = list_keys(f"records/csv.gz/locationid={LOCATION_ID}/")
    print(f"openaq: {len(keys)} daily files")
    with ThreadPoolExecutor(16) as ex:
        frames = list(ex.map(get_csv, keys))
    df = pd.concat(frames, ignore_index=True)
    df = df[df["parameter"] == "pm25"]
    df["time"] = pd.to_datetime(df["datetime"], utc=True).dt.tz_localize(None)
    df = df[["time", "value"]].rename(columns={"value": "pm25"})
    df = df.drop_duplicates("time").sort_values("time")
    df.to_csv(RAW / "pm25_consulate.csv", index=False)
    print(f"openaq: {len(df)} hourly rows, {df.time.min()} .. {df.time.max()}")


WEATHER_VARS = [
    "temperature_2m", "relative_humidity_2m", "dew_point_2m", "precipitation",
    "snowfall", "snow_depth", "cloud_cover", "surface_pressure",
    "wind_speed_10m", "wind_direction_10m", "wind_gusts_10m",
    "boundary_layer_height", "shortwave_radiation",
]


def open_meteo(url, params, name):
    r = session.get(url, params=params, timeout=120)
    if r.status_code != 200:
        print(f"{name}: HTTP {r.status_code} {r.text[:300]}", file=sys.stderr)
        r.raise_for_status()
    h = r.json()["hourly"]
    df = pd.DataFrame(h).rename(columns={"time": "time"})
    df["time"] = pd.to_datetime(df["time"])
    df.to_csv(RAW / f"{name}.csv", index=False)
    print(f"{name}: {len(df)} rows, non-null per column:\n{df.notna().sum().to_string()}")


def fetch_weather():
    base = "https://archive-api.open-meteo.com/v1/archive"
    common = dict(start_date=START, end_date=END, timezone="GMT")
    open_meteo(base, {**CITY, **common, "hourly": ",".join(WEATHER_VARS)}, "weather_city")
    open_meteo(base, {**MOUNTAIN, **common, "hourly": "temperature_2m,wind_speed_10m"}, "weather_mountain")


def fetch_cams():
    url = "https://air-quality-api.open-meteo.com/v1/air-quality"
    open_meteo(url, {**CITY, "start_date": "2022-08-01", "end_date": END,
                     "timezone": "GMT", "hourly": "pm2_5"}, "cams_pm25")


if __name__ == "__main__":
    fetch_pm25()
    fetch_weather()
    fetch_cams()
