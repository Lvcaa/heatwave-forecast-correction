"""Download raw weather data from Open-Meteo.

Each response is saved unmodified under data/raw. Files that already exist are
skipped, so an interrupted run can simply be started again.
"""
import json
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
CITIES = ROOT / "config" / "cities.csv"

FORECAST_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
LEAD_DAYS = (1, 2, 3)
START = date(2024, 1, 1)
CLIMATE_YEARS = (1991, 2020)
# One reanalysis for both thresholds and actuals: mixing sources would make
# recent days look warmer or cooler than the baseline for artificial reasons.
ARCHIVE_MODEL = "era5_seamless"
ARCHIVE_DELAY_DAYS = 7


def load_cities():
    return pd.read_csv(CITIES)


def fetch(url, params, attempts=4):
    """GET JSON, waiting out the per-minute limit and temporary failures."""
    for attempt in range(1, attempts + 1):
        try:
            response = requests.get(url, params=params, timeout=120)
        except (requests.ConnectionError, requests.Timeout):
            if attempt == attempts:
                raise
            time.sleep(5 * attempt)
            continue
        if response.ok:
            return response.json()
        if response.status_code == 429:
            if "Minutely" not in response.text or attempt == attempts:
                raise RuntimeError(
                    f"Open-Meteo limit reached: {response.text}. "
                    "Run again later; finished downloads are kept.")
            time.sleep(61)
        elif response.status_code >= 500 and attempt < attempts:
            time.sleep(5 * attempt)
        else:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:300]}")


def save(path, url, params):
    if path.exists():
        return
    print(f"Downloading {path.stem}", flush=True)
    payload = fetch(url, params)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload))
    temporary.replace(path)


def raw_path(kind, city, start, end):
    return RAW / kind / f"{city}_{start}_{end}.json"


def periods(end):
    """Split START..end into calendar years; only the last file ever changes."""
    for year in range(START.year, end.year + 1):
        yield max(START, date(year, 1, 1)), min(end, date(year, 12, 31))


def download(end=None):
    end = end or date.today() - timedelta(days=ARCHIVE_DELAY_DAYS)
    cities = load_cities()
    for row in cities.itertuples():
        place = {"latitude": row.latitude, "longitude": row.longitude,
                 "timezone": row.timezone}
        for start, stop in periods(end):
            dates = {"start_date": start.isoformat(), "end_date": stop.isoformat()}
            save(raw_path("forecast", row.city, start, stop), FORECAST_URL, {
                **place, **dates,
                "hourly": ",".join(f"temperature_2m_previous_day{d}" for d in LEAD_DAYS)})
            save(raw_path("observed", row.city, start, stop), ARCHIVE_URL, {
                **place, **dates, "hourly": "temperature_2m", "models": ARCHIVE_MODEL})
    first, last = (date(CLIMATE_YEARS[0], 1, 1), date(CLIMATE_YEARS[1], 12, 31))
    for row in cities.itertuples():
        save(raw_path("climate", row.city, first, last), ARCHIVE_URL, {
            "latitude": row.latitude, "longitude": row.longitude,
            "timezone": row.timezone, "daily": "temperature_2m_max",
            "models": ARCHIVE_MODEL,
            "start_date": first.isoformat(), "end_date": last.isoformat()})
    return end


if __name__ == "__main__":
    print(f"Raw data complete up to {download()}")
