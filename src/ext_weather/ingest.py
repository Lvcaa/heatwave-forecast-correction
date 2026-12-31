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
# Earlier than START so the first rows already have a full 30-day rain history.
RAIN_START = date(2023, 12, 1)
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
    print(f"Downloading {path.parent.name} {path.stem}", flush=True)
    payload = fetch(url, params)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload))
    temporary.replace(path)


def raw_path(kind, city, start, end):
    return RAW / kind / f"{city}_{start}_{end}.json"


def periods(end, first=START):
    """Split first..end into calendar years; only the last file ever changes."""
    for year in range(first.year, end.year + 1):
        yield max(first, date(year, 1, 1)), min(end, date(year, 12, 31))


def by_lead(*variables):
    """Open-Meteo names of each variable as forecast 1, 2 and 3 days ahead."""
    return ",".join(f"{v}_previous_day{d}" for v in variables for d in LEAD_DAYS)


def download(end=None):
    end = end or date.today() - timedelta(days=ARCHIVE_DELAY_DAYS)
    first, last = (date(CLIMATE_YEARS[0], 1, 1), date(CLIMATE_YEARS[1], 12, 31))
    # Finish one city before the next, so an interrupted run leaves usable cities.
    for row in load_cities().itertuples():
        place = {"latitude": row.latitude, "longitude": row.longitude,
                 "timezone": row.timezone}
        for start, stop in periods(end):
            dates = {"start_date": start.isoformat(), "end_date": stop.isoformat()}
            save(raw_path("forecast", row.city, start, stop), FORECAST_URL, {
                **place, **dates,
                "hourly": by_lead("temperature_2m")})
            save(raw_path("moisture", row.city, start, stop), FORECAST_URL, {
                **place, **dates,
                "hourly": by_lead("relative_humidity_2m", "precipitation")})
            save(raw_path("observed", row.city, start, stop), ARCHIVE_URL, {
                **place, **dates, "hourly": "temperature_2m", "models": ARCHIVE_MODEL})
        for start, stop in periods(end, RAIN_START):
            save(raw_path("rain", row.city, start, stop), ARCHIVE_URL, {
                **place, "daily": "precipitation_sum", "models": ARCHIVE_MODEL,
                "start_date": start.isoformat(), "end_date": stop.isoformat()})
        save(raw_path("climate", row.city, first, last), ARCHIVE_URL, {
            **place, "daily": "temperature_2m_max",
            "models": ARCHIVE_MODEL,
            "start_date": first.isoformat(), "end_date": last.isoformat()})
    return end


if __name__ == "__main__":
    print(f"Raw data complete up to {download()}")
