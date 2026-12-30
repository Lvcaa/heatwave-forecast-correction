"""Turn the raw downloads into one row per city per day."""
import json

import numpy as np
import pandas as pd

from ext_weather.ingest import LEAD_DAYS, RAW, ROOT, load_cities

OUTPUT = ROOT / "data" / "processed" / "daily_max_temperature.csv"
WINDOW_DAYS = 7
QUANTILE = 0.95
TEST_START = "2026-01-01"


def daily_max(hourly):
    """Daily maximum; a day with any missing hour becomes NaN."""
    return hourly.resample("D").agg(lambda day: day.max() if day.count() == 24 else np.nan)


def read_raw(kind, city, block):
    """Read all files for a city; the newest download wins on overlapping dates."""
    files = sorted((RAW / kind).glob(f"{city}_*.json"))
    if not files:
        raise FileNotFoundError(f"No {kind} data for {city}. Run ext_weather.ingest first.")
    frames, elevation = [], None
    for path in files:
        payload = json.loads(path.read_text())
        elevation = payload["elevation"]
        frame = pd.DataFrame(payload[block])
        frame["time"] = pd.to_datetime(frame["time"])
        frames.append(frame.set_index("time").astype(float))
    data = pd.concat(frames)
    return data[~data.index.duplicated(keep="last")].sort_index(), elevation


def calendar_day(dates):
    """Day of year on a leap-year calendar, so 1 March is 61 in every year."""
    dates = pd.DatetimeIndex(dates)
    offset = np.where(~dates.is_leap_year & (dates.month > 2), 1, 0)
    return dates.day_of_year.to_numpy() + offset


def extreme_thresholds(climate):
    """95th percentile for each calendar day, pooling the days either side."""
    days = calendar_day(climate.index)
    thresholds = {}
    for day in range(1, 367):
        distance = np.abs(days - day)
        nearby = np.minimum(distance, 366 - distance) <= WINDOW_DAYS
        thresholds[day] = climate[nearby].quantile(QUANTILE)
    return pd.Series(thresholds)


def prepare_city(row):
    forecast, _ = read_raw("forecast", row.city, "hourly")
    observed, elevation = read_raw("observed", row.city, "hourly")
    climate, _ = read_raw("climate", row.city, "daily")
    table = pd.DataFrame({
        f"forecast_max_day{lead}": daily_max(forecast[f"temperature_2m_previous_day{lead}"])
        for lead in LEAD_DAYS})
    table["actual_max"] = daily_max(observed["temperature_2m"])
    table = table.dropna(subset=["forecast_max_day1", "actual_max"])
    day = calendar_day(table.index)
    thresholds = extreme_thresholds(climate["temperature_2m_max"].dropna())
    table["extreme_threshold"] = thresholds.loc[day].to_numpy()
    table["is_extreme"] = (table["actual_max"] > table["extreme_threshold"]).astype(int)
    table["day_sin"] = np.sin(2 * np.pi * day / 366)
    table["day_cos"] = np.cos(2 * np.pi * day / 366)
    table.insert(0, "city", row.city)
    table.insert(1, "latitude", row.latitude)
    table.insert(2, "longitude", row.longitude)
    table.insert(3, "elevation", elevation)
    return table.rename_axis("date").reset_index()


def validate(table):
    if table.duplicated(["city", "date"]).any():
        raise ValueError("Duplicate city/date rows")
    required = table.drop(columns=[f"forecast_max_day{lead}" for lead in LEAD_DAYS[1:]])
    if required.isna().any().any():
        raise ValueError("Missing values in required columns")
    temperatures = table[["actual_max", "extreme_threshold",
                          *(f"forecast_max_day{lead}" for lead in LEAD_DAYS)]]
    if ((temperatures < -50) | (temperatures > 55)).any().any():
        raise ValueError("Temperature outside the plausible range (-50 to 55 C)")


def prepare():
    table = pd.concat([prepare_city(row) for row in load_cities().itertuples()])
    table["split"] = np.where(table["date"] < TEST_START, "train", "test")
    table = table.sort_values(["date", "city"]).reset_index(drop=True)
    validate(table)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT, index=False, date_format="%Y-%m-%d", float_format="%.4f")
    return table


if __name__ == "__main__":
    result = prepare()
    print(f"Wrote {len(result)} rows to {OUTPUT.relative_to(ROOT)}")
