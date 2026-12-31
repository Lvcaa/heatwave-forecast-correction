"""Turn the raw downloads into one row per city per day.

By default actual temperatures and thresholds come from ERA5. With --stations they
come from weather stations instead, for the cities in config/stations.csv.
"""
import json
import sys

import numpy as np
import pandas as pd

from ext_weather.ingest import CLIMATE_YEARS, LEAD_DAYS, RAW, ROOT, load_cities

OUTPUT = ROOT / "data" / "processed" / "daily_max_temperature.csv"
STATIONS = ROOT / "config" / "stations.csv"
STATION_OUTPUT = OUTPUT.with_name("daily_max_temperature_stations.csv")
WINDOW_DAYS = 7
QUANTILE = 0.95
TEST_START = "2026-01-01"
HEATWAVE_DAYS = 3
SUMMER_MONTHS = (6, 7, 8)
RAIN_DAYS = 30
# The archive has short glitches where humidity falls to about 0-1 % for a few hours.
MIN_HUMIDITY = 5
MIN_AGREEMENT = 0.6
# Observed rain is published about a week late, so newer days cannot be used live.
RAIN_DELAY_DAYS = 8


def daily(hourly, statistic):
    """Daily statistic such as "max"; a day with any missing hour becomes NaN."""
    days = hourly.resample("D")
    return days.agg(statistic).where(days.count() == 24)


def daily_max(hourly):
    return daily(hourly, "max")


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


def moisture_features(hourly):
    """Humidity and rain forecasts for the day, and for the next two days.

    All values in a row were forecast at the same time as forecast_max_day1.
    """
    features = {}
    for step, lead in enumerate(LEAD_DAYS):
        humidity = hourly[f"relative_humidity_2m_previous_day{lead}"]
        humidity = humidity.where(humidity >= MIN_HUMIDITY)
        rain = hourly[f"precipitation_previous_day{lead}"]
        prefix, suffix = ("forecast", "") if step == 0 else ("outlook", f"_plus{step}")
        features[f"{prefix}_humidity_mean{suffix}"] = daily(humidity, "mean").shift(-step)
        features[f"{prefix}_humidity_min{suffix}"] = daily(humidity, "min").shift(-step)
        features[f"{prefix}_rain{suffix}"] = daily(rain, "sum").shift(-step)
    return pd.DataFrame(features)


def past_rain(daily_rain):
    """Observed rain over 30 days, ending 8 days before each date."""
    dates = pd.date_range(daily_rain.index.min(),
                          daily_rain.index.max() + pd.Timedelta(days=RAIN_DELAY_DAYS))
    return daily_rain.reindex(dates).rolling(RAIN_DAYS).sum().shift(RAIN_DELAY_DAYS)


def add_heatwaves(table):
    """Add the 3-day outlook and heatwave labels to one city's table, indexed by date.

    The outlook columns are the forecasts for the next two days made at the same
    time as forecast_max_day1, so each row holds only what was known together.
    """
    table = table.copy()
    days = table.reindex(pd.date_range(table.index.min(), table.index.max()))
    for step in range(1, HEATWAVE_DAYS):
        ahead = days.shift(-step)
        table[f"outlook_max_plus{step}"] = ahead[f"forecast_max_day{step + 1}"]
        table[f"outlook_threshold_plus{step}"] = ahead["extreme_threshold"]

    extreme = days["is_extreme"]
    summer = days.index.month.isin(SUMMER_MONTHS)
    spell = extreme.ne(extreme.shift()).cumsum()
    length = extreme.groupby(spell).transform("size")
    in_heatwave = (extreme == 1) & (length >= HEATWAVE_DAYS) & summer
    table["in_heatwave"] = in_heatwave.astype(int)

    window = pd.concat([extreme.shift(-step) for step in range(HEATWAVE_DAYS)], axis=1)
    upcoming = (window.eq(1).all(axis=1) & summer).astype("Int64")
    # Unknown if any day is missing, or if a training label would need test days.
    is_test = days.index >= pd.Timestamp(TEST_START)
    last_is_test = days.index + pd.Timedelta(days=HEATWAVE_DAYS - 1) >= pd.Timestamp(TEST_START)
    known = window.notna().all(axis=1) & (is_test == last_is_test)
    table["heatwave_next3"] = upcoming.where(known)
    return table


def read_station(city):
    """Station readings for all dates, and those from the reference period.

    Some stations label readings one day early or late; config/stations.csv holds
    the correction.
    """
    stations = pd.read_csv(STATIONS, index_col="city")
    path = RAW / "stations" / f"{city}.csv"
    readings = pd.read_csv(path, parse_dates=["date"], index_col="date")["tmax"]
    readings.index += pd.Timedelta(days=int(stations.loc[city, "date_shift_days"]))
    first, last = CLIMATE_YEARS
    return readings, readings[(readings.index.year >= first) & (readings.index.year <= last)]


def check_dates(city, readings, reference):
    """Stop if a station's day-to-day changes do not follow ERA5: its dates may be wrong."""
    agreement = readings.reindex(reference.index).diff().corr(reference.diff())
    if not agreement >= MIN_AGREEMENT:
        raise ValueError(f"{city} station does not follow ERA5 (correlation {agreement:.2f})")


def prepare_city(row, stations=False):
    forecast, _ = read_raw("forecast", row.city, "hourly")
    observed, elevation = read_raw("observed", row.city, "hourly")
    if stations:
        actual, climate = read_station(row.city)
        check_dates(row.city, actual, daily_max(observed["temperature_2m"]))
    else:
        actual = daily_max(observed["temperature_2m"])
        climate = read_raw("climate", row.city, "daily")[0]["temperature_2m_max"].dropna()
    table = pd.DataFrame({
        f"forecast_max_day{lead}": daily_max(forecast[f"temperature_2m_previous_day{lead}"])
        for lead in LEAD_DAYS})
    table["actual_max"] = actual
    table = table.dropna(subset=["forecast_max_day1", "actual_max"])
    day = calendar_day(table.index)
    thresholds = extreme_thresholds(climate)
    table["extreme_threshold"] = thresholds.loc[day].to_numpy()
    table["is_extreme"] = (table["actual_max"] > table["extreme_threshold"]).astype(int)
    table = add_heatwaves(table)
    moisture, _ = read_raw("moisture", row.city, "hourly")
    rain, _ = read_raw("rain", row.city, "daily")
    table = table.join(moisture_features(moisture))
    table["rain_past_30d"] = past_rain(rain["precipitation_sum"])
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
    may_be_blank = [column for column in table.columns
                    if column.startswith(("outlook_", "forecast_humidity_"))
                    or column == "heatwave_next3"
                    or column in {f"forecast_max_day{lead}" for lead in LEAD_DAYS[1:]}]
    required = table.drop(columns=may_be_blank)
    if required.isna().any().any():
        raise ValueError("Missing values in required columns")
    temperatures = table[["actual_max", "extreme_threshold",
                          *(c for c in table if c.startswith(("forecast_max_", "outlook_max_")))]]
    if ((temperatures < -50) | (temperatures > 55)).any().any():
        raise ValueError("Temperature outside the plausible range (-50 to 55 C)")
    humidity = table[[c for c in table if "humidity" in c]]
    if ((humidity < 0) | (humidity > 100)).any().any():
        raise ValueError("Humidity outside 0 to 100 %")
    if (table[[c for c in table if "rain" in c]] < 0).any().any():
        raise ValueError("Negative rain")


def prepare(stations=False):
    """Build the table from every city whose climate file, the last download, exists."""
    cities = load_cities()
    if stations:
        cities = cities[cities["city"].isin(pd.read_csv(STATIONS)["city"])]
    ready = cities["city"].map(lambda city: any((RAW / "climate").glob(f"{city}_*.json")))
    if not ready.all():
        print(f"Skipping cities not downloaded yet: {', '.join(cities.loc[~ready, 'city'])}")
    table = pd.concat([prepare_city(row, stations) for row in cities[ready].itertuples()])
    table["split"] = np.where(table["date"] < TEST_START, "train", "test")
    table = table.sort_values(["date", "city"]).reset_index(drop=True)
    validate(table)
    output = STATION_OUTPUT if stations else OUTPUT
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False, date_format="%Y-%m-%d", float_format="%.4f")
    return table, output


if __name__ == "__main__":
    result, output = prepare(stations="--stations" in sys.argv[1:])
    print(f"Wrote {len(result)} rows to {output.relative_to(ROOT)}")
