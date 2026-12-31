import numpy as np
import pandas as pd
import pytest

from ext_weather.prepare import (
    add_heatwaves,
    calendar_day,
    check_dates,
    daily_max,
    extreme_thresholds,
    moisture_features,
    past_rain,
    validate,
)


# A day needs all 24 hours, otherwise its maximum could be wrong.
def test_day_with_a_missing_hour_is_not_used():
    hours = pd.Series(np.arange(48.0), pd.date_range("2025-07-01", periods=48, freq="h"))
    hours.iloc[30] = np.nan
    result = daily_max(hours)
    assert result.iloc[0] == 23
    assert np.isnan(result.iloc[1])


# The same date gets the same day number in leap and normal years.
def test_calendar_day_matches_across_leap_years():
    days = calendar_day(["2024-03-01", "2025-03-01", "2024-12-31", "2025-12-31", "2025-02-28"])
    assert list(days) == [61, 61, 366, 366, 59]


# The threshold for 1 January also uses late December days.
def test_threshold_window_wraps_around_new_year():
    dates = pd.date_range("1991-01-01", "2020-12-31")
    climate = pd.Series(np.where(dates.month == 12, 20.0, 0.0), dates)
    thresholds = extreme_thresholds(climate)
    assert len(thresholds) == 366
    assert thresholds[1] == 20
    assert thresholds[180] == 0


def valid_table():
    return pd.DataFrame({
        "city": ["Rome"], "date": pd.to_datetime(["2025-07-01"]),
        "forecast_max_day1": [34.0], "forecast_max_day2": [np.nan],
        "forecast_max_day3": [33.0], "actual_max": [35.0], "extreme_threshold": [34.5]})


# A blank 2-day-ahead forecast is allowed.
def test_validate_accepts_missing_longer_lead_forecast():
    validate(valid_table())


# Repeated city/date rows, an 80 C day and a -80 C day must all raise an error.
def test_validate_rejects_duplicates_and_impossible_values():
    with pytest.raises(ValueError, match="Duplicate"):
        validate(pd.concat([valid_table()] * 2))
    with pytest.raises(ValueError, match="plausible"):
        validate(valid_table().assign(actual_max=80.0))
    with pytest.raises(ValueError, match="plausible"):
        validate(valid_table().assign(actual_max=-80.0))


def city_table(start, extreme):
    dates = pd.date_range(start, periods=len(extreme))
    position = np.arange(len(extreme), dtype=float)
    return pd.DataFrame({
        "forecast_max_day1": 10 + position, "forecast_max_day2": 20 + position,
        "forecast_max_day3": 30 + position, "extreme_threshold": 30 + position / 10,
        "is_extreme": extreme}, index=dates)


# Two extreme days are not a heatwave, four are. The last two days have no
# heatwave_next3 answer because the following days are unknown.
def test_heatwave_needs_three_extreme_days_in_a_row():
    result = add_heatwaves(city_table("2025-07-01", [1, 1, 0, 1, 1, 1, 1, 0]))
    assert list(result["in_heatwave"]) == [0, 0, 0, 1, 1, 1, 1, 0]
    assert list(result["heatwave_next3"][:6]) == [0, 0, 0, 1, 1, 0]
    assert result["heatwave_next3"][6:].isna().all()


# Extreme days on either side of a gap do not count as one run.
def test_heatwave_is_not_joined_across_a_missing_day():
    table = city_table("2025-07-01", [1, 1, 1, 1, 0]).drop(pd.Timestamp("2025-07-03"))
    result = add_heatwaves(table)
    assert result["in_heatwave"].sum() == 0
    assert pd.isna(result["heatwave_next3"].iloc[0])


# Heatwaves only count from June to August.
def test_warm_winter_spell_is_not_a_heatwave():
    result = add_heatwaves(city_table("2025-01-10", [1, 1, 1, 1, 1]))
    assert result["in_heatwave"].sum() == 0
    assert result["heatwave_next3"].iloc[0] == 0


# Labels for 30-31 December 2025 stay blank because they would need 2026 (test) days.
def test_training_label_does_not_use_test_days():
    result = add_heatwaves(city_table("2025-12-28", [0] * 8))
    assert list(result["heatwave_next3"].isna()) == [
        False, False, True, True, False, False, True, True]


# Each row holds the forecasts for the next 3 days that were issued together.
def test_outlook_holds_forecasts_made_at_the_same_time():
    row = add_heatwaves(city_table("2025-07-01", [0] * 5)).iloc[0]
    assert row["forecast_max_day1"] == 10
    assert row["outlook_max_plus1"] == 21  # day-2 forecast for the following day
    assert row["outlook_max_plus2"] == 32  # day-3 forecast for the day after that
    assert row["outlook_threshold_plus2"] == 30.2


# Humidity and rain are summarised per day, and the "plus" columns look ahead
# using the longer-lead forecasts issued at the same time.
def test_moisture_features_line_up_with_the_right_day():
    hours = pd.date_range("2025-07-01", periods=72, freq="h")
    day = np.repeat([0.0, 1.0, 2.0], 24)
    hourly = pd.DataFrame({
        f"{name}_previous_day{lead}": 10 * lead + day
        for name in ("relative_humidity_2m", "precipitation") for lead in (1, 2, 3)}, hours)
    hourly.iloc[0, 0] = 6  # one drier hour on the first day
    row = moisture_features(hourly).iloc[0]
    assert row["forecast_humidity_min"] == 6
    assert row["forecast_humidity_mean"] == pytest.approx((23 * 10 + 6) / 24)
    assert row["forecast_rain"] == 240
    assert row["outlook_humidity_mean_plus1"] == 21
    assert row["outlook_rain_plus2"] == 32 * 24


# A sudden drop to 0 % humidity is a fault in the source, so that day is left blank.
def test_humidity_glitch_is_blanked():
    hours = pd.date_range("2025-07-01", periods=24, freq="h")
    hourly = pd.DataFrame({
        f"{name}_previous_day{lead}": 50.0
        for name in ("relative_humidity_2m", "precipitation") for lead in (1, 2, 3)}, hours)
    hourly.iloc[10, 0] = 0
    row = moisture_features(hourly).iloc[0]
    assert np.isnan(row["forecast_humidity_min"])
    assert np.isnan(row["forecast_humidity_mean"])
    assert row["forecast_rain"] == 1200


# The 30-day rain total ignores the latest week, which would not be published yet.
def test_past_rain_stops_eight_days_before():
    rain = pd.Series(1.0, pd.date_range("2025-06-01", "2025-07-31"))
    rain["2025-07-13":] = 100
    result = past_rain(rain)
    assert result["2025-07-20"] == 30
    assert result["2025-07-21"] == 129
    assert np.isnan(result["2025-07-07"])


# Humidity above 100 % and negative rain must raise an error.
def test_validate_rejects_impossible_humidity_and_rain():
    with pytest.raises(ValueError, match="Humidity"):
        validate(valid_table().assign(forecast_humidity_mean=120.0))
    with pytest.raises(ValueError, match="rain"):
        validate(valid_table().assign(forecast_rain=-1.0))


# Readings labelled one day late must be caught, while correct ones pass.
def test_check_dates_catches_shifted_readings():
    values = np.random.default_rng(0).normal(20, 5, 100)
    reference = pd.Series(values, pd.date_range("2025-01-01", periods=100))
    check_dates("Rome", reference + 1, reference)
    with pytest.raises(ValueError, match="does not follow"):
        check_dates("Rome", reference.shift(1), reference)
