import numpy as np
import pandas as pd
import pytest

from ext_weather.prepare import (
    add_heatwaves,
    calendar_day,
    daily_max,
    extreme_thresholds,
    validate,
)


def test_day_with_a_missing_hour_is_not_used():
    hours = pd.Series(np.arange(48.0), pd.date_range("2025-07-01", periods=48, freq="h"))
    hours.iloc[30] = np.nan
    result = daily_max(hours)
    assert result.iloc[0] == 23
    assert np.isnan(result.iloc[1])


def test_calendar_day_matches_across_leap_years():
    days = calendar_day(["2024-03-01", "2025-03-01", "2024-12-31", "2025-12-31", "2025-02-28"])
    assert list(days) == [61, 61, 366, 366, 59]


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


def test_validate_accepts_missing_longer_lead_forecast():
    validate(valid_table())


def test_validate_rejects_duplicates_and_impossible_values():
    with pytest.raises(ValueError, match="Duplicate"):
        validate(pd.concat([valid_table()] * 2))
    with pytest.raises(ValueError, match="plausible"):
        validate(valid_table().assign(actual_max=80.0))


def city_table(start, extreme):
    dates = pd.date_range(start, periods=len(extreme))
    position = np.arange(len(extreme), dtype=float)
    return pd.DataFrame({
        "forecast_max_day1": 10 + position, "forecast_max_day2": 20 + position,
        "forecast_max_day3": 30 + position, "extreme_threshold": 30 + position / 10,
        "is_extreme": extreme}, index=dates)


def test_heatwave_needs_three_extreme_days_in_a_row():
    result = add_heatwaves(city_table("2025-07-01", [1, 1, 0, 1, 1, 1, 1, 0]))
    assert list(result["in_heatwave"]) == [0, 0, 0, 1, 1, 1, 1, 0]
    assert list(result["heatwave_next3"][:6]) == [0, 0, 0, 1, 1, 0]
    assert result["heatwave_next3"][6:].isna().all()


def test_heatwave_is_not_joined_across_a_missing_day():
    table = city_table("2025-07-01", [1, 1, 1, 1, 0]).drop(pd.Timestamp("2025-07-03"))
    result = add_heatwaves(table)
    assert result["in_heatwave"].sum() == 0
    assert pd.isna(result["heatwave_next3"].iloc[0])


def test_warm_winter_spell_is_not_a_heatwave():
    result = add_heatwaves(city_table("2025-01-10", [1, 1, 1, 1, 1]))
    assert result["in_heatwave"].sum() == 0
    assert result["heatwave_next3"].iloc[0] == 0


def test_training_label_does_not_use_test_days():
    result = add_heatwaves(city_table("2025-12-28", [0] * 8))
    assert list(result["heatwave_next3"].isna()) == [
        False, False, True, True, False, False, True, True]


def test_outlook_holds_forecasts_made_at_the_same_time():
    row = add_heatwaves(city_table("2025-07-01", [0] * 5)).iloc[0]
    assert row["forecast_max_day1"] == 10
    assert row["outlook_max_plus1"] == 21  # day-2 forecast for the following day
    assert row["outlook_max_plus2"] == 32  # day-3 forecast for the day after that
    assert row["outlook_threshold_plus2"] == 30.2
