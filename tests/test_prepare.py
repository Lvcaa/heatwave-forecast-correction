import numpy as np
import pandas as pd
import pytest

from ext_weather.prepare import calendar_day, daily_max, extreme_thresholds, validate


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
