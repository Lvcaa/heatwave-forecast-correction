import numpy as np
import pandas as pd

from ext_weather.train import (
    choose,
    folds,
    heatwave_margin,
    load_training_data,
    precision_at_recall,
    to_long,
)


def small_table():
    dates = pd.date_range("2025-07-01", periods=6)
    n = np.arange(6.0)
    table = pd.DataFrame({
        "date": dates, "city": "Rome", "latitude": 41.9, "longitude": 12.5, "elevation": 58,
        "day_sin": 0.0, "day_cos": -1.0, "rain_past_30d": 5.0, "heatwave_next3": 0.0,
        "forecast_max_day1": 10 + n, "forecast_max_day2": 20 + n, "forecast_max_day3": 30 + n,
        "extreme_threshold": 33.0, "actual_max": 40 + n})
    for step in (1, 2):
        table[f"outlook_max_plus{step}"] = table[f"forecast_max_day{step + 1}"].shift(-step)
        table[f"outlook_threshold_plus{step}"] = 33.0
    for name in ("humidity_mean", "humidity_min", "rain"):
        for column in (f"forecast_{name}", f"outlook_{name}_plus1", f"outlook_{name}_plus2"):
            table[column] = 1.0
    return table


# Each "days ahead" row is matched with the actual temperature of the day it forecasts.
def test_long_rows_match_forecast_with_its_target_day():
    rows = to_long(small_table())
    first = rows[rows["date"] == "2025-07-01"].set_index("days_ahead")
    assert list(first["forecast"]) == [10, 21, 32]
    assert list(first["actual"]) == [40, 41, 42]
    assert list(first["target_date"].dt.day) == [1, 2, 3]


# The change compares two forecasts for the same day, the newer minus the older.
def test_forecast_change_compares_the_same_target_day():
    rows = to_long(small_table())
    first = rows[rows["date"] == "2025-07-01"].set_index("days_ahead")
    assert first.loc[0, "forecast_change"] == 10 - 20
    assert first.loc[1, "forecast_change"] == 21 - 31
    assert np.isnan(first.loc[2, "forecast_change"])


# Training stops 10 days before the month being scored.
def test_folds_leave_a_gap_before_the_scored_month():
    dates = pd.date_range("2025-01-01", "2025-12-31")
    rows = pd.DataFrame({"date": dates, "target_date": dates})
    train, score = next(folds(rows))
    assert rows.loc[train, "target_date"].max() == pd.Timestamp("2025-05-21")
    assert rows.loc[score, "date"].min() == pd.Timestamp("2025-06-01")
    assert rows.loc[score, "date"].max() == pd.Timestamp("2025-06-30")


# A heatwave is only as likely as its coolest day, so the smallest margin is used.
def test_heatwave_margin_uses_the_coolest_day():
    rows = pd.DataFrame({
        "date": pd.Timestamp("2025-07-01"), "city": "Rome", "threshold": 33.0,
        "heatwave_next3": 1.0}, index=range(3))
    result = heatwave_margin(rows, pd.Series([36.0, 34.0, 35.0]))
    assert result["margin"].item() == 1


# To catch both heatwaves we must issue 3 warnings, so 2 in 3 are right.
def test_precision_at_recall():
    assert precision_at_recall([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1], 1.0) == 2 / 3


# When errors are nearly equal, the simpler model is chosen over the narrow winner.
def test_choose_prefers_the_simplest_tied_model():
    ranking = pd.DataFrame({"max_depth": [4, 2, 2, 2], "rounds": [100, 300, 200, 50],
                            "rmse": [1.000, 1.003, 1.004, 1.100]})
    assert choose(ranking)["rounds"] == 200


# The 2026 test data must never reach the tuning code.
def test_training_data_excludes_2026():
    assert load_training_data()["date"].max() < pd.Timestamp("2026-01-01")
