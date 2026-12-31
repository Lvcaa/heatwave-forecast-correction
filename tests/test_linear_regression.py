import pandas as pd
import pytest

from ext_weather.linear_regression import fit, predict


# With actual = 2 + 1.1 * forecast, the line is recovered. Winter days are ignored.
def test_fit_recovers_the_line_from_summer_days():
    forecast = [20.0, 25.0, 30.0, 5.0]
    rows = pd.DataFrame({
        "city": "Rome", "days_ahead": 0, "forecast": forecast,
        "actual": [2 + 1.1 * f for f in forecast[:3]] + [50.0],
        "target_date": pd.to_datetime(["2025-06-01", "2025-07-01", "2025-08-01", "2025-01-01"])})
    lines = fit(rows)
    assert lines.loc[("Rome", 0), "slope"] == pytest.approx(1.1)
    assert lines.loc[("Rome", 0), "intercept"] == pytest.approx(2)


# Each row is corrected with the line of its own city and day ahead.
def test_predict_uses_the_matching_line():
    lines = pd.DataFrame({"city": ["Rome", "Paris"], "days_ahead": [0, 1],
                          "intercept": [1.0, 0.0], "slope": [1.0, 2.0]}
                         ).set_index(["city", "days_ahead"])
    rows = pd.DataFrame({"city": ["Paris", "Rome"], "days_ahead": [1, 0],
                         "forecast": [10.0, 30.0]})
    assert list(predict(rows, lines)) == [20, 31]
