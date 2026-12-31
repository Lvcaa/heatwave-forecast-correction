"""Linear regression baseline: correct the forecast with one straight line.

    actual temperature = intercept + slope * forecast temperature

A separate line is fitted by least squares for each city and each day ahead, using
summer days only. XGBoost must beat this to justify its extra complexity.
"""
import numpy as np
import pandas as pd

from ext_weather.prepare import SUMMER_MONTHS

GROUP = ["city", "days_ahead"]


def fit(rows):
    """Return the intercept and slope for each city and day ahead."""
    summer = rows[rows["target_date"].dt.month.isin(SUMMER_MONTHS)]
    lines = []
    for (city, days_ahead), group in summer.groupby(GROUP, observed=True):
        slope, intercept = np.polyfit(group["forecast"], group["actual"], 1)
        lines.append({"city": city, "days_ahead": days_ahead,
                      "intercept": intercept, "slope": slope})
    return pd.DataFrame(lines).set_index(GROUP)


def predict(rows, lines):
    """Apply each row's own line to its forecast."""
    keys = pd.MultiIndex.from_arrays([rows["city"].astype(str), rows["days_ahead"]])
    own = lines.reindex(keys)
    return pd.Series(own["intercept"].to_numpy() + own["slope"].to_numpy()
                     * rows["forecast"].to_numpy(), index=rows.index)
