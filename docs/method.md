# Method

How the models are trained, tuned and tested. The reasons are in
[DECISIONS.md](../DECISIONS.md), and the results are in [results.md](results.md).

## Time-based split

| Scored month | Trained on data up to |
|---|---|
| June 2025 | 21 May 2025 |
| July 2025 | 20 June 2025 |
| August 2025 | 21 July 2025 |

- Dates are never shuffled. One heatwave hits several cities at once, so a random split
  would leak it into training.
- The 10-day gap reflects the delay in ERA5 data.
- Training uses all seasons. Scoring uses summer only.
- 2026 is reserved for the final test. XGBoost has not been scored on it.

## Matched cities

The ERA5 data covers 50 cities and the station data 41. To make results comparable, all
results in [results.md](results.md) use the same data for both versions:

- **Same 40 cities:** all those with a suitable station, except Bilbao, where ERA5 is
  doubtful. They are listed below.
- **Same rows for training and scoring:** a day missing from either source is removed from
  both. Matching cities alone left the ERA5 version with 1,016 extra rows (about 1.2%).

The settings were tuned earlier, on all 50 and 41 cities, and were not retuned. The files
in `reports/` still hold those original runs, so their figures differ from the ones here.
`notebooks/confusion_matrix.ipynb` produces the main matched results. The 95% ranges, the
cut-off table and the comparison of ERA5 with stations were calculated separately on the
same rows. The notebook stops with an error if the training rows, the shared inputs or the
10-day gap stop matching.

**The 40 cities used:** Amsterdam, Ankara, Athens, Barcelona, Belgrade, Berlin, Bordeaux,
Bucharest, Budapest, Cagliari, Copenhagen, Dublin, Edinburgh, Frankfurt, Hamburg,
Helsinki, Krakow, Ljubljana, London, Lyon, Madrid, Marseille, Milan, Munich, Oslo, Paris,
Prague, Riga, Sarajevo, Seville, Sofia, Stockholm, Thessaloniki, Toulouse, Valencia,
Vienna, Warsaw, Zagreb, Zaragoza and Zurich.

**Left out (10):** Algiers, Bari, Brussels, Istanbul, Lisbon, Naples, Palermo, Rome and
Tunis have no suitable station. Bilbao has one, but its ERA5 values are doubtful.

## Baseline: linear regression

Before crediting XGBoost, we compare it with the simplest possible correction:

```
actual temperature = intercept + slope x forecast temperature
```

- **Actual temperature:** the daily maximum the line predicts, in C. When fitting, it is
  the maximum that was really recorded. When predicting, it is the corrected forecast.
- **Forecast temperature:** the published forecast maximum for that day, in C. It is the
  only input.
- **Slope** (learned): how much the prediction rises when the forecast rises by 1 C. At 1,
  the correction is the same on cool and hot days. Above 1, hotter forecasts are
  adjusted further upwards. Below 1, they are adjusted further downwards.
- **Intercept** (learned): the fixed amount added after multiplying by the slope, in C.
  With a slope of 1 it is the whole correction: +0.5 adds 0.5 C to every forecast. With
  any other slope it has no simple meaning alone, because it is the prediction for a
  forecast of 0 C.

How it is fitted and tested:

- One line per city and day ahead, fitted by least squares on past summer days:
  40 cities x 3 days = 120 lines.
- It sees only the forecast temperature, not humidity, rain or time of year.
- It is tested month by month, exactly like XGBoost.
- In weather forecasting this approach is known as Model Output Statistics (MOS).

The code is in `src/ext_weather/linear_regression.py`, with plots in
`notebooks/linear_regression.ipynb`. That notebook uses all 41 station cities.

## Parameter grid

The data is small and noisy, so the grid favours simple models that cannot memorise it.

| Parameter | Values | Controls |
|---|---|---|
| `max_depth` | 2, 3, 4, 5 | Complexity of each tree |
| `learning_rate` | 0.02, 0.03, 0.05, 0.1 | How much each tree changes the prediction |
| `min_child_weight` | 5, 10, 20, 50 | Minimum rows behind any rule |
| `subsample`, `colsample_bytree` | 0.6, 0.8, 1.0 | Share of rows and columns each tree sees |
| `reg_lambda` | 1, 5, 10, 20 | Limits large corrections |
| Number of trees | Up to 1,000 | Best round across the three months |

- We tried 30 combinations: one starting point and 29 random ones.
- The winner is chosen on RMSE. There are too few heatwaves for PR-AUC to rank settings
  reliably.
- Results within 0.5% count as tied, and the simplest wins.
- **Chosen:** depth 2, learning rate 0.1, `min_child_weight` 20, both sampling rates 0.8,
  `reg_lambda` 10, with 178 trees for 10 cities and 897 for 50.

## Metrics

- **RMSE and bias** for temperature, in C. Bias shows whether errors lean hot or cold.
- **PR-AUC** for heatwaves. Ordinary AUC was already about 0.98 for the published
  forecast, because most days are obviously not heatwaves.
- **Precision:** the share of warnings that were right.
- **Recall:** the share of heatwaves that were caught.
