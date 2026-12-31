# Results

All results are for summer 2025 unless stated, on the same 40 cities and rows for both data
versions. [method.md](method.md) explains the testing and lists the cities.

## First result and first problem

> Measured against ERA5, which later proved too cool in summer. The sections below
> replace these conclusions.

Summer 2025, 40 matched cities, 3,632 rows, 140 heatwave rows.

| | Published forecast | Linear regression | XGBoost |
|---|---|---|---|
| RMSE (C) | 1.66 | 1.26 | **1.17** |
| Bias (C) | +0.73 | +0.06 | +0.07 |
| PR-AUC | 0.60 | 0.63 | **0.69** |
| Precision | 43% | 60% | **66%** |
| Recall | **79%** | 60% | 66% |
| Heatwave rows missed | **29** | 56 | 47 |
| False warnings | 147 | 56 | **48** |

**What improved:** temperature error fell by 30%, PR-AUC rose from 0.60 to 0.69, and
precision rose from 43% to 66%.

**The problem:** recall fell from 79% to 66%, so XGBoost misses 47 heatwave rows against
29 for the published forecast. Better temperatures did not mean more heatwaves caught.

**Likely reason (not tested yet):** the published forecast runs too hot, by 0.73 C on
average. That gives many false warnings but also catches more heatwaves, so removing the
bias would reduce both. A heatwave also needs all three days above the threshold, so one
prediction slightly too low is enough to miss it.

**Part of the gap is the cut-off.** With XGBoost's cut-off lowered to catch the same 79%,
54% of its warnings are right, against 43% for the published forecast.

**Limits of this result**

- The 95% range for the PR-AUC gain is 0.02 to 0.18 over the published forecast, but
  0.00 to 0.14 over the linear regression, so XGBoost's own contribution is less certain.
- In an earlier test, going from 10 to 50 cities did not improve the original 10: PR-AUC
  went from 0.82 to 0.80, within random variation.
- The settings were chosen on this same summer, so XGBoost's scores are slightly
  optimistic.
- The target is ERA5, so part of the gain may come from learning ERA5's own errors.

## Checking ERA5 against real stations

The gains above were measured against ERA5, so we compared ERA5 with weather stations
in the 40 matched cities. Figures are for summers 2024 and 2025 and the next-day forecast.

| Published forecast measured against | Bias (C) | RMSE (C) |
|---|---|---|
| ERA5 | +1.00 (too hot) | 1.77 |
| Weather stations | -0.47 (too cool) | 1.61 |

**ERA5 is the one that is off.** It reads 1.5 C cooler than the stations on average in
summer. The published forecast does not run too hot. It runs slightly too cool.

**What this changes**

- Much of the temperature gain above probably comes from learning ERA5's cool
  bias, not from fixing the forecast.
- The likely reason given there for the lower recall no longer holds against stations.
- Bilbao, left out of the matched cities, is explained: ERA5 is 3.3 C too cool there, and
  the forecast is only 0.75 C off.

For heatwaves in summer 2025, measured against stations (134 heatwave rows), the
published forecast has 61% precision and 45% recall. Against ERA5 on the same rows it
has 43% and 79%. So with real temperatures its weakness is missed heatwaves, not false
warnings.

So we treat the station version of the dataset as the more trustworthy one.

## Retraining on station readings

Same features, grid and month-by-month testing. Summer 2025, the same 40 matched cities
and 3,632 rows as the first result, 134 heatwave rows.

| | Published forecast | Linear regression | XGBoost |
|---|---|---|---|
| RMSE (C) | 1.81 | 1.44 | **1.39** |
| Bias (C) | -0.74 | +0.04 | +0.04 |
| PR-AUC | 0.51 | 0.60 | **0.61** |
| Precision | 61% | 56% | 61% |
| Recall | 45% | 57% | **59%** |
| Heatwave rows missed | 74 | 57 | **55** |
| False warnings | **39** | 61 | 50 |

- **XGBoost beats the published forecast.** RMSE is 23% lower, and it catches more
  heatwaves at the same precision. The 95% range for the PR-AUC gain is 0.04 to 0.14.
  RMSE improved in 39 of 40 cities, all except Ankara.
- **On heatwaves it only matches the linear regression.** The 95% range for the PR-AUC
  difference is -0.05 to 0.08. On temperature it is slightly better (0.03 to 0.06 C).
- **The ERA5 concern was justified.** The model trained on ERA5 scores an RMSE of 2.16 C
  against stations, worse than the published forecast.
- **Chosen settings:** depth 3, learning rate 0.1, `min_child_weight` 50, `subsample` 0.8,
  `colsample_bytree` 1.0, `reg_lambda` 5, 465 trees.

Effect of the warning cut-off on XGBoost (not chosen yet):

| Cut-off (C) | Precision | Recall | Missed | False warnings |
|---|---|---|---|---|
| 0 | 61% | 59% | 55 | 50 |
| -0.25 | 58% | 69% | 42 | 67 |
| -0.5 | 51% | 78% | 30 | 100 |
| -0.75 | 47% | 85% | 20 | 131 |
| -1 | 42% | 90% | 14 | 167 |

Settings were chosen on this same summer, so XGBoost's scores are slightly optimistic.
XGBoost has still not been scored on 2026.

## Comparing the two models

The results above use the same cities and rows, but each model is still checked against its
own temperature source, so their heatwave scores cannot be compared directly.

Here both are compared against the same heatwaves, in `notebooks/confusion_matrix.ipynb`.

- **Same heatwaves:** both are checked against station readings, the more trustworthy
  source. ERA5 and the stations agree on only 85 heatwave rows, out of 140 and 134.
- **Own thresholds:** each model warns using thresholds from its own source. Otherwise
  ERA5's cool bias alone would stop most of the ERA5 model's warnings.

Summer 2025, 3,632 rows, 134 heatwave rows:

| | ERA5 model | Station model |
|---|---|---|
| Precision | 52% | **61%** |
| Recall | 54% | **59%** |
| Heatwave rows caught | 73 | **79** |
| Heatwave rows missed | 61 | **55** |
| False warnings | 68 | **50** |
| PR-AUC | 0.55 | **0.61** |

- **The station model is better on this summer.** It caught more heatwaves with fewer false
  warnings in all 15 reruns (5 random seeds, with 3 choices of settings).
- **Checked against ERA5 instead, the ERA5 model looks better than it is:** 66% precision
  and 66% recall.

**Limits of this result**

- It covers one summer. The reruns test the seed and settings, not other weather, and no
  95% range was calculated for this comparison.
- Checking against stations favours the station model, which learned from the same kind of
  data.
- Settings were not retuned for the 40 cities. They were chosen on this same summer, so
  both models' scores are slightly optimistic.
- Neither model has been scored on 2026.
