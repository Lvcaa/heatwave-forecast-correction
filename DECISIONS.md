# Decisions

What we chose and why, in the order it happened. How the models are tested is in
[docs/method.md](docs/method.md), and all results are in [docs/results.md](docs/results.md).

**Goal:** correct the published weather forecast for the next three days, then use
the corrected temperatures to predict heatwaves.

## 1. Data ingestion

The first version used only Open-Meteo, which is free for non-commercial use and needs
no API key. Weather station readings from ECA&D and NOAA were added later (section 6).

| Data | Used for | Period |
|---|---|---|
| Archived temperature forecasts, 1 to 3 days ahead | Model input | From 20 January 2024 |
| ERA5 hourly temperature | What actually happened (the target) | Same period |
| ERA5 daily maximum | Deciding what counts as extreme | 1991-2020 |

- **Archived forecasts, not past weather.** The model must train on what was known
  at the time. Using actual weather as input would leak the answer.
- **Correct a forecast, not predict from scratch.** Physics-based forecasts are
  already strong. Their errors are the part we can learn.
- **ERA5 for both the target and the thresholds.** Mixing sources could make recent
  days look warmer or cooler than the baseline for artificial reasons. ERA5 is a
  model-based estimate, not a station reading.
- **Raw files are kept unchanged**, and a rerun downloads only what is missing.
- **10 cities first, then 50** across Europe and the Mediterranean, because
  heatwaves are rare: 10 cities gave only 84 heatwave rows for training, 50 gave 355.

## 2. Initial features

These use temperature, place and date only.

| Feature | Why |
|---|---|
| Forecast maximum for each of the next 3 days | The value being corrected |
| Change since the previous day's forecast | A shifting forecast may be less reliable |
| Extreme threshold, and the forecast's margin above it | Shows how close a day is to extreme |
| City, latitude, longitude, elevation | Errors differ by place |
| `day_sin`, `day_cos` | Time of year, without a jump at New Year |

**Labels**

- **Extreme day:** maximum above the 95th percentile for that city and time of year
  (1991-2020, 7 days either side). 30 C is normal in Seville in July but not in
  Warsaw, so one fixed limit would not work.
- **Heatwave (`heatwave_next3`):** a day in June-August where that day and the next
  two are all extreme. A single hot day is not a heatwave. In the first 10 cities,
  70% of summer extreme days fell in runs of three or more.

The 95th percentile, the 7-day window and the 3-day rule are our choices. There is no
single official definition.

## 3. Weather conditions

Temperature alone says where and when a forecast is wrong, but not why. We looked for
conditions that could explain it. They come from the same Open-Meteo sources, not from
a separate provider.

Quick test on 10 cities, with a linear model trained on summer 2024 and scored on
summer 2025:

| Features | RMSE (C) |
|---|---|
| City and forecast temperature | 1.015 |
| + humidity forecast | 1.003 |
| + rain forecast | 1.014 |
| + rain over the past 30 days | 1.002 |
| + all three | 0.985 |

**Added**

- **Humidity forecast** (daily mean and minimum): the drier the forecast air, the more
  the forecast ran too hot, in both summers.
- **Rain forecast:** little effect alone, but cheap to include.
- **Rain over the past 30 days:** dry ground heats up faster. It stops 8 days before
  the date because ERA5 is published about a week late.

**Not added**

| Idea | Why not |
|---|---|
| Rolling temperature averages | Dropped to keep the first model simple. Recent actual values would also arrive too late for live use |
| Air quality index | Often a result of heat rather than a cause |
| Ground-level wind | Improved RMSE only from 0.985 to 0.980 |
| Wind and temperature at about 1.5 km | More relevant to African heat, but not in the forecast archive we use |
| Asphalt and tree cover | One fixed value per city, which adds almost nothing to the city itself |

## 4. Why XGBoost

- Gradient-boosted trees are a standard, well-proven choice for tabular data, and
  XGBoost is one of the most widely used versions.
- It handles blanks, mixed feature types and effects that depend on each other, such as
  dry air mattering more in some cities.
- It trains quickly on a laptop, so month-by-month tuning is practical.

We did not compare it with similar libraries such as LightGBM or CatBoost.

**It predicts the forecast's error, not the temperature.** Trees cannot predict far
beyond the values they were trained on, which matters for record heat. Adding a
predicted error to the forecast avoids most of that problem.

**Heatwaves come from the corrected temperatures.** The heatwave score is the smallest
margin above the threshold across the three days. Predicting yes or no directly was
worse: PR-AUC 0.55 against 0.69 with ERA5, and 0.45 against 0.61 with stations (matched
cities, see [docs/method.md](docs/method.md#matched-cities)).

## 5. Testing

Details are in [docs/method.md](docs/method.md).

- **Test month by month, training only on the past.** One heatwave hits several cities at
  once, so a random split would leak it into training. A 10-day gap reflects the delay in
  ERA5 data.
- **Keep 2026 for the final test.** No XGBoost model has been scored on it.
- **Use a linear regression as the baseline.** XGBoost has to beat the simplest possible
  correction, not only the published forecast.
- **Prefer simple settings.** The data is small and noisy, so results within 0.5% count as
  tied and the simplest wins.
- **Tune on temperature error, not heatwaves.** There are too few heatwaves to rank
  settings reliably.

## 6. Station readings as the truth

**Decision:** keep both versions of the dataset, and treat the station version as the more
trustworthy one.

Against stations in the 40 matched cities, ERA5 reads 1.5 C too cool on average in summer.
A model trained on it partly learns that bias instead of fixing the forecast. See
[Checking ERA5 against real stations](docs/results.md#checking-era5-against-real-stations).

## 7. Comparing the two models fairly

**Decision:** compare the ERA5 and station models on the same data, in
`notebooks/confusion_matrix.ipynb`.

- **Same 40 cities and same rows** for training and scoring, listed in
  [docs/method.md](docs/method.md#matched-cities). Matching only the cities still left the
  ERA5 model with extra rows.
- **Same heatwaves:** both are checked against station readings.
- **Own thresholds:** each model warns using thresholds from its own source. Otherwise
  ERA5's cool bias alone would stop most of the ERA5 model's warnings.

On this basis the station model did better in summer 2025. See
[Comparing the two models](docs/results.md#comparing-the-two-models).

## Still open

- **The warning cut-off.** Lowering it catches more heatwaves but gives more false
  warnings. See [the cut-off table](docs/results.md#retraining-on-station-readings).
- **Retuning on the matched cities.** The settings come from the original 50 and 41 cities.
- **The final test on 2026.**
