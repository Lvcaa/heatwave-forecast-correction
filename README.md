# Heatwave forecast correction

Predicts heatwaves up to three days ahead in European and Mediterranean cities, by
correcting the maximum temperatures in a published weather forecast.

## Usage

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python -m ext_weather.ingest    # download raw data; safe to rerun
uv run python -m ext_weather.prepare   # build the training table
uv run python -m ext_weather.stations  # download weather station readings
uv run python -m ext_weather.prepare --stations   # same table with measured temperatures
uv run python -m ext_weather.train     # tune and score on summer 2025 (ERA5)
uv run python -m ext_weather.train --stations     # the same with measured temperatures
uv run pytest
```

Cities are listed in `config/cities.csv`. Raw downloads go to `data/raw` (not in
git). The prepared table is `data/processed/daily_max_temperature.csv`.

## Data

One row per city per day for 50 cities in Europe and around the Mediterranean, from
20 January 2024, the first day with a complete archived forecast (4 February 2024 for
London, Dublin and Edinburgh).

| Column | Meaning |
|---|---|
| `forecast_max_day1`, `_day2`, `_day3` | Forecast maximum (C), made about 1, 2 or 3 days ahead |
| `actual_max` | ERA5 maximum (C): the regression target |
| `extreme_threshold` | 95th percentile of the daily maximum, 1991-2020, within 7 days of that calendar day |
| `is_extreme` | 1 if `actual_max` is above the threshold: the classification target |
| `outlook_max_plus1`, `_plus2` | Forecast maximum for the next two days, made at the same time as `forecast_max_day1` |
| `outlook_threshold_plus1`, `_plus2` | `extreme_threshold` for those two days |
| `forecast_humidity_mean`, `_min` | Forecast relative humidity (%) for the day: average and lowest hour |
| `forecast_rain` | Forecast total rain for the day (mm) |
| `outlook_humidity_*`, `outlook_rain_*` | The same for the next two days (`_plus1`, `_plus2`) |
| `rain_past_30d` | ERA5 rain (mm) over 30 days, ending 8 days before the date because recent values are published late |
| `in_heatwave` | 1 if the day is in June-August and part of 3 or more extreme days in a row |
| `heatwave_next3` | 1 if this day and the next two are all extreme (June-August only): the heatwave target |
| `day_sin`, `day_cos` | Time of year |
| `latitude`, `longitude`, `elevation` | Location |
| `split` | `train` before 2026, `test` from 2026 |

`actual_max`, `is_extreme`, `in_heatwave` and `heatwave_next3` describe what
happened. Do not use them as model inputs.

`heatwave_next3` is blank where the next two days are not known yet, and on the
last two training days, whose answer would depend on test data.

## Model

XGBoost predicts how wrong the published forecast is for each of the next three
days. The smallest margin above the threshold across the three corrected days
gives the heatwave score. Tuning scores June, July and August 2025 in turn,
training only on earlier data with a 10-day gap.

The baseline is a linear regression, one line per city and day ahead
(`src/ext_weather/linear_regression.py`, plots in `notebooks/linear_regression.ipynb`):

```
actual temperature = intercept + slope x forecast temperature
```

Summer 2025 results, measured against weather stations in 40 cities, 134 heatwave rows:

| | Published forecast | Linear regression | XGBoost |
|---|---|---|---|
| RMSE (C) | 1.81 | 1.44 | 1.39 |
| Precision | 61% | 56% | 61% |
| Recall | 45% | 57% | 59% |

XGBoost clearly beats the published forecast. On heatwaves it is level with the linear
regression. Settings were chosen on this same summer, so its figures are slightly
optimistic. 2026 is reserved for the final test.

More detail:

- [DECISIONS.md](DECISIONS.md): what we chose and why
- [docs/method.md](docs/method.md): testing, cities used, settings and metrics
- [docs/results.md](docs/results.md): all results, including the ERA5 version, and limits

## Station version

`data/processed/daily_max_temperature_stations.csv` has the same columns for 41
cities, with `actual_max`, the thresholds and the labels taken from weather stations.
`config/stations.csv` lists the station for each city: 39 from ECA&D and 2 from NOAA
(Zurich and Sarajevo). Stations were chosen by coverage (at least 85 days in each of
the last three summers and 90% of 1991-2020), within 35 km and 150 m in height.
Algiers, Bari, Brussels, Istanbul, Lisbon, Naples, Palermo, Rome and Tunis have no
station that qualifies.

- London and Edinburgh readings are dated one day early and Copenhagen one day late.
  `date_shift_days` corrects this, and `prepare` stops if a station does not follow
  ERA5 from day to day.
- Some stations are 15 to 25 km from the city point the forecast is for (such as
  Marseille, Cagliari and Heathrow), so part of the difference is location.
- ECA&D may fill gaps in a station's record from nearby stations.

## Known limits

- `actual_max` is reanalysis, a model-based reconstruction, not a station
  reading. Forecast errors measured against it can partly reflect ERA5 itself.
  Replace it with ECA&D station data before reporting final results.
- `is_extreme` means unusually warm for the time of year, so it also marks mild
  winter days. Filter to summer for heatwave work.
- Each hour of `forecast_max_day1` comes from a run about 24 hours before that
  hour. The complete value is therefore only available at the end of the day before.
- Days use a fixed UTC offset per city, without daylight saving.
- Bilbao forecasts are about 3 C above ERA5 on average and up to 12.6 C on single days.
  ERA5 probably blends in cooler sea air there, so its "actual" values are doubtful.
- Heatwaves are few (355 positive `heatwave_next3` rows in training) and often hit
  several cities at once, so they are not independent examples.
- Humidity is blank where the archive has no value (most of February 2024 for London,
  Dublin and Edinburgh) or drops to about 0 % for a few hours (a fault in the source).
- Longer-lead forecasts are blank on the first one or two days.

## Attribution

Station data: ECA&D (Klein Tank et al., 2002, Int. J. of Climatol., 22, 1441-1453,
https://www.ecad.eu) and NOAA GHCN-Daily.

[Weather data by Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0). Changes:
hourly values were aggregated to daily maxima and combined with derived columns.
ERA5 contains modified Copernicus Climate Change Service information. Neither the
European Commission nor ECMWF is responsible for any use of it.
