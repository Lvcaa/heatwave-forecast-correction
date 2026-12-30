# Extreme weather forecasting

Data preparation for predicting next-day maximum temperature, and the chance of
extreme heat, by correcting a published weather forecast.

## Usage

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python -m ext_weather.ingest    # download raw data; safe to rerun
uv run python -m ext_weather.prepare   # build the training table
uv run pytest
```

Cities are listed in `config/cities.csv`. Raw downloads go to `data/raw` (not in
git). The prepared table is `data/processed/daily_max_temperature.csv`.

## Data

One row per city per day, 10 European cities, from 20 January 2024 (the first
day with a complete archived forecast).

| Column | Meaning |
|---|---|
| `forecast_max_day1`, `_day2`, `_day3` | Forecast maximum (C), made about 1, 2 or 3 days ahead |
| `actual_max` | ERA5 maximum (C): the regression target |
| `extreme_threshold` | 95th percentile of the daily maximum, 1991-2020, within 7 days of that calendar day |
| `is_extreme` | 1 if `actual_max` is above the threshold: the classification target |
| `outlook_max_plus1`, `_plus2` | Forecast maximum for the next two days, made at the same time as `forecast_max_day1` |
| `outlook_threshold_plus1`, `_plus2` | `extreme_threshold` for those two days |
| `in_heatwave` | 1 if the day is in June-August and part of 3 or more extreme days in a row |
| `heatwave_next3` | 1 if this day and the next two are all extreme (June-August only): the heatwave target |
| `day_sin`, `day_cos` | Time of year |
| `latitude`, `longitude`, `elevation` | Location |
| `split` | `train` before 2026, `test` from 2026 |

`actual_max`, `is_extreme`, `in_heatwave` and `heatwave_next3` describe what
happened. Do not use them as model inputs.

`heatwave_next3` is blank where the next two days are not known yet, and on the
last two training days, whose answer would depend on test data.

## Known limits

- `actual_max` is reanalysis, a model-based reconstruction, not a station
  reading. Forecast errors measured against it can partly reflect ERA5 itself.
  Replace it with ECA&D station data before reporting final results.
- `is_extreme` means unusually warm for the time of year, so it also marks mild
  winter days. Filter to summer for heatwave work.
- Each hour of `forecast_max_day1` comes from a run about 24 hours before that
  hour. The complete value is therefore only available at the end of the day before.
- Days use a fixed UTC offset per city, without daylight saving.
- Heatwaves are few (84 positive `heatwave_next3` rows in training) and often hit
  several cities at once, so they are not independent examples.
- Longer-lead forecasts are blank on the first one or two days.

## Attribution

[Weather data by Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0). Changes:
hourly values were aggregated to daily maxima and combined with derived columns.
ERA5 contains modified Copernicus Climate Change Service information. Neither the
European Commission nor ECMWF is responsible for any use of it.
