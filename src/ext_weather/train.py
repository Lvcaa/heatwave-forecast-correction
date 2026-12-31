"""Tune the forecast-correction model on 2024-2025 and score its heatwave predictions.

The model predicts how wrong the published forecast is for each of the next three
days. The three corrected days are then turned into one heatwave probability.
Data from TEST_START onwards is dropped on loading and never used here.
With --stations, actual temperatures come from weather stations instead of ERA5.
"""
import json
import sys

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss

from ext_weather import linear_regression
from ext_weather.ingest import ROOT
from ext_weather.prepare import (
    HEATWAVE_DAYS,
    OUTPUT,
    STATION_OUTPUT,
    SUMMER_MONTHS,
    TEST_START,
)

REPORT = ROOT / "reports" / "tuning_2025.json"
STATION_REPORT = ROOT / "reports" / "tuning_2025_stations.json"
FOLD_STARTS = ("2025-06-01", "2025-07-01", "2025-08-01")
GAP_DAYS = 10
MAX_ROUNDS = 1000
COMBINATIONS = 30
SEED = 42
# Combinations within 0.5% of the best error count as tied; the simplest one wins.
TIE = 1.005
START_PARAMS = {"max_depth": 3, "learning_rate": 0.05, "min_child_weight": 20,
                "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 5}
SEARCH = {"max_depth": [2, 3, 4, 5], "learning_rate": [0.02, 0.03, 0.05, 0.1],
          "min_child_weight": [5, 10, 20, 50], "subsample": [0.6, 0.8, 1.0],
          "colsample_bytree": [0.6, 0.8, 1.0], "reg_lambda": [1, 5, 10, 20]}
FEATURES = ["city", "latitude", "longitude", "elevation", "day_sin", "day_cos",
            "days_ahead", "forecast", "forecast_change", "threshold", "margin",
            "humidity_mean", "humidity_min", "rain", "rain_past_30d"]


def load_training_data(stations=False):
    table = pd.read_csv(STATION_OUTPUT if stations else OUTPUT, parse_dates=["date"])
    return table[table["date"] < TEST_START].reset_index(drop=True)


def to_long(table):
    """One row per city, date and day ahead (0, 1, 2), using only values known together."""
    parts = []
    for city, group in table.groupby("city"):
        days = group.set_index("date").asfreq("D")
        for step in range(HEATWAVE_DAYS):
            suffix = f"_plus{step}"
            now = step == 0
            forecast = days["forecast_max_day1" if now else f"outlook_max{suffix}"]
            threshold = days["extreme_threshold" if now else f"outlook_threshold{suffix}"]
            prefix, end = ("forecast", "") if now else ("outlook", suffix)
            # The forecast for the same target day that was issued one day earlier.
            older = (days[f"forecast_max_day{step + 2}"].shift(-step)
                     if step + 2 <= 3 else np.nan)
            part = days[["latitude", "longitude", "elevation", "day_sin", "day_cos",
                         "rain_past_30d", "heatwave_next3"]].copy()
            part["city"] = city
            part["days_ahead"] = step
            part["target_date"] = days.index + pd.Timedelta(days=step)
            part["forecast"] = forecast
            part["forecast_change"] = forecast - older
            part["threshold"] = threshold
            part["margin"] = forecast - threshold
            for name in ("humidity_mean", "humidity_min", "rain"):
                part[name] = days[f"{prefix}_{name}{end}"]
            part["actual"] = days["actual_max"].shift(-step)
            parts.append(part.reset_index())
    rows = pd.concat(parts, ignore_index=True).dropna(subset=["forecast", "actual"])
    rows["city"] = rows["city"].astype("category")
    rows["correction"] = rows["actual"] - rows["forecast"]
    return rows.reset_index(drop=True)


def folds(rows):
    """Yield (train, score) row masks: train on the past, skip a gap, score one month."""
    for start in map(pd.Timestamp, FOLD_STARTS):
        train = rows["target_date"] < start - pd.Timedelta(days=GAP_DAYS)
        score = (rows["date"] >= start) & (rows["date"] < start + pd.offsets.MonthBegin(1))
        yield train, score


def booster_params(params):
    return {**params, "objective": "reg:squarederror", "tree_method": "hist",
            "seed": SEED, "nthread": 4}


def matrix(rows):
    return xgb.DMatrix(rows[FEATURES], rows["correction"], enable_categorical=True)


def tune(rows):
    """Try the starting parameters and random combinations; rank by summer 2025 RMSE."""
    data = [(matrix(rows[train]), matrix(rows[score]), int(score.sum()))
            for train, score in folds(rows)]
    total = sum(size for *_, size in data)
    rng = np.random.default_rng(SEED)
    candidates = [START_PARAMS]
    while len(candidates) < COMBINATIONS:
        candidate = {name: rng.choice(values).item() for name, values in SEARCH.items()}
        if candidate not in candidates:
            candidates.append(candidate)
    results = []
    for params in candidates:
        squared_error = np.zeros(MAX_ROUNDS)
        for train, score, size in data:
            history = {}
            xgb.train(booster_params(params), train, MAX_ROUNDS, evals=[(score, "score")],
                      evals_result=history, verbose_eval=False)
            squared_error += np.square(history["score"]["rmse"]) * size
        rmse = np.sqrt(squared_error / total)
        results.append({**params, "rounds": int(rmse.argmin()) + 1, "rmse": float(rmse.min())})
    return pd.DataFrame(results).sort_values("rmse").reset_index(drop=True)


def choose(ranking):
    """Among tied combinations take the shallowest trees, then the fewest rounds."""
    tied = ranking[ranking["rmse"] <= ranking["rmse"].min() * TIE]
    return tied.sort_values(["max_depth", "rounds"]).iloc[0]


def predict_model(rows, params, rounds):
    """Corrected temperatures for the scored months, each from a model of the past only."""
    predictions = pd.Series(np.nan, index=rows.index)
    for train, score in folds(rows):
        model = xgb.train(booster_params(params), matrix(rows[train]), rounds)
        predictions[score] = rows.loc[score, "forecast"] + model.predict(matrix(rows[score]))
    return predictions


def predict_linear(rows):
    """Linear regression baseline, scored month by month like XGBoost."""
    predictions = pd.Series(np.nan, index=rows.index)
    for train, score in folds(rows):
        lines = linear_regression.fit(rows[train])
        predictions[score] = linear_regression.predict(rows[score], lines)
    return predictions


def heatwave_margin(rows, predictions):
    """How far the coolest of the three predicted days is above its threshold."""
    scored = rows.assign(over=predictions - rows["threshold"]).dropna(
        subset=["over", "heatwave_next3"])
    grouped = scored.groupby(["date", "city"], observed=True)
    result = grouped.agg(margin=("over", "min"), days=("over", "size"),
                         heatwave=("heatwave_next3", "first"))
    return result[result["days"] == HEATWAVE_DAYS].drop(columns="days")


def predict_yes_no(rows):
    """Comparison: a small classifier trained directly on the heatwave label."""
    fixed = ["latitude", "longitude", "elevation", "day_sin", "day_cos", "rain_past_30d"]
    per_day = ["forecast", "forecast_change", "margin", "humidity_mean", "humidity_min", "rain"]
    wide = rows.pivot(index=["date", "city"], columns="days_ahead", values=per_day)
    wide.columns = [f"{name}_{step}" for name, step in wide.columns]
    first = rows[rows["days_ahead"] == 0].set_index(["date", "city"])
    wide = wide.join(first[[*fixed, "heatwave_next3"]]).dropna(
        subset=["heatwave_next3", *(f"margin_{step}" for step in range(HEATWAVE_DAYS))])
    dates = wide.index.get_level_values("date")
    summer = dates.month.isin(SUMMER_MONTHS)
    features = wide.drop(columns="heatwave_next3")
    predictions = pd.Series(np.nan, index=wide.index)
    last_day = pd.Timedelta(days=HEATWAVE_DAYS - 1)
    for start in map(pd.Timestamp, FOLD_STARTS):
        train = summer & (dates + last_day < start - pd.Timedelta(days=GAP_DAYS))
        score = (dates >= start) & (dates < start + pd.offsets.MonthBegin(1))
        model = xgb.XGBClassifier(max_depth=2, learning_rate=0.05, n_estimators=150,
                                  min_child_weight=2, subsample=0.8, colsample_bytree=0.8,
                                  reg_lambda=5, random_state=SEED, n_jobs=4)
        model.fit(features[train], wide.loc[train, "heatwave_next3"])
        predictions[score] = model.predict_proba(features[score])[:, 1]
    result = wide[["heatwave_next3"]].assign(score=predictions).dropna()
    return result.rename(columns={"heatwave_next3": "heatwave"})


def count_warnings(table):
    """Warnings when all three predicted days are above their thresholds."""
    warned, actual = table["margin"] > 0, table["heatwave"] == 1
    return {"warnings": int(warned.sum()), "correct": int((warned & actual).sum()),
            "heatwave_rows": int(actual.sum())}


def out_of_fold_probability(table):
    """Heatwave probability for each month from a curve fitted on the other months."""
    months = table.index.get_level_values("date").month
    probability = pd.Series(np.nan, index=table.index)
    for month in np.unique(months):
        other = table[months != month]
        curve = LogisticRegression().fit(other[["margin"]], other["heatwave"])
        probability[months == month] = curve.predict_proba(
            table.loc[months == month, ["margin"]])[:, 1]
    return probability


def precision_at_recall(actual, score, recall):
    """Best share of correct warnings among cut-offs that catch at least this many."""
    order = np.argsort(-np.asarray(score), kind="stable")
    hits = np.asarray(actual)[order].cumsum()
    precision = hits / np.arange(1, len(hits) + 1)
    return float(precision[hits / hits[-1] >= recall - 1e-9].max())


def evaluate(rows, predictions, recall):
    scored = predictions.notna()
    error = predictions[scored] - rows.loc[scored, "actual"]
    hot = rows.loc[scored, "margin"] > 0
    table = heatwave_margin(rows, predictions)
    return {
        "rmse": float(np.sqrt((error ** 2).mean())),
        "bias": float(error.mean()),
        "rmse_when_forecast_is_extreme": float(np.sqrt((error[hot] ** 2).mean())),
        "bias_when_forecast_is_extreme": float(error[hot].mean()),
        "pr_auc": float(average_precision_score(table["heatwave"], table["margin"])),
        "precision_at_forecast_recall": precision_at_recall(
            table["heatwave"], table["margin"], recall),
        "brier": float(brier_score_loss(table["heatwave"], out_of_fold_probability(table))),
    }


def compare(rows, better, baseline, repeats=1000):
    """95% range for the improvement, resampling whole weeks to respect hot spells."""
    first, second = heatwave_margin(rows, better), heatwave_margin(rows, baseline)
    scored = rows[better.notna()]
    squared = pd.DataFrame({
        "week": scored["date"].dt.to_period("W"),
        "better": (better[scored.index] - scored["actual"]) ** 2,
        "baseline": (baseline[scored.index] - scored["actual"]) ** 2})
    weekly = squared.groupby("week").agg(["sum", "size"])
    weeks = weekly.index
    week_of = first.index.get_level_values("date").to_period("W")
    positions = [np.flatnonzero(week_of == week) for week in weeks]
    rng = np.random.default_rng(SEED)
    rmse, pr_auc = [], []
    for _ in range(repeats):
        pick = rng.integers(len(weeks), size=len(weeks))
        sums = weekly.iloc[pick].sum()
        rmse.append(np.sqrt(sums["better", "sum"] / sums["better", "size"])
                    - np.sqrt(sums["baseline", "sum"] / sums["baseline", "size"]))
        index = np.concatenate([positions[i] for i in pick])
        actual = first["heatwave"].to_numpy()[index]
        if actual.any():
            pr_auc.append(average_precision_score(actual, first["margin"].to_numpy()[index])
                          - average_precision_score(actual, second["margin"].to_numpy()[index]))
    return {"rmse_change": np.percentile(rmse, [2.5, 97.5]).tolist(),
            "pr_auc_change": np.percentile(pr_auc, [2.5, 97.5]).tolist()}


def main(stations=False):
    rows = to_long(load_training_data(stations))
    ranking = tune(rows)
    print(ranking.head(8).round(4).to_string(index=False))
    best = choose(ranking)
    params = {name: best[name].item() for name in SEARCH}
    params["max_depth"] = int(params["max_depth"])
    rounds = int(best["rounds"])

    raw = rows["forecast"].where(np.logical_or.reduce([score for _, score in folds(rows)]))
    linear, model = predict_linear(rows), predict_model(rows, params, rounds)
    table = heatwave_margin(rows, raw)
    recall = float((table["margin"] > 0)[table["heatwave"] == 1].mean())
    methods = {"published forecast": raw, "linear regression": linear, "xgboost": model}
    metrics = {name: evaluate(rows, predictions, recall)
               for name, predictions in methods.items()}
    warnings = {name: count_warnings(heatwave_margin(rows, predictions))
                for name, predictions in methods.items()}
    direct = predict_yes_no(rows)
    yes_no = {
        "pr_auc": float(average_precision_score(direct["heatwave"], direct["score"])),
        "precision_at_forecast_recall": precision_at_recall(
            direct["heatwave"], direct["score"], recall)}
    ranges = {"xgboost vs published forecast": compare(rows, model, raw),
              "xgboost vs linear regression": compare(rows, model, linear)}
    print(pd.DataFrame(metrics).round(3).to_string())
    print(f"Recall used for precision: {recall:.3f}")
    print(pd.DataFrame(warnings).to_string())
    print(f"Yes/no classifier: {yes_no}")
    print(json.dumps(ranges, indent=2))
    print(f"Chosen: {params}, rounds {rounds}")

    report = STATION_REPORT if stations else REPORT
    report.parent.mkdir(exist_ok=True)
    report.write_text(json.dumps({
        "actual_temperatures": "weather stations" if stations else "ERA5",
        "scored_on": "summer 2025, month by month", "params": params, "rounds": rounds,
        "forecast_recall": recall, "metrics": metrics,
        "warnings": warnings, "yes_no_classifier": yes_no, "ranges_95": ranges}, indent=2) + "\n")


if __name__ == "__main__":
    main(stations="--stations" in sys.argv[1:])
