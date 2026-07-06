"""
RF, Spark GBT, and XGBoost for avg_gas_used_ratio_next_h25.

Uses Split B expanding-window validation for hyperparameter selection.
"""

from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed_v1_1"
RESULTS_DIR = PROJECT_ROOT / "results"
TARGET = "avg_gas_used_ratio_next_h25"
SPLIT_B_FOLDS = [
    ("fold_1", "2021-08-06", "2021-08-12", "2021-08-13", "2021-08-19"),
    ("fold_2", "2021-08-06", "2021-08-19", "2021-08-20", "2021-08-26"),
    ("fold_3", "2021-08-06", "2021-08-26", "2021-08-27", "2021-09-02"),
    ("fold_4", "2021-08-06", "2021-09-02", "2021-09-03", "2021-09-09"),
    ("fold_5", "2021-08-06", "2021-09-09", "2021-09-10", "2021-09-16"),
]


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_true - y_pred
    sse = float(np.sum(err**2))
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return {
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "r2": float(1 - sse / sst) if sst > 0 else np.nan,
    }


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    features = pd.read_csv(DATA_DIR / "feature_columns_primary.csv")["feature"].tolist()
    cols = ["number", "day", TARGET] + features
    train = pd.read_parquet(DATA_DIR / "train.parquet", columns=cols)
    test = pd.read_parquet(DATA_DIR / "test.parquet", columns=cols)
    train = train.dropna(subset=[TARGET]).copy()
    test = test.dropna(subset=[TARGET]).copy()
    return train, test, features


def date_slice(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    return df[(df["day"] >= start) & (df["day"] <= end)].copy()


def summarize_cv(cv: pd.DataFrame) -> pd.DataFrame:
    param_cols = [c for c in cv.columns if c.startswith("param_")]
    return (
        cv.groupby(param_cols, as_index=False)
        .agg(
            mean_val_rmse=("rmse", "mean"),
            std_val_rmse=("rmse", "std"),
            mean_val_mae=("mae", "mean"),
            mean_val_r2=("r2", "mean"),
        )
        .sort_values(["mean_val_rmse"] + param_cols, ascending=True)
        .reset_index(drop=True)
    )


def rolling_cv_sklearn(
    model_name: str,
    train: pd.DataFrame,
    features: list[str],
    param_grid: list[dict[str, float | int]],
    factory: Callable[[dict[str, float | int]], object],
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    rows = []
    for params in param_grid:
        for fold_name, tr_start, tr_end, val_start, val_end in SPLIT_B_FOLDS:
            fold_train = date_slice(train, tr_start, tr_end)
            fold_val = date_slice(train, val_start, val_end)
            if fold_train["number"].max() >= fold_val["number"].min():
                raise AssertionError(f"Split B order violated in {fold_name}")
            model = factory(params)
            model.fit(fold_train[features], fold_train[TARGET])
            pred = model.predict(fold_val[features])
            row = {
                "model": model_name,
                "fold": fold_name,
                "train_rows": len(fold_train),
                "val_rows": len(fold_val),
                **{f"param_{k}": v for k, v in params.items()},
                **metrics(fold_val[TARGET].to_numpy(), pred),
            }
            rows.append(row)
    cv = pd.DataFrame(rows)
    best_row = summarize_cv(cv).iloc[0]
    best = {col.replace("param_", ""): best_row[col] for col in best_row.index if col.startswith("param_")}
    return cv, best


def rf_grid() -> list[dict[str, int]]:
    return [
        {"numTrees": num_trees, "maxDepth": max_depth}
        for num_trees, max_depth in product((50, 100, 200), (5, 10, 15))
    ]


def xgb_grid() -> list[dict[str, float | int]]:
    return [
        {"max_depth": max_depth, "n_estimators": n_estimators, "learning_rate": learning_rate}
        for max_depth, n_estimators, learning_rate in product((3, 5, 7), (100, 300), (0.05, 0.1))
    ]


def run_rf(train: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    def factory(params: dict[str, float | int]) -> RandomForestRegressor:
        return RandomForestRegressor(
            n_estimators=int(params["numTrees"]),
            max_depth=int(params["maxDepth"]),
            random_state=42,
            n_jobs=-1,
            min_samples_leaf=5,
        )

    cv, best = rolling_cv_sklearn("RF", train, features, rf_grid(), factory)
    cv.to_csv(RESULTS_DIR / "rf_avg_h25_rolling_cv_folds.csv", index=False)
    summarize_cv(cv).to_csv(RESULTS_DIR / "rf_avg_h25_rolling_cv_summary.csv", index=False)
    model = factory(best)
    model.fit(train[features], train[TARGET])
    pred = model.predict(test[features])
    pd.DataFrame({"number": test["number"], "day": test["day"], TARGET: test[TARGET], "prediction_rf_avg_h25": pred}).to_csv(
        RESULTS_DIR / "rf_avg_h25_test_predictions.csv", index=False
    )
    return pd.DataFrame([{ "model": "RF", "target": TARGET, **best, **metrics(test[TARGET].to_numpy(), pred)}])


def run_xgb(train: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    def factory(params: dict[str, float | int]) -> XGBRegressor:
        return XGBRegressor(
            max_depth=int(params["max_depth"]),
            n_estimators=int(params["n_estimators"]),
            learning_rate=float(params["learning_rate"]),
            objective="reg:squarederror",
            subsample=0.8,
            colsample_bytree=0.9,
            random_state=42,
            n_jobs=-1,
            tree_method="hist",
            verbosity=0,
        )

    cv, best = rolling_cv_sklearn("XGBoost", train, features, xgb_grid(), factory)
    cv.to_csv(RESULTS_DIR / "xgb_avg_h25_rolling_cv_folds.csv", index=False)
    summarize_cv(cv).to_csv(RESULTS_DIR / "xgb_avg_h25_rolling_cv_summary.csv", index=False)
    model = factory(best)
    model.fit(train[features], train[TARGET])
    pred = model.predict(test[features])
    pd.DataFrame({"number": test["number"], "day": test["day"], TARGET: test[TARGET], "prediction_xgb_avg_h25": pred}).to_csv(
        RESULTS_DIR / "xgb_avg_h25_test_predictions.csv", index=False
    )
    return pd.DataFrame([{ "model": "XGBoost", "target": TARGET, **best, **metrics(test[TARGET].to_numpy(), pred)}])


def run_spark_gbt(train: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    from pyspark.ml import Pipeline
    from pyspark.ml.feature import VectorAssembler
    from pyspark.ml.regression import GBTRegressor
    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder.appName("ethereum-gbt-avg-h25")
        .master("local[*]")
        .config("spark.driver.memory", "6g")
        .config("spark.sql.shuffle.partitions", "32")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    grid = [
        {"maxDepth": max_depth, "maxIter": max_iter, "stepSize": step_size}
        for max_depth, max_iter, step_size in product((3, 5, 7), (20, 50, 100), (0.05, 0.1, 0.2))
    ]
    assembler = VectorAssembler(inputCols=features, outputCol="features")
    rows = []
    for params in grid:
        for fold_name, tr_start, tr_end, val_start, val_end in SPLIT_B_FOLDS:
            fold_train = date_slice(train, tr_start, tr_end)
            fold_val = date_slice(train, val_start, val_end)
            tr_sdf = spark.createDataFrame(fold_train[features + [TARGET]])
            val_sdf = spark.createDataFrame(fold_val[features + [TARGET]])
            gbt = GBTRegressor(
                featuresCol="features",
                labelCol=TARGET,
                predictionCol="prediction",
                maxDepth=int(params["maxDepth"]),
                maxIter=int(params["maxIter"]),
                stepSize=float(params["stepSize"]),
                subsamplingRate=0.8,
                seed=42,
            )
            model = Pipeline(stages=[assembler, gbt]).fit(tr_sdf)
            pred_pd = model.transform(val_sdf).select(TARGET, "prediction").toPandas()
            rows.append(
                {
                    "model": "SparkGBT",
                    "fold": fold_name,
                    "train_rows": len(fold_train),
                    "val_rows": len(fold_val),
                    **{f"param_{k}": v for k, v in params.items()},
                    **metrics(pred_pd[TARGET].to_numpy(), pred_pd["prediction"].to_numpy()),
                }
            )
    cv = pd.DataFrame(rows)
    cv.to_csv(RESULTS_DIR / "gbt_avg_h25_rolling_cv_folds.csv", index=False)
    summary = summarize_cv(cv)
    summary.to_csv(RESULTS_DIR / "gbt_avg_h25_rolling_cv_summary.csv", index=False)
    best_row = summary.iloc[0]
    best = {col.replace("param_", ""): best_row[col] for col in best_row.index if col.startswith("param_")}

    tr_sdf = spark.createDataFrame(train[features + [TARGET]])
    test_sdf = spark.createDataFrame(test[features + [TARGET, "number", "day"]])
    gbt = GBTRegressor(
        featuresCol="features",
        labelCol=TARGET,
        predictionCol="prediction",
        maxDepth=int(best["maxDepth"]),
        maxIter=int(best["maxIter"]),
        stepSize=float(best["stepSize"]),
        subsamplingRate=0.8,
        seed=42,
    )
    model = Pipeline(stages=[assembler, gbt]).fit(tr_sdf)
    pred_pd = model.transform(test_sdf).select("number", "day", TARGET, "prediction").toPandas()
    pred_pd = pred_pd.rename(columns={"prediction": "prediction_gbt_avg_h25"})
    pred_pd.to_csv(RESULTS_DIR / "gbt_avg_h25_test_predictions.csv", index=False)
    out = pd.DataFrame([{ "model": "SparkGBT", "target": TARGET, **best, **metrics(pred_pd[TARGET].to_numpy(), pred_pd["prediction_gbt_avg_h25"].to_numpy())}])
    spark.stop()
    return out


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    train, test, features = load_data()
    outputs = []
    outputs.append(run_rf(train, test, features))
    outputs.append(run_spark_gbt(train, test, features))
    outputs.append(run_xgb(train, test, features))
    result = pd.concat(outputs, ignore_index=True)
    result.to_csv(RESULTS_DIR / "tree_models_avg_h25_metrics.csv", index=False)
    print(result.to_string(index=False))
    if (result["r2"] > 0.5).any():
        suspicious = result[result["r2"] > 0.5]
        raise RuntimeError(f"Suspiciously high R2 detected:\n{suspicious.to_string(index=False)}")


if __name__ == "__main__":
    main()
