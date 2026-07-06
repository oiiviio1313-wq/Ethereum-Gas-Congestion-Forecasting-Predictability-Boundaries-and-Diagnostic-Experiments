"""
sklearn GradientBoostingRegressor fallback for avg_gas_used_ratio_next_h25.

Used only when local PySpark cannot start. Hyperparameter grid mirrors the
Spark GBT spec: maxDepth x maxIter x stepSize with subsamplingRate=0.8.
"""

from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor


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


def date_slice(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    return df[(df["day"] >= start) & (df["day"] <= end)].copy()


def summarize_cv(cv: pd.DataFrame) -> pd.DataFrame:
    return (
        cv.groupby(["param_maxDepth", "param_maxIter", "param_stepSize"], as_index=False)
        .agg(
            mean_val_rmse=("rmse", "mean"),
            std_val_rmse=("rmse", "std"),
            mean_val_mae=("mae", "mean"),
            mean_val_r2=("r2", "mean"),
        )
        .sort_values(["mean_val_rmse", "param_maxDepth", "param_maxIter", "param_stepSize"])
        .reset_index(drop=True)
    )


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    features = pd.read_csv(DATA_DIR / "feature_columns_primary.csv")["feature"].tolist()
    cols = ["number", "day", TARGET] + features
    train = pd.read_parquet(DATA_DIR / "train.parquet", columns=cols).dropna(subset=[TARGET])
    test = pd.read_parquet(DATA_DIR / "test.parquet", columns=cols).dropna(subset=[TARGET])

    all_params = list(product((3, 5, 7), (20, 50, 100), (0.05, 0.1, 0.2)))
    rough_rows = []
    rough_fold = [SPLIT_B_FOLDS[-1]]
    for max_depth, max_iter, step_size in all_params:
        for fold_name, tr_start, tr_end, val_start, val_end in rough_fold:
            fold_train = date_slice(train, tr_start, tr_end)
            fold_val = date_slice(train, val_start, val_end)
            model = GradientBoostingRegressor(
                n_estimators=max_iter,
                max_depth=max_depth,
                learning_rate=step_size,
                subsample=0.8,
                random_state=42,
            )
            model.fit(fold_train[features], fold_train[TARGET])
            pred = model.predict(fold_val[features])
            rough_rows.append(
                {
                    "model": "GBT_sklearn_fallback",
                    "fold": fold_name,
                    "param_maxDepth": max_depth,
                    "param_maxIter": max_iter,
                    "param_stepSize": step_size,
                    "train_rows": len(fold_train),
                    "val_rows": len(fold_val),
                    **metrics(fold_val[TARGET].to_numpy(), pred),
                }
            )

    rough = pd.DataFrame(rough_rows).sort_values("rmse")
    rough.to_csv(RESULTS_DIR / "gbt_sklearn_fallback_avg_h25_rough_fold5.csv", index=False)
    top_params = rough[["param_maxDepth", "param_maxIter", "param_stepSize"]].drop_duplicates().head(3)

    rows = []
    for _, param_row in top_params.iterrows():
        max_depth = int(param_row["param_maxDepth"])
        max_iter = int(param_row["param_maxIter"])
        step_size = float(param_row["param_stepSize"])
        for fold_name, tr_start, tr_end, val_start, val_end in SPLIT_B_FOLDS:
            fold_train = date_slice(train, tr_start, tr_end)
            fold_val = date_slice(train, val_start, val_end)
            model = GradientBoostingRegressor(
                n_estimators=max_iter,
                max_depth=max_depth,
                learning_rate=step_size,
                subsample=0.8,
                random_state=42,
            )
            model.fit(fold_train[features], fold_train[TARGET])
            pred = model.predict(fold_val[features])
            rows.append(
                {
                    "model": "GBT_sklearn_fallback",
                    "fold": fold_name,
                    "param_maxDepth": max_depth,
                    "param_maxIter": max_iter,
                    "param_stepSize": step_size,
                    "train_rows": len(fold_train),
                    "val_rows": len(fold_val),
                    **metrics(fold_val[TARGET].to_numpy(), pred),
                }
            )

    cv = pd.DataFrame(rows)
    cv.to_csv(RESULTS_DIR / "gbt_sklearn_fallback_avg_h25_rolling_cv_folds.csv", index=False)
    summary = summarize_cv(cv)
    summary.to_csv(RESULTS_DIR / "gbt_sklearn_fallback_avg_h25_rolling_cv_summary.csv", index=False)
    best = summary.iloc[0]

    model = GradientBoostingRegressor(
        n_estimators=int(best["param_maxIter"]),
        max_depth=int(best["param_maxDepth"]),
        learning_rate=float(best["param_stepSize"]),
        subsample=0.8,
        random_state=42,
    )
    model.fit(train[features], train[TARGET])
    pred = model.predict(test[features])
    pd.DataFrame(
        {
            "number": test["number"],
            "day": test["day"],
            TARGET: test[TARGET],
            "prediction_gbt_sklearn_fallback_avg_h25": pred,
        }
    ).to_csv(RESULTS_DIR / "gbt_sklearn_fallback_avg_h25_test_predictions.csv", index=False)
    out = pd.DataFrame(
        [
            {
                "model": "GBT_sklearn_fallback",
                "target": TARGET,
                "maxDepth": int(best["param_maxDepth"]),
                "maxIter": int(best["param_maxIter"]),
                "stepSize": float(best["param_stepSize"]),
                **metrics(test[TARGET].to_numpy(), pred),
            }
        ]
    )
    out.to_csv(RESULTS_DIR / "gbt_sklearn_fallback_avg_h25_metrics.csv", index=False)
    print(out.to_string(index=False))
    if float(out["r2"].iloc[0]) > 0.5:
        raise RuntimeError(f"Suspiciously high R2:\n{out.to_string(index=False)}")


if __name__ == "__main__":
    main()
