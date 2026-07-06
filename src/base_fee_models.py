"""
LR/RF/XGBoost for avg_base_fee_gwei_next_h25.
"""

from __future__ import annotations

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

sys.path.append(str(Path(__file__).resolve().parent))
from lr_model import StandardizedLinearModel  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed_v1_1"
RESULTS_DIR = PROJECT_ROOT / "results"
TARGET = "avg_base_fee_gwei_next_h25"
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
    return {"rmse": float(np.sqrt(np.mean(err**2))), "mae": float(np.mean(np.abs(err))), "r2": float(1 - sse / sst)}


def date_slice(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    return df[(df["day"] >= start) & (df["day"] <= end)].copy()


def summarize(cv: pd.DataFrame) -> pd.DataFrame:
    param_cols = [c for c in cv.columns if c.startswith("param_")]
    return (
        cv.groupby(param_cols, as_index=False)
        .agg(mean_val_rmse=("rmse", "mean"), mean_val_mae=("mae", "mean"), mean_val_r2=("r2", "mean"))
        .sort_values(["mean_val_rmse"] + param_cols)
        .reset_index(drop=True)
    )


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    features = pd.read_csv(DATA_DIR / "feature_columns_primary.csv")["feature"].tolist()
    cols = ["number", "day", TARGET] + features
    train = pd.read_parquet(DATA_DIR / "train.parquet", columns=cols).dropna(subset=[TARGET]).copy()
    test = pd.read_parquet(DATA_DIR / "test.parquet", columns=cols).dropna(subset=[TARGET]).copy()
    return train, test, features


def run_grid(name: str, train: pd.DataFrame, test: pd.DataFrame, features: list[str], grid, factory):
    rows = []
    for params in grid:
        for fold_name, tr_start, tr_end, val_start, val_end in SPLIT_B_FOLDS:
            tr = date_slice(train, tr_start, tr_end)
            va = date_slice(train, val_start, val_end)
            model = factory(params)
            model.fit(tr[features], tr[TARGET])
            pred = model.predict(va[features])
            rows.append(
                {
                    "model": name,
                    "fold": fold_name,
                    **{f"param_{k}": v for k, v in params.items()},
                    **metrics(va[TARGET].to_numpy(), pred),
                }
            )
    cv = pd.DataFrame(rows)
    cv.to_csv(RESULTS_DIR / f"{name.lower()}_base_fee_h25_cv_folds.csv", index=False)
    summary = summarize(cv)
    summary.to_csv(RESULTS_DIR / f"{name.lower()}_base_fee_h25_cv_summary.csv", index=False)
    best_row = summary.iloc[0]
    best = {c.replace("param_", ""): best_row[c] for c in summary.columns if c.startswith("param_")}
    model = factory(best)
    model.fit(train[features], train[TARGET])
    pred = model.predict(test[features])
    pd.DataFrame({"number": test["number"], "day": test["day"], TARGET: test[TARGET], f"prediction_{name.lower()}": pred}).to_csv(
        RESULTS_DIR / f"{name.lower()}_base_fee_h25_test_predictions.csv", index=False
    )
    return {"model": name, "target": TARGET, **best, **metrics(test[TARGET].to_numpy(), pred)}


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    train, test, features = load_data()
    outputs = []

    lr_grid = [{"regParam": r, "elasticNetParam": e} for r, e in product((0.0, 0.01, 0.1, 1.0), (0.0, 0.5, 1.0))]
    outputs.append(
        run_grid(
            "LR",
            train,
            test,
            features,
            lr_grid,
            lambda p: StandardizedLinearModel(float(p["regParam"]), float(p["elasticNetParam"])),
        )
    )

    rf_grid = [{"numTrees": n, "maxDepth": d} for n, d in product((50, 100, 200), (5, 10, 15))]
    outputs.append(
        run_grid(
            "RF",
            train,
            test,
            features,
            rf_grid,
            lambda p: RandomForestRegressor(
                n_estimators=int(p["numTrees"]), max_depth=int(p["maxDepth"]), random_state=42, n_jobs=-1, min_samples_leaf=5
            ),
        )
    )

    xgb_grid = [
        {"max_depth": d, "n_estimators": n, "learning_rate": lr}
        for d, n, lr in product((3, 5, 7), (100, 300), (0.05, 0.1))
    ]
    outputs.append(
        run_grid(
            "XGBoost",
            train,
            test,
            features,
            xgb_grid,
            lambda p: XGBRegressor(
                max_depth=int(p["max_depth"]),
                n_estimators=int(p["n_estimators"]),
                learning_rate=float(p["learning_rate"]),
                objective="reg:squarederror",
                subsample=0.8,
                colsample_bytree=0.9,
                random_state=42,
                n_jobs=-1,
                tree_method="hist",
                verbosity=0,
            ),
        )
    )

    out = pd.DataFrame(outputs).sort_values("rmse")
    out.to_csv(RESULTS_DIR / "base_fee_h25_model_comparison.csv", index=False)
    print(out.to_string(index=False))
    if (out["r2"] > 0.98).any():
        raise RuntimeError(f"Suspiciously high R2:\n{out.to_string(index=False)}")


if __name__ == "__main__":
    main()
