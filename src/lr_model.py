"""
Linear/Ridge/Lasso/ElasticNet model for averaged h=25 target only.

This uses a small NumPy implementation instead of sklearn estimators because
the local sklearn linear solver exits silently in this environment.
"""

from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed_v1_1"
RESULTS_DIR = PROJECT_ROOT / "results"
LABEL = "avg_gas_used_ratio_next_h25"
PREDICTION = "prediction_lr_avg_h25"
REG_PARAMS = (0.0, 0.01, 0.1, 1.0)
ELASTIC_NET_PARAMS = (0.0, 0.5, 1.0)
SPLIT_B_FOLDS = [
    ("fold_1", "2021-08-06", "2021-08-12", "2021-08-13", "2021-08-19"),
    ("fold_2", "2021-08-06", "2021-08-19", "2021-08-20", "2021-08-26"),
    ("fold_3", "2021-08-06", "2021-08-26", "2021-08-27", "2021-09-02"),
    ("fold_4", "2021-08-06", "2021-09-02", "2021-09-03", "2021-09-09"),
    ("fold_5", "2021-08-06", "2021-09-09", "2021-09-10", "2021-09-16"),
]


def metric_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_true - y_pred
    sse = float(np.sum(err**2))
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return {
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "r2": float(1 - sse / sst) if sst > 0 else np.nan,
    }


class StandardizedLinearModel:
    def __init__(self, reg_param: float, elastic_net_param: float) -> None:
        self.reg_param = reg_param
        self.elastic_net_param = elastic_net_param
        self.x_mean: np.ndarray | None = None
        self.x_scale: np.ndarray | None = None
        self.y_mean: float = 0.0
        self.coef: np.ndarray | None = None

    @staticmethod
    def _soft_threshold(value: float, penalty: float) -> float:
        if value > penalty:
            return value - penalty
        if value < -penalty:
            return value + penalty
        return 0.0

    def _standardize(self, x: np.ndarray) -> np.ndarray:
        assert self.x_mean is not None and self.x_scale is not None
        return (x - self.x_mean) / self.x_scale

    def fit(self, x: pd.DataFrame, y: pd.Series) -> "StandardizedLinearModel":
        x_arr = x.to_numpy(dtype=float)
        y_arr = y.to_numpy(dtype=float)
        self.x_mean = x_arr.mean(axis=0)
        self.x_scale = x_arr.std(axis=0)
        self.x_scale[self.x_scale == 0] = 1.0
        self.y_mean = float(y_arr.mean())

        xs = self._standardize(x_arr)
        yc = y_arr - self.y_mean
        alpha = self.reg_param
        l1_ratio = self.elastic_net_param

        if alpha == 0 or l1_ratio == 0:
            ridge_alpha = alpha if l1_ratio == 0 else 0.0
            xtx = xs.T @ xs
            rhs = xs.T @ yc
            if ridge_alpha > 0:
                xtx = xtx + ridge_alpha * len(xs) * np.eye(xs.shape[1])
            self.coef = np.linalg.solve(xtx, rhs)
            return self

        n, p = xs.shape
        coef = np.zeros(p)
        l1_penalty = alpha * l1_ratio
        l2_penalty = alpha * (1 - l1_ratio)
        col_norm = np.mean(xs**2, axis=0) + l2_penalty

        residual = yc.copy()
        for _ in range(5_000):
            max_change = 0.0
            for j in range(p):
                residual += xs[:, j] * coef[j]
                rho = float(np.mean(xs[:, j] * residual))
                new_coef = self._soft_threshold(rho, l1_penalty) / col_norm[j]
                residual -= xs[:, j] * new_coef
                max_change = max(max_change, abs(new_coef - coef[j]))
                coef[j] = new_coef
            if max_change < 1e-8:
                break

        self.coef = coef
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        assert self.coef is not None
        return self._standardize(x.to_numpy(dtype=float)) @ self.coef + self.y_mean


def load_feature_columns() -> list[str]:
    return pd.read_csv(DATA_DIR / "feature_columns_primary.csv")["feature"].tolist()


def load_split(name: str, features: list[str]) -> pd.DataFrame:
    cols = ["number", "day", LABEL] + features
    parquet_path = DATA_DIR / f"{name}.parquet"
    if parquet_path.exists():
        return pd.read_parquet(parquet_path, columns=cols)
    return pd.read_csv(DATA_DIR / f"{name}.csv", usecols=cols)


def date_slice(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    return df[(df["day"] >= start) & (df["day"] <= end)].copy()


def rolling_cv(train: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, dict[str, float]]:
    rows = []
    for reg_param, elastic_net_param in product(REG_PARAMS, ELASTIC_NET_PARAMS):
        for fold_name, tr_start, tr_end, val_start, val_end in SPLIT_B_FOLDS:
            fold_train = date_slice(train, tr_start, tr_end).dropna(subset=[LABEL])
            fold_val = date_slice(train, val_start, val_end).dropna(subset=[LABEL])
            if fold_train["number"].max() >= fold_val["number"].min():
                raise AssertionError(f"Split B time order violated in {fold_name}")

            model = StandardizedLinearModel(reg_param, elastic_net_param)
            model.fit(fold_train[features], fold_train[LABEL])
            pred = model.predict(fold_val[features])
            rows.append(
                {
                    "fold": fold_name,
                    "regParam": reg_param,
                    "elasticNetParam": elastic_net_param,
                    "train_start": tr_start,
                    "train_end": tr_end,
                    "val_start": val_start,
                    "val_end": val_end,
                    "train_rows": len(fold_train),
                    "val_rows": len(fold_val),
                    **metric_dict(fold_val[LABEL].to_numpy(), pred),
                }
            )

    cv = pd.DataFrame(rows)
    summary = summarize_cv(cv)
    best = summary.iloc[0][["regParam", "elasticNetParam", "mean_val_rmse"]].to_dict()
    return cv, best


def summarize_cv(cv: pd.DataFrame) -> pd.DataFrame:
    return (
        cv.groupby(["regParam", "elasticNetParam"], as_index=False)
        .agg(
            mean_val_rmse=("rmse", "mean"),
            std_val_rmse=("rmse", "std"),
            mean_val_mae=("mae", "mean"),
            mean_val_r2=("r2", "mean"),
        )
        .sort_values(["mean_val_rmse", "regParam", "elasticNetParam"], ascending=[True, True, True])
        .reset_index(drop=True)
    )


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    features = load_feature_columns()
    train_raw = load_split("train", features)
    test_raw = load_split("test", features)

    train_nan = int(train_raw[LABEL].isna().sum())
    test_nan = int(test_raw[LABEL].isna().sum())
    train = train_raw.dropna(subset=[LABEL]).copy()
    test = test_raw.dropna(subset=[LABEL]).copy()

    cv, best = rolling_cv(train, features)
    cv.to_csv(RESULTS_DIR / "lr_avg_h25_rolling_cv_folds.csv", index=False)
    summarize_cv(cv).to_csv(RESULTS_DIR / "lr_avg_h25_rolling_cv_summary.csv", index=False)

    reg_param = float(best["regParam"])
    elastic_net_param = float(best["elasticNetParam"])
    model = StandardizedLinearModel(reg_param, elastic_net_param).fit(train[features], train[LABEL])
    train_pred = model.predict(train[features])
    test_pred = model.predict(test[features])
    train_metrics = metric_dict(train[LABEL].to_numpy(), train_pred)
    test_metrics = metric_dict(test[LABEL].to_numpy(), test_pred)

    result = pd.DataFrame(
        [
            {
                "model": "LR",
                "horizon": 25,
                "split": "train",
                "regParam": reg_param,
                "elasticNetParam": elastic_net_param,
                "rows_before_drop": len(train_raw),
                "nan_labels_dropped": train_nan,
                "rows_after_drop": len(train),
                **train_metrics,
            },
            {
                "model": "LR",
                "horizon": 25,
                "split": "test",
                "regParam": reg_param,
                "elasticNetParam": elastic_net_param,
                "rows_before_drop": len(test_raw),
                "nan_labels_dropped": test_nan,
                "rows_after_drop": len(test),
                **test_metrics,
            },
        ]
    )
    result.to_csv(RESULTS_DIR / "lr_avg_h25_metrics.csv", index=False)

    pred_out = test[["number", "day", LABEL]].copy()
    pred_out[PREDICTION] = test_pred
    pred_out.to_csv(RESULTS_DIR / "lr_avg_h25_test_predictions.csv", index=False)

    print("LR avg h=25 complete")
    print(f"features used: {features}")
    print(f"train nan labels dropped: {train_nan}")
    print(f"test nan labels dropped: {test_nan}")
    print(
        "best params: "
        f"regParam={reg_param}, elasticNetParam={elastic_net_param}, "
        f"mean_val_rmse={float(best['mean_val_rmse']):.10f}"
    )
    print("test metrics:")
    print(result[result["split"].eq("test")][["rmse", "mae", "r2"]].to_string(index=False))

    if test_metrics["r2"] >= 0.98:
        raise RuntimeError(
            f"Suspicious LR h=25 R2={test_metrics['r2']:.6f}; investigate leakage before marking complete."
        )


if __name__ == "__main__":
    main()
