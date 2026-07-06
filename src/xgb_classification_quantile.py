"""
XGBoost classification and quantile regression for avg_gas_used_ratio_next_h25.
"""

from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import auc, f1_score, precision_score, recall_score, roc_curve
from xgboost import XGBClassifier, XGBRegressor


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


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    features = pd.read_csv(DATA_DIR / "feature_columns_primary.csv")["feature"].tolist()
    cols = ["number", "day", TARGET] + features
    train = pd.read_parquet(DATA_DIR / "train.parquet", columns=cols).dropna(subset=[TARGET]).copy()
    test = pd.read_parquet(DATA_DIR / "test.parquet", columns=cols).dropna(subset=[TARGET]).copy()
    return train, test, features


def date_slice(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    return df[(df["day"] >= start) & (df["day"] <= end)].copy()


def binary_metrics(y_true: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    fpr, tpr, _ = roc_curve(y_true, proba)
    pred = (proba >= 0.5).astype(int)
    return {
        "auc": float(auc(fpr, tpr)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "positive_rate_pred": float(pred.mean()),
    }


def pinball_loss(y_true: np.ndarray, pred: np.ndarray, q: float) -> float:
    diff = y_true - pred
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def run_classification(train: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    tau = float(train[TARGET].quantile(0.9))
    train = train.copy()
    test = test.copy()
    train["label"] = (train[TARGET] > tau).astype(int)
    test["label"] = (test[TARGET] > tau).astype(int)
    scale_pos_weight = float((train["label"].eq(0).sum()) / train["label"].eq(1).sum())
    grid = [
        {"max_depth": d, "n_estimators": n, "learning_rate": lr}
        for d, n, lr in product((3, 5, 7), (100, 300), (0.05, 0.1))
    ]
    rows = []
    for params in grid:
        for fold_name, tr_start, tr_end, val_start, val_end in SPLIT_B_FOLDS:
            tr = date_slice(train, tr_start, tr_end)
            va = date_slice(train, val_start, val_end)
            model = XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                scale_pos_weight=scale_pos_weight,
                subsample=0.8,
                colsample_bytree=0.9,
                random_state=42,
                n_jobs=-1,
                tree_method="hist",
                verbosity=0,
                **params,
            )
            model.fit(tr[features], tr["label"])
            proba = model.predict_proba(va[features])[:, 1]
            rows.append({"fold": fold_name, **{f"param_{k}": v for k, v in params.items()}, **binary_metrics(va["label"].to_numpy(), proba)})
    cv = pd.DataFrame(rows)
    summary = (
        cv.groupby(["param_max_depth", "param_n_estimators", "param_learning_rate"], as_index=False)
        .agg(mean_val_auc=("auc", "mean"), mean_val_f1=("f1", "mean"), mean_val_precision=("precision", "mean"), mean_val_recall=("recall", "mean"))
        .sort_values(["mean_val_auc", "mean_val_f1"], ascending=False)
        .reset_index(drop=True)
    )
    cv.to_csv(RESULTS_DIR / "xgb_classification_h25_cv_folds.csv", index=False)
    summary.to_csv(RESULTS_DIR / "xgb_classification_h25_cv_summary.csv", index=False)
    best = summary.iloc[0]
    params = {"max_depth": int(best["param_max_depth"]), "n_estimators": int(best["param_n_estimators"]), "learning_rate": float(best["param_learning_rate"])}
    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        subsample=0.8,
        colsample_bytree=0.9,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
        verbosity=0,
        **params,
    )
    model.fit(train[features], train["label"])
    proba = model.predict_proba(test[features])[:, 1]
    out_metrics = {
        "model": "XGBoostClassifier",
        "target": f"1{{{TARGET} > tau}}",
        "tau_train_p90": tau,
        "train_positive_rate": float(train["label"].mean()),
        "test_positive_rate": float(test["label"].mean()),
        "scale_pos_weight": scale_pos_weight,
        **params,
        **binary_metrics(test["label"].to_numpy(), proba),
    }
    pd.DataFrame([out_metrics]).to_csv(RESULTS_DIR / "xgb_classification_h25_metrics.csv", index=False)
    pd.DataFrame({"number": test["number"], "day": test["day"], TARGET: test[TARGET], "label": test["label"], "proba": proba}).to_csv(
        RESULTS_DIR / "xgb_classification_h25_test_predictions.csv", index=False
    )
    return pd.DataFrame([out_metrics])


def run_quantile(train: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    params = {"max_depth": 3, "n_estimators": 100, "learning_rate": 0.05}
    rows = []
    pred_out = test[["number", "day", TARGET]].copy()
    for q in (0.1, 0.5, 0.9):
        model = XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=q,
            subsample=0.8,
            colsample_bytree=0.9,
            random_state=42,
            n_jobs=-1,
            tree_method="hist",
            verbosity=0,
            **params,
        )
        model.fit(train[features], train[TARGET])
        pred = model.predict(test[features])
        pred_out[f"p{int(q*100)}"] = pred
        rows.append({"model": "XGBoostQuantile", "quantile": q, **params, "pinball_loss": pinball_loss(test[TARGET].to_numpy(), pred, q)})
    coverage_p90 = float((test[TARGET].to_numpy() <= pred_out["p90"].to_numpy()).mean())
    result = pd.DataFrame(rows)
    result["p90_coverage"] = coverage_p90
    result.to_csv(RESULTS_DIR / "xgb_quantile_h25_metrics.csv", index=False)
    pred_out.to_csv(RESULTS_DIR / "xgb_quantile_h25_test_predictions.csv", index=False)
    return result


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    train, test, features = load_data()
    cls = run_classification(train, test, features)
    quant = run_quantile(train, test, features)
    print("CLASSIFICATION")
    print(cls.to_string(index=False))
    print("QUANTILE")
    print(quant.to_string(index=False))


if __name__ == "__main__":
    main()
