"""
Permutation importance and XGBoost SHAP-style contributions for two targets:
- avg_base_fee_gwei_next_h25
- avg_gas_used_ratio_next_h25

Uses xgboost Booster pred_contribs instead of the external shap package because
importing shap exits silently in this environment.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from xgboost import XGBRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed_v1_1"
RESULTS_DIR = PROJECT_ROOT / "results"
TARGETS = {
    "base_fee": "avg_base_fee_gwei_next_h25",
    "gas_ratio": "avg_gas_used_ratio_next_h25",
}
BEST_PARAMS = {
    "base_fee": {"max_depth": 3, "n_estimators": 100, "learning_rate": 0.05},
    "gas_ratio": {"max_depth": 3, "n_estimators": 100, "learning_rate": 0.05},
}


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def load_data(target: str) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    features = pd.read_csv(DATA_DIR / "feature_columns_primary.csv")["feature"].tolist()
    cols = ["number", "day", target] + features
    train = pd.read_parquet(DATA_DIR / "train.parquet", columns=cols).dropna(subset=[target]).copy()
    test = pd.read_parquet(DATA_DIR / "test.parquet", columns=cols).dropna(subset=[target]).copy()
    return train, test, features


def train_xgb(train: pd.DataFrame, features: list[str], target: str, params: dict) -> XGBRegressor:
    model = XGBRegressor(
        objective="reg:squarederror",
        subsample=0.8,
        colsample_bytree=0.9,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
        verbosity=0,
        **params,
    )
    model.fit(train[features], train[target])
    return model


def permutation_importance(model: XGBRegressor, test: pd.DataFrame, features: list[str], target: str, key: str) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    y = test[target].to_numpy(dtype=float)
    baseline = rmse(y, model.predict(test[features]))
    rows = []
    for feature in features:
        increments = []
        for repeat in range(5):
            x_perm = test[features].copy()
            x_perm[feature] = rng.permutation(x_perm[feature].to_numpy())
            perm_rmse = rmse(y, model.predict(x_perm))
            increments.append(perm_rmse - baseline)
            rows.append(
                {
                    "target_key": key,
                    "target": target,
                    "feature": feature,
                    "repeat": repeat,
                    "baseline_rmse": baseline,
                    "permuted_rmse": perm_rmse,
                    "rmse_increment": perm_rmse - baseline,
                }
            )
    detail = pd.DataFrame(rows)
    detail.to_csv(RESULTS_DIR / f"xgb_{key}_permutation_importance_repeats.csv", index=False)
    summary = (
        detail.groupby(["target_key", "target", "feature"], as_index=False)
        .agg(
            baseline_rmse=("baseline_rmse", "first"),
            mean_rmse_increment=("rmse_increment", "mean"),
            std_rmse_increment=("rmse_increment", "std"),
        )
        .sort_values("mean_rmse_increment", ascending=False)
        .reset_index(drop=True)
    )
    summary.to_csv(RESULTS_DIR / f"xgb_{key}_permutation_importance.csv", index=False)
    return summary


def shap_contrib_importance(model: XGBRegressor, train: pd.DataFrame, features: list[str], target: str, key: str) -> pd.DataFrame:
    sample = train.sample(n=min(50_000, len(train)), random_state=42)
    dmatrix = xgb.DMatrix(sample[features], feature_names=features)
    contrib = model.get_booster().predict(dmatrix, pred_contribs=True)
    # Last column is bias term.
    shap_values = contrib[:, :-1]
    summary = pd.DataFrame(
        {
            "target_key": key,
            "target": target,
            "feature": features,
            "mean_abs_shap": np.mean(np.abs(shap_values), axis=0),
            "mean_shap": np.mean(shap_values, axis=0),
            "sample_size": len(sample),
        }
    ).sort_values("mean_abs_shap", ascending=False)
    summary.to_csv(RESULTS_DIR / f"xgb_{key}_shap_importance.csv", index=False)
    return summary


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    combined_perm = []
    combined_shap = []
    for key, target in TARGETS.items():
        train, test, features = load_data(target)
        model = train_xgb(train, features, target, BEST_PARAMS[key])
        combined_perm.append(permutation_importance(model, test, features, target, key))
        combined_shap.append(shap_contrib_importance(model, train, features, target, key))
    perm = pd.concat(combined_perm, ignore_index=True)
    shap_summary = pd.concat(combined_shap, ignore_index=True)
    perm.to_csv(RESULTS_DIR / "xgb_permutation_importance_comparison.csv", index=False)
    shap_summary.to_csv(RESULTS_DIR / "xgb_shap_importance_comparison.csv", index=False)
    print("PERMUTATION_TOP10")
    print(perm.groupby("target_key").head(10).to_string(index=False))
    print("SHAP_TOP10")
    print(shap_summary.groupby("target_key").head(10).to_string(index=False))


if __name__ == "__main__":
    main()
