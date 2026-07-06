"""
Naive persistence baselines for h=25 only.

Target: avg_gas_used_ratio_next_h25.
Predictions:
- NAIVE_instant: gas_used_ratio_t
- NAIVE_trailing_avg: trailing_avg_gas_used_ratio_25
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed_v1_1"
RESULTS_DIR = PROJECT_ROOT / "results"
LABEL = "avg_gas_used_ratio_next_h25"
PREDICTION_COLUMNS = {
    "NAIVE_instant": "gas_used_ratio_t",
    "NAIVE_trailing_avg": "trailing_avg_gas_used_ratio_25",
}


def load_split(name: str) -> pd.DataFrame:
    cols = ["number", "day", LABEL] + list(PREDICTION_COLUMNS.values())
    parquet_path = DATA_DIR / f"{name}.parquet"
    if parquet_path.exists():
        return pd.read_parquet(parquet_path, columns=cols)
    return pd.read_csv(DATA_DIR / f"{name}.csv", usecols=cols)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_true - y_pred
    sse = float(np.sum(err**2))
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return {
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "r2": float(1 - sse / sst) if sst > 0 else np.nan,
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    train_raw = load_split("train")
    test_raw = load_split("test")

    train_nan = int(train_raw[LABEL].isna().sum())
    test_nan = int(test_raw[LABEL].isna().sum())
    rows = []
    prediction_outputs = []
    for model_name, pred_col in PREDICTION_COLUMNS.items():
        train = train_raw.dropna(subset=[LABEL, pred_col]).copy()
        test = test_raw.dropna(subset=[LABEL, pred_col]).copy()
        for split_name, raw, clean in [("train", train_raw, train), ("test", test_raw, test)]:
            rows.append(
                {
                    "model": model_name,
                    "horizon": 25,
                    "target": LABEL,
                    "split": split_name,
                    "rows_before_drop": len(raw),
                    "nan_labels_dropped": int(raw[LABEL].isna().sum()),
                    "nan_prediction_dropped": int(raw[pred_col].isna().sum()),
                    "rows_after_drop": len(clean),
                    **evaluate(clean[LABEL].to_numpy(), clean[pred_col].to_numpy()),
                }
            )
        pred_out = test[["number", "day", LABEL]].copy()
        pred_out["model"] = model_name
        pred_out["prediction"] = test[pred_col].to_numpy()
        prediction_outputs.append(pred_out)

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "naive_avg_h25_metrics.csv", index=False)
    pd.concat(prediction_outputs, ignore_index=True).to_csv(
        RESULTS_DIR / "naive_avg_h25_test_predictions.csv", index=False
    )

    print("NAIVE avg h=25 complete")
    print(f"train nan labels dropped: {train_nan}")
    print(f"test nan labels dropped: {test_nan}")
    print("test metrics:")
    print(out[out["split"].eq("test")][["model", "rmse", "mae", "r2"]].to_string(index=False))


if __name__ == "__main__":
    main()
