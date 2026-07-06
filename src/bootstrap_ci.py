"""
Moving block bootstrap confidence intervals for LR h=25 averaged target.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
TARGET = "avg_gas_used_ratio_next_h25"
PREDICTION = "prediction_lr_avg_h25"
BLOCK_LENGTH = 100
N_BOOTSTRAP = 1000
RANDOM_SEED = 42


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_true - y_pred
    sse = float(np.sum(err**2))
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return {
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "r2": float(1 - sse / sst) if sst > 0 else np.nan,
    }


def moving_block_indices(n: int, block_length: int, rng: np.random.Generator) -> np.ndarray:
    n_blocks = int(np.ceil(n / block_length))
    starts = rng.integers(0, n - block_length + 1, size=n_blocks)
    idx = np.concatenate([np.arange(start, start + block_length) for start in starts])
    return idx[:n]


def main() -> None:
    pred = pd.read_csv(RESULTS_DIR / "lr_avg_h25_test_predictions.csv").sort_values("number")
    y = pred[TARGET].to_numpy(dtype=float)
    yhat = pred[PREDICTION].to_numpy(dtype=float)
    n = len(pred)

    rng = np.random.default_rng(RANDOM_SEED)
    boot_rows = []
    for _ in range(N_BOOTSTRAP):
        idx = moving_block_indices(n, BLOCK_LENGTH, rng)
        boot_rows.append(metrics(y[idx], yhat[idx]))

    boot = pd.DataFrame(boot_rows)
    point = metrics(y, yhat)
    rows = []
    for metric in ["rmse", "mae", "r2"]:
        rows.append(
            {
                "model": "LR",
                "target": TARGET,
                "metric": metric,
                "point_estimate": point[metric],
                "ci_lower_2_5": float(boot[metric].quantile(0.025)),
                "ci_upper_97_5": float(boot[metric].quantile(0.975)),
                "block_length": BLOCK_LENGTH,
                "n_bootstrap": N_BOOTSTRAP,
                "n_test": n,
            }
        )

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "bootstrap_ci_lr_avg_h25.csv", index=False)
    boot.to_csv(RESULTS_DIR / "bootstrap_ci_lr_avg_h25_draws.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
