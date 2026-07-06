"""
Diebold-Mariano test for h=25 averaged target.

Compares LR against NAIVE_trailing_avg on the same test blocks.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
TARGET = "avg_gas_used_ratio_next_h25"
FORECAST_HORIZON = 25
NW_LAG = FORECAST_HORIZON - 1


def newey_west_long_run_variance(x: np.ndarray, max_lag: int) -> float:
    centered = x - np.mean(x)
    t = len(centered)
    gamma0 = float(np.dot(centered, centered) / t)
    lrv = gamma0
    for lag in range(1, max_lag + 1):
        cov = float(np.dot(centered[lag:], centered[:-lag]) / t)
        weight = 1 - lag / (max_lag + 1)
        lrv += 2 * weight * cov
    return lrv


def dm_test(loss_1: np.ndarray, loss_2: np.ndarray, h: int = 1, nw_lag: int = 0) -> dict[str, float]:
    d = loss_1 - loss_2
    t = len(d)
    mean_d = float(np.mean(d))
    lrv = newey_west_long_run_variance(d, nw_lag)
    dm = mean_d / np.sqrt(lrv / t)

    # Harvey-Leybourne-Newbold small-sample correction.
    correction = np.sqrt((t + 1 - 2 * h + h * (h - 1) / t) / t)
    dm_hln = float(dm * correction)
    p_value = float(2 * stats.t.sf(abs(dm_hln), df=t - 1))
    return {
        "n": t,
        "mean_loss_diff_lr_minus_naive": mean_d,
        "dm_stat": dm_hln,
        "p_value_two_sided": p_value,
        "nw_lag": nw_lag,
    }


def main() -> None:
    naive = pd.read_csv(RESULTS_DIR / "naive_avg_h25_test_predictions.csv")
    naive = naive[naive["model"].eq("NAIVE_trailing_avg")].copy()
    naive = naive.rename(columns={"prediction": "prediction_naive_trailing_avg"})
    lr = pd.read_csv(RESULTS_DIR / "lr_avg_h25_test_predictions.csv")

    merged = lr.merge(
        naive[["number", TARGET, "prediction_naive_trailing_avg"]],
        on=["number", TARGET],
        how="inner",
        validate="one_to_one",
    ).sort_values("number")
    if len(merged) != len(lr):
        raise ValueError(f"Prediction alignment mismatch: merged={len(merged)}, lr={len(lr)}")

    y = merged[TARGET].to_numpy(dtype=float)
    lr_loss = (y - merged["prediction_lr_avg_h25"].to_numpy(dtype=float)) ** 2
    naive_loss = (y - merged["prediction_naive_trailing_avg"].to_numpy(dtype=float)) ** 2

    # Positive statistic means LR loss > NAIVE loss; negative means LR is better.
    result = dm_test(lr_loss, naive_loss, h=FORECAST_HORIZON, nw_lag=NW_LAG)
    out = pd.DataFrame(
        [
            {
                "comparison": "LR_minus_NAIVE_trailing_avg",
                "target": TARGET,
                **result,
            }
        ]
    )
    out.to_csv(RESULTS_DIR / "dm_test_lr_vs_naive_trailing_avg_h25.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
