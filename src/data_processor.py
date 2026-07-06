"""
Feature engineering for the Ethereum congestion-risk project.

This implements outline.md section 2 only. It builds block-level features
observed at block t and future labels gas_used_ratio(t+h).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "blocks_202108_202110.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed_v1_1"

HORIZONS = (1, 25, 300)
FEATURE_COLUMNS_PRIMARY = [
    "transaction_count_t",
    "gas_used_ratio_t",
    "avg_gas_per_tx_t",
    "gas_limit_t",
    "base_fee_gwei_t",
    "difficulty_norm_t",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "ma_gas_used_10",
    "ma_base_fee_10",
    "std_gas_used_5",
]
FEATURE_COLUMNS_ROBUST = [
    col for col in FEATURE_COLUMNS_PRIMARY if col != "difficulty_norm_t"
]
ID_COLUMNS = [
    "number",
    "timestamp",
    "datetime",
    "day",
    "hash",
    "miner",
]
RAW_AUDIT_COLUMNS = [
    "gas_used",
    "gas_limit",
    "transaction_count",
    "base_fee_per_gas",
    "difficulty",
]
INSTANT_LABEL_COLUMNS = [f"next_gas_used_ratio_h{h}" for h in HORIZONS]
AVG_LABEL_COLUMNS = [f"avg_gas_used_ratio_next_h{h}" for h in HORIZONS]
AVG_BASE_FEE_LABEL_COLUMNS = [f"avg_base_fee_gwei_next_h{h}" for h in HORIZONS]
LABEL_COLUMNS = INSTANT_LABEL_COLUMNS + AVG_LABEL_COLUMNS + AVG_BASE_FEE_LABEL_COLUMNS
LABEL_BLOCK_COLUMNS = [f"label_block_number_h{h}" for h in HORIZONS]


def split_name(day: str) -> str:
    if "2021-08-06" <= day <= "2021-09-30":
        return "train"
    if "2021-10-01" <= day <= "2021-10-31":
        return "test"
    return "outside"


def load_blocks(input_csv: Path) -> pd.DataFrame:
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    df = pd.read_csv(input_csv)
    required = {
        "number",
        "hash",
        "timestamp",
        "miner",
        "difficulty",
        "gas_limit",
        "gas_used",
        "transaction_count",
        "base_fee_per_gas",
        "day",
    }
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["day"] = pd.to_datetime(df["day"]).dt.date.astype(str)
    df = df[df["base_fee_per_gas"].notna()].copy()
    df = df[
        (df["gas_limit"] > 0)
        & (df["gas_used"] >= 0)
        & (df["gas_used"] <= df["gas_limit"])
        & (df["base_fee_per_gas"] >= 0)
        & (df["transaction_count"].fillna(0) >= 0)
    ].copy()
    df["transaction_count"] = df["transaction_count"].fillna(0)
    df = df.drop_duplicates(subset=["number"]).sort_values("number").reset_index(drop=True)

    # Restrict to the post-EIP-1559 main window specified in outline.md.
    df = df[(df["day"] >= "2021-08-06") & (df["day"] <= "2021-10-31")].copy()
    df = df.sort_values("number").reset_index(drop=True)
    missing_block_count = int((df["number"].diff().dropna() != 1).sum())
    if missing_block_count:
        raise ValueError(f"Detected {missing_block_count} non-consecutive block gaps")

    df["datetime"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    hour = df["datetime"].dt.hour
    dow = df["datetime"].dt.dayofweek

    df["transaction_count_t"] = df["transaction_count"].astype(float)
    df["gas_used_ratio_t"] = df["gas_used"] / df["gas_limit"]
    df["avg_gas_per_tx_t"] = np.where(
        df["transaction_count_t"] > 0,
        df["gas_used"] / df["transaction_count_t"],
        0.0,
    )
    df["gas_limit_t"] = df["gas_limit"].astype(float)
    df["base_fee_gwei_t"] = df["base_fee_per_gas"] / 1e9
    df["difficulty_norm_t"] = df["difficulty"] / 1e12
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    df["is_weekend"] = dow.isin([5, 6]).astype(int)

    df["ma_gas_used_10"] = df["gas_used"].rolling(10, min_periods=1).mean()
    df["ma_base_fee_10"] = df["base_fee_gwei_t"].rolling(10, min_periods=1).mean()
    df["std_gas_used_5"] = df["gas_used"].rolling(5, min_periods=1).std().fillna(0.0)
    df["trailing_avg_gas_used_ratio_25"] = (
        df["gas_used_ratio_t"].rolling(25, min_periods=25).mean()
    )

    df["split"] = df["day"].map(split_name)

    for h in HORIZONS:
        label_col = f"next_gas_used_ratio_h{h}"
        avg_label_col = f"avg_gas_used_ratio_next_h{h}"
        avg_base_fee_col = f"avg_base_fee_gwei_next_h{h}"
        label_block_col = f"label_block_number_h{h}"
        label_day_col = f"label_day_h{h}"

        df[label_col] = df["gas_used_ratio_t"].shift(-h)
        df[avg_label_col] = (
            df["gas_used_ratio_t"].shift(-1).rolling(h, min_periods=h).mean().shift(-(h - 1))
        )
        df[avg_base_fee_col] = (
            df["base_fee_gwei_t"].shift(-1).rolling(h, min_periods=h).mean().shift(-(h - 1))
        )
        df[label_block_col] = df["number"].shift(-h)
        df[label_day_col] = df["day"].shift(-h)

        label_split = df[label_day_col].map(lambda value: split_name(value) if pd.notna(value) else "outside")
        invalid_label = df["split"].ne(label_split) | df[label_block_col].isna()
        df.loc[invalid_label, label_col] = np.nan
        df.loc[invalid_label, avg_label_col] = np.nan
        df.loc[invalid_label, avg_base_fee_col] = np.nan
        df.loc[invalid_label, label_block_col] = pd.NA

    for col in LABEL_BLOCK_COLUMNS:
        df[col] = df[col].astype("Int64")

    output_cols = (
        ID_COLUMNS
        + RAW_AUDIT_COLUMNS
        + ["split"]
        + FEATURE_COLUMNS_PRIMARY
        + ["trailing_avg_gas_used_ratio_25"]
        + LABEL_COLUMNS
        + LABEL_BLOCK_COLUMNS
    )
    return df[output_cols].reset_index(drop=True)


def split_a(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = df[(df["day"] >= "2021-08-06") & (df["day"] <= "2021-09-30")].copy()
    test = df[(df["day"] >= "2021-10-01") & (df["day"] <= "2021-10-31")].copy()
    if not train.empty and not test.empty and train["number"].max() >= test["number"].min():
        raise AssertionError("Split A is not strictly time ordered")
    overlap = set(train["number"]).intersection(set(test["number"]))
    if overlap:
        raise AssertionError(f"Train/test overlap detected: {len(overlap)} block numbers")
    return train, test


def write_outputs(df: pd.DataFrame, output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    output_dir.mkdir(parents=True, exist_ok=True)
    train, test = split_a(df)

    df.to_csv(output_dir / "full_features.csv", index=False)
    train.to_csv(output_dir / "train.csv", index=False)
    test.to_csv(output_dir / "test.csv", index=False)
    pd.Series(FEATURE_COLUMNS_PRIMARY, name="feature").to_csv(
        output_dir / "feature_columns_primary.csv", index=False
    )
    pd.Series(FEATURE_COLUMNS_ROBUST, name="feature").to_csv(
        output_dir / "feature_columns_robust.csv", index=False
    )

    try:
        df.to_parquet(output_dir / "full_features.parquet", index=False)
        train.to_parquet(output_dir / "train.parquet", index=False)
        test.to_parquet(output_dir / "test.parquet", index=False)
    except Exception as exc:  # pragma: no cover - depends on optional parquet engine
        print(f"Parquet export skipped: {exc}")

    return train, test


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    raw = load_blocks(args.input)
    features = build_features(raw)
    train, test = write_outputs(features, args.output_dir)

    print("Feature engineering complete")
    print(f"Input: {args.input.as_posix().encode('ascii', 'backslashreplace').decode('ascii')}")
    print(f"Output: {args.output_dir.as_posix().encode('ascii', 'backslashreplace').decode('ascii')}")
    print(f"Full rows: {len(features):,}")
    print(
        f"Train rows: {len(train):,}, dates: {train['day'].min()} to {train['day'].max()}, "
        f"blocks: {train['number'].min()} to {train['number'].max()}"
    )
    print(
        f"Test rows: {len(test):,}, dates: {test['day'].min()} to {test['day'].max()}, "
        f"blocks: {test['number'].min()} to {test['number'].max()}"
    )
    print(f"Primary feature count: {len(FEATURE_COLUMNS_PRIMARY)}")
    print(f"Robust feature count: {len(FEATURE_COLUMNS_ROBUST)}")
    print(f"Labels: {', '.join(LABEL_COLUMNS)}")


if __name__ == "__main__":
    main()
