"""
data_preparation.py
-------------------
Pre-processes and integrates COVID-19 case data with Google Mobility indices.
Produces a unified, analysis-ready dataset with engineered temporal and
mobility-based features at the national (India) level.

Outputs:
  data/processed_national.csv   -- merged and feature-engineered national dataset
  data/processed_states.csv     -- merged state-level dataset with features

Feature Engineering:
  - Rolling means (7-day, 14-day) of daily confirmed cases
  - Lag features (t-1 through t-14)
  - Log-transformed daily cases
  - Day-of-week and month indicators
  - Mobility category rolling averages
  - Case growth rate
"""

import pandas as pd
import numpy as np
import os
import sys

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


def load_national_data():
    """Load and validate national COVID-19 time series."""
    path = os.path.join(DATA_DIR, "covid_india_national.csv")
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    assert df["date"].is_monotonic_increasing, "Dates must be sorted ascending."
    assert df["daily_confirmed"].min() >= 0, "Negative case counts detected."
    print(f"[National] Loaded {len(df)} records: {df['date'].min().date()} to {df['date'].max().date()}")
    return df


def load_mobility_data():
    """Load and validate Google Mobility indices."""
    path = os.path.join(DATA_DIR, "mobility_india.csv")
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    mobility_cols = [c for c in df.columns if c != "date"]
    print(f"[Mobility] Loaded {len(df)} records, categories: {mobility_cols}")
    return df, mobility_cols


def load_state_data():
    """Load state-level COVID-19 data."""
    path = os.path.join(DATA_DIR, "covid_india_states.csv")
    df = pd.read_csv(path, parse_dates=["date"])
    print(f"[States] Loaded {len(df)} records across {df['state'].nunique()} states")
    return df


def engineer_features(df, mobility_cols=None):
    """
    Create temporal, lag, and derived features for forecasting.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'date' and 'daily_confirmed' columns.
    mobility_cols : list or None
        If provided, rolling averages of mobility columns are computed.

    Returns
    -------
    pd.DataFrame with additional feature columns.
    """
    df = df.copy()

    # Log-transformed cases (add 1 to handle zeros)
    df["log_daily"] = np.log1p(df["daily_confirmed"])

    # Rolling statistics
    for window in [7, 14]:
        df[f"rolling_mean_{window}d"] = (
            df["daily_confirmed"].rolling(window, min_periods=1).mean()
        )
        df[f"rolling_std_{window}d"] = (
            df["daily_confirmed"].rolling(window, min_periods=1).std().fillna(0)
        )

    # Lag features
    for lag in [1, 3, 7, 14]:
        df[f"lag_{lag}d"] = df["daily_confirmed"].shift(lag)

    # Growth rate (7-day smoothed)
    smoothed = df["daily_confirmed"].rolling(7, min_periods=1).mean()
    df["growth_rate_7d"] = smoothed.pct_change(periods=7).replace(
        [np.inf, -np.inf], np.nan
    )

    # Calendar features
    df["day_of_week"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Days since pandemic start
    df["days_since_start"] = (df["date"] - df["date"].min()).dt.days

    # Mobility rolling averages (7-day)
    if mobility_cols:
        for col in mobility_cols:
            df[f"{col}_7d_avg"] = df[col].rolling(7, min_periods=1).mean()

    return df


def prepare_national_dataset():
    """Full pipeline: load, merge, engineer, save national dataset."""
    national = load_national_data()
    mobility, mob_cols = load_mobility_data()

    # Merge on date
    merged = national.merge(mobility, on="date", how="left")
    print(f"[Merge] {len(merged)} records after join (mobility coverage: "
          f"{merged[mob_cols[0]].notna().sum()}/{len(merged)})")

    # Engineer features
    processed = engineer_features(merged, mobility_cols=mob_cols)

    # Drop rows with NaN from lagging (first 14 days)
    processed = processed.dropna().reset_index(drop=True)

    out_path = os.path.join(DATA_DIR, "processed_national.csv")
    processed.to_csv(out_path, index=False)
    print(f"[Output] Saved {len(processed)} records to {out_path}")
    print(f"[Features] {len(processed.columns)} columns: {list(processed.columns)}")
    return processed


def prepare_state_dataset():
    """Feature-engineer state-level data (without mobility, for spatial analysis)."""
    states = load_state_data()
    all_states = []
    for state, grp in states.groupby("state"):
        grp = grp.sort_values("date").reset_index(drop=True)
        grp = engineer_features(grp)
        grp = grp.dropna().reset_index(drop=True)
        all_states.append(grp)

    result = pd.concat(all_states, ignore_index=True)
    out_path = os.path.join(DATA_DIR, "processed_states.csv")
    result.to_csv(out_path, index=False)
    print(f"[States Output] Saved {len(result)} records to {out_path}")
    return result


if __name__ == "__main__":
    print("=" * 60)
    print("DATA PREPARATION PIPELINE")
    print("=" * 60)
    prepare_national_dataset()
    print()
    prepare_state_dataset()
    print("\nData preparation complete.")
