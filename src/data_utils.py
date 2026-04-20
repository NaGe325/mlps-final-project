"""
Data loading and preparation utilities for the Michigan power outage project.
Shared across all three team members.

Usage:
    from src.data_utils import load_train, get_outage_df, get_weather_df
    ds = load_train()
    outage_df = get_outage_df(ds)   # (timestamp, county) wide frame
    weather_df = get_weather_df(ds) # tidy long frame
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple, List

import numpy as np
import pandas as pd
import xarray as xr

# Project paths (resolved relative to this file so it works from any cwd)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
FIG_DIR = PROJECT_ROOT / "figures"
RESULTS_DIR = PROJECT_ROOT / "results"

TRAIN_PATH = DATA_DIR / "train.nc"
TEST_24H_PATH = DATA_DIR / "test_24h_demo.nc"
TEST_48H_PATH = DATA_DIR / "test_48h_demo.nc"


# -----------------------------------------------------------------------------
# Loaders
# -----------------------------------------------------------------------------
def load_train() -> xr.Dataset:
    """Load the training NetCDF into memory."""
    ds = xr.open_dataset(TRAIN_PATH).load()
    return ds


def load_test_demo(horizon: int) -> xr.Dataset:
    """Load a test *demo* dataset. NOTE the 'out' values in these files are
    placeholder noise — they're only useful for format / structure."""
    if horizon == 24:
        return xr.open_dataset(TEST_24H_PATH).load()
    if horizon == 48:
        return xr.open_dataset(TEST_48H_PATH).load()
    raise ValueError("horizon must be 24 or 48")


# -----------------------------------------------------------------------------
# Convenience reshapers
# -----------------------------------------------------------------------------
def get_outage_df(ds: xr.Dataset) -> pd.DataFrame:
    """Return outage counts as a wide DataFrame: index = timestamp, columns = county (FIPS)."""
    da = ds["out"].transpose("timestamp", "location")
    df = pd.DataFrame(
        da.values,
        index=pd.to_datetime(da.timestamp.values),
        columns=da.location.values.astype(str),
    )
    df.index.name = "timestamp"
    df.columns.name = "county"
    return df


def get_tracked_df(ds: xr.Dataset) -> pd.DataFrame:
    """Return `tracked` (household proxy) as wide DataFrame."""
    da = ds["tracked"].transpose("timestamp", "location")
    df = pd.DataFrame(
        da.values,
        index=pd.to_datetime(da.timestamp.values),
        columns=da.location.values.astype(str),
    )
    df.index.name = "timestamp"
    df.columns.name = "county"
    return df


def county_household_size(ds: xr.Dataset) -> pd.Series:
    """Approximate number of households per county (use median of tracked over time)."""
    tracked = get_tracked_df(ds)
    hh = tracked.median(axis=0).rename("households")
    hh.index.name = "county"
    return hh


def get_weather_array(ds: xr.Dataset) -> Tuple[np.ndarray, List[str], List[str], pd.DatetimeIndex]:
    """Return weather as a numpy array of shape (time, county, feature) plus labels."""
    da = ds["weather"].transpose("timestamp", "location", "feature")
    arr = da.values  # (T, C, F)
    times = pd.to_datetime(da.timestamp.values)
    counties = da.location.values.astype(str).tolist()
    features = da.feature.values.astype(str).tolist()
    return arr, counties, features, times


# -----------------------------------------------------------------------------
# Validation splits
# -----------------------------------------------------------------------------
def temporal_split(ds: xr.Dataset, val_hours: int = 48) -> Tuple[xr.Dataset, xr.Dataset]:
    """Split the dataset chronologically.
    Training period = first N - val_hours timestamps.
    Validation period = last val_hours timestamps (mirrors the real test horizon).
    """
    n = ds.sizes["timestamp"]
    split = n - val_hours
    train = ds.isel(timestamp=slice(0, split))
    val = ds.isel(timestamp=slice(split, n))
    return train, val


def rolling_origin_splits(
    ds: xr.Dataset, horizon: int = 48, n_windows: int = 3, step: int = 24
) -> List[Tuple[xr.Dataset, xr.Dataset]]:
    """Generate `n_windows` rolling-origin splits ending at the last available
    timestamp. Each split uses the final `horizon` hours (ending at origin_end)
    as the validation set.

    Example: with horizon=48, n_windows=3, step=24 over 2161 hourly rows,
    origins (ends) are [2161, 2137, 2113].
    """
    n = ds.sizes["timestamp"]
    splits = []
    for w in range(n_windows):
        end = n - w * step
        start_val = end - horizon
        if start_val <= 0:
            break
        tr = ds.isel(timestamp=slice(0, start_val))
        val = ds.isel(timestamp=slice(start_val, end))
        splits.append((tr, val))
    return splits


# -----------------------------------------------------------------------------
# Evaluation
# -----------------------------------------------------------------------------
def rmse_per_county(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """y_true, y_pred shape (T, C). Returns RMSE of length C."""
    return np.sqrt(np.nanmean((y_true - y_pred) ** 2, axis=0))


def mean_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean RMSE across counties — matches the course's final metric."""
    return float(np.mean(rmse_per_county(y_true, y_pred)))


# -----------------------------------------------------------------------------
# Submission file helpers
# -----------------------------------------------------------------------------
def load_submission_template(horizon: int) -> pd.DataFrame:
    path = DATA_DIR / f"submission_template_{horizon}h.csv"
    return pd.read_csv(path)


def predictions_to_submission(
    preds: np.ndarray, horizon: int, counties: List[str], start_ts: pd.Timestamp
) -> pd.DataFrame:
    """Convert a (horizon, n_counties) prediction array into the submission CSV.

    preds[h, c] corresponds to county counties[c] at hour start_ts + (h+1)*1h,
    matching the course template (timestamps start at 01:00 on 6/30).
    """
    template = load_submission_template(horizon)
    template = template.copy()
    # Template timestamps are in M/D/YY H:MM format (e.g. "6/30/23 1:00")
    template["timestamp"] = pd.to_datetime(template["timestamp"], format="%m/%d/%y %H:%M")

    # Build long form from our array
    times = [start_ts + pd.Timedelta(hours=h + 1) for h in range(horizon)]
    long = []
    for h, t in enumerate(times):
        for c_idx, fips in enumerate(counties):
            long.append((t, fips, float(preds[h, c_idx])))
    pred_df = pd.DataFrame(long, columns=["timestamp", "location", "pred"])

    # Merge in same row order as template
    template["location"] = template["location"].astype(int)
    pred_df["location"] = pred_df["location"].astype(int)
    merged = template.drop(columns=["pred"]).merge(
        pred_df, on=["timestamp", "location"], how="left"
    )
    assert len(merged) == len(template), "row count changed after merge"
    assert merged["pred"].notna().all(), "some predictions are missing"
    return merged
