"""
Feature engineering for outage forecasting.

Design principle: ZERO data leakage.
For a prediction made at origin time t with horizon h (target = y_{t+h}):
  * All outage features come from times <= t.
  * All weather features come from times <= t.
  * Time features come from the TARGET time t+h (these are known calendar facts).
  * County static features are computed from the full training period once,
    but when we do rolling-origin validation, we will re-compute them on the
    current training split to avoid leakage across windows.

Test-time constraint: the course forbids using weather during the test period.
We honor this by only using weather up to time t (the last training timestamp).

Target: log1p(y_{t+h}). Predictions are inverse-transformed and clipped to >= 0.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import xarray as xr

from src.data_utils import get_outage_df, get_tracked_df, get_weather_array, county_household_size


# A compact subset of weather features chosen from EDA (top-20 by |corr|)
# plus a few physically meaningful dynamics (wind, precip).
WEATHER_FEATURES = [
    "cape", "pwat", "sh2", "gh_4", "sdlwrf", "refc", "lcc", "hail",
    "cnwat", "tcc", "lftx", "gust", "tp", "prate", "r", "max_10si",
    "t2m", "u10", "v10",
]

# Aggregations over the past K hours (at origin time t)
WEATHER_WINDOWS = [6, 24]  # hours

# Outage lag features (hours before origin time t)
OUTAGE_LAGS = [1, 2, 3, 6, 12, 24, 48, 72, 168]

# Rolling stats over the past K hours of outage
OUTAGE_ROLL_WINDOWS = [24, 72, 168]


# -----------------------------------------------------------------------------
# County static features
# -----------------------------------------------------------------------------
def compute_county_static(train_ds: xr.Dataset) -> pd.DataFrame:
    """County-level features that don't change over time.
    Computed from the training window only — NO leakage from val/test.
    """
    outage = get_outage_df(train_ds)
    households = county_household_size(train_ds)

    static = pd.DataFrame(index=outage.columns)
    static["households"] = households
    static["log_households"] = np.log1p(households)
    static["hist_mean_outage"] = outage.mean(axis=0)
    static["hist_max_outage"] = outage.max(axis=0)
    static["hist_nonzero_frac"] = (outage > 0).mean(axis=0)
    static["hist_p99_outage"] = outage.quantile(0.99, axis=0)
    # Log-transform heavy-tailed features
    static["log_hist_mean"] = np.log1p(static["hist_mean_outage"])
    static["log_hist_max"] = np.log1p(static["hist_max_outage"])
    static["log_hist_p99"] = np.log1p(static["hist_p99_outage"])
    static.index.name = "county"
    return static


# -----------------------------------------------------------------------------
# Outage lag/rolling features — computed up to (and including) origin time t
# -----------------------------------------------------------------------------
def compute_outage_lag_features(outage: pd.DataFrame) -> pd.DataFrame:
    """For each (county, time), compute lag and rolling statistics
    using ONLY past outage values. Returns long-form DataFrame keyed by
    (county, time)."""
    feats = {}
    for lag in OUTAGE_LAGS:
        feats[f"out_lag_{lag}"] = outage.shift(lag)
    for w in OUTAGE_ROLL_WINDOWS:
        # shift(1) ensures the rolling window excludes the current timestamp,
        # i.e. at time t we only use t-1, t-2, ..., t-w. No leakage.
        roll = outage.shift(1).rolling(w, min_periods=1)
        feats[f"out_roll{w}_mean"] = roll.mean()
        feats[f"out_roll{w}_max"] = roll.max()
        feats[f"out_roll{w}_std"] = roll.std().fillna(0)
    # Also log-versions of the most informative ones (lag 1, 24, rolling max)
    feats["out_lag_1_log"] = np.log1p(feats["out_lag_1"].clip(lower=0))
    feats["out_lag_24_log"] = np.log1p(feats["out_lag_24"].clip(lower=0))
    feats["out_roll24_max_log"] = np.log1p(feats["out_roll24_max"].clip(lower=0))
    feats["out_roll72_max_log"] = np.log1p(feats["out_roll72_max"].clip(lower=0))

    # Stack everything into long form: index = (time, county), columns = features
    pieces = []
    for name, df_feat in feats.items():
        stacked = df_feat.stack().rename(name)
        pieces.append(stacked)
    df = pd.concat(pieces, axis=1)
    df.index.names = ["timestamp", "county"]
    return df


# -----------------------------------------------------------------------------
# Weather features — current value at origin + rolling aggregates
# -----------------------------------------------------------------------------
def compute_weather_features(ds: xr.Dataset) -> pd.DataFrame:
    """Extract a curated weather feature subset and build rolling aggregates.
    All aggregates use past values only (shift(1).rolling(w))."""
    weather_arr, counties, features, times = get_weather_array(ds)
    # weather_arr shape: (T, C, F)
    T, C, F = weather_arr.shape

    # Select only the features we care about
    feat_idx = {f: features.index(f) for f in WEATHER_FEATURES if f in features}
    sel = np.stack([weather_arr[:, :, i] for i in feat_idx.values()], axis=-1)
    # sel shape: (T, C, len(WEATHER_FEATURES))

    pieces = []
    times_index = pd.DatetimeIndex(times)
    counties_index = pd.Index(counties, name="county")

    for f_name, f_pos in zip(feat_idx.keys(), range(sel.shape[-1])):
        vals = sel[:, :, f_pos]  # (T, C)
        df = pd.DataFrame(vals, index=times_index, columns=counties_index)
        # Current value at origin t (no shift — we know weather up to and
        # including t)
        pieces.append(df.stack().rename(f"wx_{f_name}"))
        # Rolling aggregates over past windows
        for w in WEATHER_WINDOWS:
            roll = df.shift(1).rolling(w, min_periods=1)
            pieces.append(roll.max().stack().rename(f"wx_{f_name}_max{w}"))
            pieces.append(roll.mean().stack().rename(f"wx_{f_name}_mean{w}"))

    df_all = pd.concat(pieces, axis=1)
    df_all.index.names = ["timestamp", "county"]
    return df_all


# -----------------------------------------------------------------------------
# Time features for TARGET time (these are known in advance)
# -----------------------------------------------------------------------------
def time_features_for(target_times: pd.DatetimeIndex) -> pd.DataFrame:
    df = pd.DataFrame(index=target_times)
    df["hour"] = target_times.hour
    df["dow"] = target_times.dayofweek
    df["hour_sin"] = np.sin(2 * np.pi * target_times.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * target_times.hour / 24)
    df["dow_sin"] = np.sin(2 * np.pi * target_times.dayofweek / 7)
    df["dow_cos"] = np.cos(2 * np.pi * target_times.dayofweek / 7)
    # Days since a reference date (captures seasonal trend)
    df["day_of_season"] = (target_times - pd.Timestamp("2023-04-01")).days
    return df


# -----------------------------------------------------------------------------
# Master builder — creates the training matrix for a supervised regression
# -----------------------------------------------------------------------------
@dataclass
class TrainingMatrix:
    X: pd.DataFrame
    y: np.ndarray
    meta: pd.DataFrame  # columns: origin_time, target_time, county, horizon

    def __len__(self):
        return len(self.y)


def build_training_matrix(
    ds: xr.Dataset,
    horizons: List[int],
    origin_stride: int = 1,
    min_origin: Optional[pd.Timestamp] = None,
    max_origin: Optional[pd.Timestamp] = None,
    county_static: Optional[pd.DataFrame] = None,
) -> TrainingMatrix:
    """Build a (X, y) training matrix for supervised regression.

    For each valid origin time t in the dataset and each horizon h,
    produce one row per county with:
      * all features known at time t
      * horizon h (as a feature, so one model serves all horizons)
      * target = outage[county, t+h]

    Args:
        ds: full xarray dataset (training-only, no leakage into val/test)
        horizons: list of horizons to generate (e.g. [1,2,...,48])
        origin_stride: subsample origin times to reduce dataset size
        min_origin, max_origin: optionally restrict the range of origin times
        county_static: if given, reused instead of recomputed
    """
    outage = get_outage_df(ds)

    # 1. Compute static county features
    if county_static is None:
        county_static = compute_county_static(ds)

    # 2. Compute outage lag features (panel form)
    print("  computing outage lag features...")
    outage_feat = compute_outage_lag_features(outage)

    # 3. Compute weather features (panel form)
    print("  computing weather features...")
    weather_feat = compute_weather_features(ds)

    # 4. Align origin times
    timestamps = outage.index
    max_h = max(horizons)
    # Earliest valid origin: max of required lag history and required future room
    first_valid = max(max(OUTAGE_LAGS), max(OUTAGE_ROLL_WINDOWS))  # e.g. 168
    last_valid = len(timestamps) - max_h - 1
    valid_origins = timestamps[first_valid:last_valid + 1][::origin_stride]

    if min_origin is not None:
        valid_origins = valid_origins[valid_origins >= min_origin]
    if max_origin is not None:
        valid_origins = valid_origins[valid_origins <= max_origin]

    print(f"  valid origins: {len(valid_origins)} × {len(horizons)} horizons × {len(outage.columns)} counties = "
          f"{len(valid_origins) * len(horizons) * len(outage.columns):,} rows")

    # 5. Assemble rows
    rows = []
    targets = []
    meta = []

    counties = outage.columns.tolist()
    n_counties = len(counties)

    # Panel features -- lookup becomes fast via .loc
    outage_feat_sorted = outage_feat.sort_index()
    weather_feat_sorted = weather_feat.sort_index()

    # For efficiency, precompute a numpy view keyed by (time, county)
    # --- Lag features ---
    lag_feat_names = outage_feat.columns.tolist()
    lag_3d = outage_feat.unstack("county").reindex(columns=pd.MultiIndex.from_product(
        [lag_feat_names, counties], names=["feat", "county"])).values
    # Wait, this is complex. Let's use a simpler approach: pivot to (time, county, feature)

    # Build (T, C, F_lag) numpy array
    def panel_to_3d(panel_long: pd.DataFrame, feat_names: List[str]) -> np.ndarray:
        """(time, county) multi-indexed DF -> (T, C, F) ndarray."""
        T_ = len(timestamps)
        C_ = len(counties)
        F_ = len(feat_names)
        arr = np.full((T_, C_, F_), np.nan, dtype=np.float32)
        # Map counties and times to indices
        time_idx = {t: i for i, t in enumerate(timestamps)}
        county_idx = {c: i for i, c in enumerate(counties)}
        for f_i, fname in enumerate(feat_names):
            col = panel_long[fname]
            # col.index is MultiIndex (time, county)
            t_arr = col.index.get_level_values("timestamp")
            c_arr = col.index.get_level_values("county")
            t_i = np.array([time_idx[t] for t in t_arr])
            c_i = np.array([county_idx[c] for c in c_arr])
            arr[t_i, c_i, f_i] = col.values
        return arr

    print("  packing lag features into 3D array...")
    lag_3d = panel_to_3d(outage_feat, lag_feat_names)
    print("  packing weather features into 3D array...")
    wx_feat_names = weather_feat.columns.tolist()
    wx_3d = panel_to_3d(weather_feat, wx_feat_names)

    # County static as (C, F_static) array
    static_feat_names = county_static.columns.tolist()
    static_2d = county_static.reindex(counties)[static_feat_names].values.astype(np.float32)

    # Time features for all possible target times — precompute for speed
    time_feat_names = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "day_of_season"]
    all_time_feats = time_features_for(timestamps)[time_feat_names].values.astype(np.float32)

    # 6. Construct feature matrix row by row — but do it vectorized across counties
    # For each (origin, horizon) pair we emit n_counties rows.
    origin_positions = np.array([timestamps.get_loc(t) for t in valid_origins])

    all_X_blocks = []
    all_y = []
    all_meta = []

    outage_vals = outage.values  # (T, C)

    for h in horizons:
        for idx, origin_pos in enumerate(origin_positions):
            target_pos = origin_pos + h
            # Per-county feature row
            # Lag features at origin
            lag_block = lag_3d[origin_pos]          # (C, F_lag)
            wx_block = wx_3d[origin_pos]            # (C, F_wx)
            static_block = static_2d                # (C, F_static)
            tgt_time_feats = all_time_feats[target_pos]  # (F_time,)
            tgt_time_block = np.broadcast_to(tgt_time_feats, (n_counties, len(tgt_time_feats)))
            horizon_block = np.full((n_counties, 1), h, dtype=np.float32)
            county_id_block = np.arange(n_counties, dtype=np.float32).reshape(-1, 1)

            x = np.concatenate(
                [lag_block, wx_block, static_block, tgt_time_block, horizon_block, county_id_block],
                axis=1,
            )
            y_target = outage_vals[target_pos]  # (C,)
            all_X_blocks.append(x)
            all_y.append(y_target)
            all_meta.append(
                pd.DataFrame({
                    "origin_time": [valid_origins[idx]] * n_counties,
                    "target_time": [timestamps[target_pos]] * n_counties,
                    "county": counties,
                    "horizon": h,
                })
            )

    X = np.concatenate(all_X_blocks, axis=0).astype(np.float32)
    y = np.concatenate(all_y, axis=0).astype(np.float32)

    col_names = (
        lag_feat_names + wx_feat_names + static_feat_names
        + time_feat_names + ["horizon", "county_id"]
    )
    X_df = pd.DataFrame(X, columns=col_names)

    meta_df = pd.concat(all_meta, ignore_index=True)

    # Drop any rows with NaN in lag features (shouldn't happen with first_valid = 168,
    # but be safe)
    n_nan = X_df.isna().any(axis=1).sum()
    if n_nan > 0:
        print(f"  dropping {n_nan} rows with NaN features")
        mask = ~X_df.isna().any(axis=1)
        X_df = X_df[mask].reset_index(drop=True)
        y = y[mask.values]
        meta_df = meta_df[mask.values].reset_index(drop=True)

    print(f"  final training matrix: {len(X_df):,} rows × {X_df.shape[1]} features")

    return TrainingMatrix(X=X_df, y=y, meta=meta_df)


# -----------------------------------------------------------------------------
# Inference-time feature builder — for a single origin time, build features
# for predicting all (county, horizon) pairs.
# -----------------------------------------------------------------------------
def build_inference_matrix(
    train_ds: xr.Dataset,
    origin_time: pd.Timestamp,
    horizons: List[int],
    county_static: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build feature matrix for predicting outages at origin_time + h for each
    county and each h in horizons.

    Returns (X_df, meta_df).
    """
    outage = get_outage_df(train_ds)
    counties = outage.columns.tolist()
    n_counties = len(counties)
    timestamps = outage.index

    if county_static is None:
        county_static = compute_county_static(train_ds)

    # Compute panel features
    outage_feat = compute_outage_lag_features(outage)
    weather_feat = compute_weather_features(train_ds)

    origin_pos = timestamps.get_loc(origin_time)

    # Pick the single row at origin
    lag_row = outage_feat.xs(origin_time, level="timestamp").reindex(counties)  # (C, F_lag)
    wx_row = weather_feat.xs(origin_time, level="timestamp").reindex(counties)  # (C, F_wx)

    static_feat_names = county_static.columns.tolist()
    static_2d = county_static.reindex(counties)[static_feat_names].values

    time_feat_names = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "day_of_season"]

    X_blocks = []
    meta_rows = []

    for h in horizons:
        target_time = origin_time + pd.Timedelta(hours=h)
        tgt_tf = time_features_for(pd.DatetimeIndex([target_time]))[time_feat_names].values[0]
        for c_i, fips in enumerate(counties):
            row_parts = [
                lag_row.iloc[c_i].values,
                wx_row.iloc[c_i].values,
                static_2d[c_i],
                tgt_tf,
                np.array([h, c_i], dtype=np.float32),
            ]
            row = np.concatenate(row_parts)
            X_blocks.append(row)
            meta_rows.append((origin_time, target_time, fips, h))

    X = np.stack(X_blocks, axis=0).astype(np.float32)
    col_names = (
        lag_row.columns.tolist() + wx_row.columns.tolist() + static_feat_names
        + time_feat_names + ["horizon", "county_id"]
    )
    X_df = pd.DataFrame(X, columns=col_names)
    meta_df = pd.DataFrame(meta_rows, columns=["origin_time", "target_time", "county", "horizon"])
    return X_df, meta_df
