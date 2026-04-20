"""
Baseline forecasting models for the Michigan outage project.

All baselines share the same signature:
    model.fit(train_ds)                 # train_ds is an xarray Dataset
    preds = model.predict(horizon)      # returns ndarray of shape (horizon, n_counties)

This lets us swap them in/out of the evaluation loop cleanly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import xarray as xr

from src.data_utils import get_outage_df


# -----------------------------------------------------------------------------
# Base class
# -----------------------------------------------------------------------------
class BaselineModel:
    name: str = "base"

    def fit(self, ds: xr.Dataset):
        self.train_outage = get_outage_df(ds)
        self.counties = self.train_outage.columns.tolist()
        self.last_timestamp = self.train_outage.index[-1]
        return self

    def predict(self, horizon: int) -> np.ndarray:
        raise NotImplementedError


# -----------------------------------------------------------------------------
# 1. Zero predictor
# -----------------------------------------------------------------------------
class ZeroBaseline(BaselineModel):
    """Always predict 0. Surprisingly competitive because 70% of cells are zero."""
    name = "zero"

    def predict(self, horizon: int) -> np.ndarray:
        return np.zeros((horizon, len(self.counties)))


# -----------------------------------------------------------------------------
# 2. Persistence (last value)
# -----------------------------------------------------------------------------
class PersistenceBaseline(BaselineModel):
    """y_{t+h} = y_t for all h. Predicts the last observed outage count and holds it flat."""
    name = "persistence"

    def predict(self, horizon: int) -> np.ndarray:
        last = self.train_outage.iloc[-1].values  # (n_counties,)
        return np.tile(last, (horizon, 1))


# -----------------------------------------------------------------------------
# 3. Seasonal naive (repeat-yesterday)
# -----------------------------------------------------------------------------
class SeasonalNaiveBaseline(BaselineModel):
    """y_{t+h} = y_{t+h-24}. Repeats the last 24h, then the 24h before, etc."""
    name = "seasonal_naive"

    def predict(self, horizon: int) -> np.ndarray:
        # The outage at test timestamp t+h should copy from timestamp t+h-24
        # Test starts at self.last_timestamp + 1h. So:
        #   h=1 → predicts for t+1 → copies from t+1-24 = t-23
        #   h=24 → copies from t (last training hour)
        #   h=25 → copies from t+1-24 = t-23 again (same 24h cycle)
        last_24 = self.train_outage.iloc[-24:].values  # shape (24, n_counties)
        preds = np.zeros((horizon, len(self.counties)))
        for h in range(horizon):
            preds[h] = last_24[h % 24]
        return preds


# -----------------------------------------------------------------------------
# 4. Hour-of-day mean per county
# -----------------------------------------------------------------------------
class HourOfDayMeanBaseline(BaselineModel):
    """Predict, for each (county, hour-of-day), the historical mean at that hour."""
    name = "hour_of_day_mean"

    def fit(self, ds: xr.Dataset):
        super().fit(ds)
        df = self.train_outage.copy()
        df["hour"] = df.index.hour
        # hourly mean: shape (24, n_counties)
        self.hourly_mean = df.groupby("hour").mean().values
        return self

    def predict(self, horizon: int) -> np.ndarray:
        preds = np.zeros((horizon, len(self.counties)))
        start_hour = (self.last_timestamp.hour + 1) % 24  # test starts at +1 hour
        for h in range(horizon):
            hod = (start_hour + h) % 24
            preds[h] = self.hourly_mean[hod]
        return preds


# -----------------------------------------------------------------------------
# 5. Recent rolling mean (last N hours, held flat)
# -----------------------------------------------------------------------------
class RollingMeanBaseline(BaselineModel):
    """y_{t+h} = mean of last `window` hours, for all h."""
    name = "rolling_mean_24h"

    def __init__(self, window: int = 24):
        self.window = window
        self.name = f"rolling_mean_{window}h"

    def predict(self, horizon: int) -> np.ndarray:
        recent = self.train_outage.iloc[-self.window:].mean(axis=0).values
        return np.tile(recent, (horizon, 1))


# -----------------------------------------------------------------------------
# 6. Exponential decay from last value toward historical mean
#    Motivated by: after 6/26 storm, outages decay back to baseline over a few days.
# -----------------------------------------------------------------------------
class ExponentialDecayBaseline(BaselineModel):
    """y_{t+h} = y_t * exp(-h/tau) + (1 - exp(-h/tau)) * historical_mean
    Captures the 'recovering from storm' dynamic we see in June."""

    def __init__(self, tau_hours: float = 24.0):
        self.tau = tau_hours
        self.name = f"exp_decay_tau{int(tau_hours)}h"

    def fit(self, ds: xr.Dataset):
        super().fit(ds)
        # Historical mean per county (excluding the "storm" period 6/25-6/29 to estimate baseline)
        df = self.train_outage
        mask = ~((df.index >= "2023-06-25") & (df.index < "2023-06-29"))
        self.hist_mean = df[mask].mean(axis=0).values  # (n_counties,)
        return self

    def predict(self, horizon: int) -> np.ndarray:
        last = self.train_outage.iloc[-1].values
        h = np.arange(1, horizon + 1).reshape(-1, 1)
        weight = np.exp(-h / self.tau)
        preds = weight * last + (1 - weight) * self.hist_mean
        return preds


# -----------------------------------------------------------------------------
# Registry for convenience
# -----------------------------------------------------------------------------
ALL_BASELINES = [
    ZeroBaseline(),
    PersistenceBaseline(),
    SeasonalNaiveBaseline(),
    HourOfDayMeanBaseline(),
    RollingMeanBaseline(window=24),
    RollingMeanBaseline(window=72),
    ExponentialDecayBaseline(tau_hours=24),
    ExponentialDecayBaseline(tau_hours=48),
]
