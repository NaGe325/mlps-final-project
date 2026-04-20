"""
Evaluate all baselines on rolling-origin validation windows,
then generate final test-period predictions for the best ones.
"""
import sys
sys.path.insert(0, '.')

from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt

from src.data_utils import (
    load_train, rolling_origin_splits, mean_rmse, rmse_per_county,
    get_outage_df, predictions_to_submission, RESULTS_DIR, FIG_DIR
)
from src.baselines import ALL_BASELINES

RESULTS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------
# Load data and set up validation windows
# ---------------------------------------------------------
ds = load_train()
outage = get_outage_df(ds)

# Rolling-origin design:
# - Window 1: val = last 48h = 6/28 01:00 -> 6/30 00:00  (post-storm, most similar to test)
# - Window 2: val = 6/26 01:00 -> 6/28 00:00              (INCLUDES the big storm)
# - Window 3: val = 6/24 01:00 -> 6/26 00:00              (pre-storm)
windows = rolling_origin_splits(ds, horizon=48, n_windows=3, step=48)

print("Rolling-origin validation windows:")
for i, (tr, val) in enumerate(windows):
    print(f"  Window {i+1}: train until {pd.Timestamp(tr.timestamp.values[-1])} "
          f"| val {pd.Timestamp(val.timestamp.values[0])} -> {pd.Timestamp(val.timestamp.values[-1])} "
          f"| val.size = {val.sizes['timestamp']}h")

# ---------------------------------------------------------
# Evaluate each baseline on each window, for 24h and 48h horizons
# ---------------------------------------------------------
records = []
per_county_records = []

for model in ALL_BASELINES:
    for w_idx, (tr, val) in enumerate(windows):
        model.fit(tr)
        y_true_48 = val["out"].transpose("timestamp", "location").values.astype(float)
        y_pred_48 = model.predict(48)

        # 24h slice from the same 48h val window
        y_true_24 = y_true_48[:24]
        y_pred_24 = y_pred_48[:24]

        rmse_24 = mean_rmse(y_true_24, y_pred_24)
        rmse_48 = mean_rmse(y_true_48, y_pred_48)

        records.append({
            "model": model.name,
            "window": w_idx + 1,
            "val_start": pd.Timestamp(val.timestamp.values[0]),
            "rmse_24h": rmse_24,
            "rmse_48h": rmse_48,
        })
        # Per-county RMSE for window 1 (the post-storm, test-like window)
        if w_idx == 0:
            pc = rmse_per_county(y_true_48, y_pred_48)
            for c_idx, fips in enumerate(tr["location"].values.astype(str)):
                per_county_records.append({
                    "model": model.name, "county": fips,
                    "rmse_48h_w1": pc[c_idx],
                })

df = pd.DataFrame(records)
print("\n" + "="*70)
print("BASELINE RESULTS — mean RMSE across 83 counties, per rolling-origin window")
print("="*70)

# Pivot: rows = model, cols = (window, horizon)
pivot_24 = df.pivot(index="model", columns="window", values="rmse_24h")
pivot_24.columns = [f"W{c}_24h" for c in pivot_24.columns]
pivot_48 = df.pivot(index="model", columns="window", values="rmse_48h")
pivot_48.columns = [f"W{c}_48h" for c in pivot_48.columns]

summary = pd.concat([pivot_24, pivot_48], axis=1)
summary["mean_24h"] = pivot_24.mean(axis=1)
summary["mean_48h"] = pivot_48.mean(axis=1)
# Order by best mean_48h
summary = summary.sort_values("mean_48h")
print(summary.round(2).to_string())

summary.to_csv(RESULTS_DIR / "baseline_summary.csv")
df.to_csv(RESULTS_DIR / "baseline_per_window.csv", index=False)

print(f"\nBest 24h baseline: {summary['mean_24h'].idxmin()} (mean RMSE = {summary['mean_24h'].min():.2f})")
print(f"Best 48h baseline: {summary['mean_48h'].idxmin()} (mean RMSE = {summary['mean_48h'].min():.2f})")

# ---------------------------------------------------------
# Visualize baseline comparison
# ---------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

x = np.arange(len(summary))
width = 0.25

for i, w_col in enumerate(["W1_24h", "W2_24h", "W3_24h"]):
    ax1.bar(x + (i - 1) * width, summary[w_col].values, width,
            label=f"Window {i+1}", alpha=0.85)
ax1.set_xticks(x)
ax1.set_xticklabels(summary.index, rotation=30, ha="right")
ax1.set_ylabel("Mean RMSE across counties")
ax1.set_title("24h forecast — baseline comparison")
ax1.legend(fontsize=8)
ax1.grid(axis="y", alpha=0.3)

for i, w_col in enumerate(["W1_48h", "W2_48h", "W3_48h"]):
    ax2.bar(x + (i - 1) * width, summary[w_col].values, width,
            label=f"Window {i+1}", alpha=0.85)
ax2.set_xticks(x)
ax2.set_xticklabels(summary.index, rotation=30, ha="right")
ax2.set_ylabel("Mean RMSE across counties")
ax2.set_title("48h forecast — baseline comparison")
ax2.legend(fontsize=8)
ax2.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig9_baseline_comparison.png")
plt.close()

# ---------------------------------------------------------
# Per-county RMSE for the best baseline (Window 1)
# ---------------------------------------------------------
pc_df = pd.DataFrame(per_county_records)
best_model = summary["mean_48h"].idxmin()
pc_best = pc_df[pc_df["model"] == best_model].sort_values("rmse_48h_w1", ascending=False)
print(f"\nPer-county 48h RMSE for best baseline ({best_model}), Window 1:")
print("Worst 10 counties (biggest errors):")
print(pc_best.head(10).to_string(index=False))
print("\nBest 10 counties (smallest errors):")
print(pc_best.tail(10).to_string(index=False))

pc_df.to_csv(RESULTS_DIR / "baseline_per_county.csv", index=False)

# ---------------------------------------------------------
# Generate ACTUAL test predictions from the best baseline(s)
# These are submission-ready CSVs in case the main model fails.
# ---------------------------------------------------------
print("\n" + "="*70)
print("GENERATING TEST PREDICTIONS (trained on full 2161h)")
print("="*70)

test_start = pd.Timestamp("2023-06-30 00:00")  # last training timestamp
counties = outage.columns.tolist()

for model in ALL_BASELINES:
    model.fit(ds)
    pred_24 = model.predict(24)
    pred_48 = model.predict(48)

    sub_24 = predictions_to_submission(pred_24, 24, counties, test_start)
    sub_48 = predictions_to_submission(pred_48, 48, counties, test_start)

    sub_24.to_csv(RESULTS_DIR / f"sub_{model.name}_24h.csv", index=False)
    sub_48.to_csv(RESULTS_DIR / f"sub_{model.name}_48h.csv", index=False)
    print(f"  saved: sub_{model.name}_24h.csv + sub_{model.name}_48h.csv")

print(f"\nAll results written to {RESULTS_DIR}")
