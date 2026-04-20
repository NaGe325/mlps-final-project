"""
Exploratory Data Analysis — generates all figures used in the final report.
Each figure is saved as a PNG under figures/ and a brief caption is printed.
"""
import sys
sys.path.insert(0, '.')

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from src.data_utils import (
    load_train, get_outage_df, get_tracked_df, get_weather_array,
    county_household_size, FIG_DIR
)

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
})

FIG_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------
# Load once
# ---------------------------------------------------------
ds = load_train()
outage = get_outage_df(ds)        # (T, C) = (2161, 83)
tracked = get_tracked_df(ds)
households = county_household_size(ds)


# ---------------------------------------------------------
# Figure 1 — State-level aggregate outage over time
# ---------------------------------------------------------
state_total = outage.sum(axis=1)

fig, ax = plt.subplots(figsize=(10, 3.2))
ax.fill_between(state_total.index, state_total.values, color="#c41230", alpha=0.35, linewidth=0)
ax.plot(state_total.index, state_total.values, color="#c41230", linewidth=0.8)
ax.set_title("Michigan state-level hourly outages (Apr 1 – Jun 30, 2023)")
ax.set_ylabel("Total customers out")
ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
ax.grid(alpha=0.3)
plt.savefig(FIG_DIR / "fig1_state_timeseries.png")
plt.close()

# Identify the biggest event dates
topN = state_total.sort_values(ascending=False).head(10)
print("Biggest outage hours:")
print(topN.to_string())


# ---------------------------------------------------------
# Figure 2 — Distribution of outage values (log-scale histogram)
# ---------------------------------------------------------
vals = outage.values.ravel()
nonzero_vals = vals[vals > 0]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.2))

# Left panel: raw histogram on log y-axis
bins = np.linspace(0, 2000, 40)
ax1.hist(np.clip(vals, 0, 2000), bins=bins, color="#4a5899", alpha=0.8)
ax1.set_yscale("log")
ax1.set_xlabel("Outage count (clipped at 2000)")
ax1.set_ylabel("# of county-hours (log scale)")
ax1.set_title("Raw distribution: 70.5% zeros, long tail")

# Right panel: log1p-transformed values (non-zero)
ax2.hist(np.log1p(nonzero_vals), bins=40, color="#4a5899", alpha=0.8)
ax2.set_xlabel("log(1 + outages)")
ax2.set_ylabel("# of county-hours")
ax2.set_title("log1p(outages) for non-zero cells — much more symmetric")

plt.tight_layout()
plt.savefig(FIG_DIR / "fig2_outage_distribution.png")
plt.close()


# ---------------------------------------------------------
# Figure 3 — Outage patterns by hour-of-day and day-of-week
# ---------------------------------------------------------
df = outage.copy()
df["hour"] = df.index.hour
df["dow"] = df.index.dayofweek

hourly = df.groupby("hour").mean().mean(axis=1)           # avg across counties
dow = df.groupby("dow").mean().mean(axis=1)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.0))
ax1.bar(hourly.index, hourly.values, color="#2f7d4a", alpha=0.8)
ax1.set_xlabel("Hour of day")
ax1.set_ylabel("Mean outages per county")
ax1.set_title("Diurnal pattern — mild afternoon peak")
ax1.set_xticks(range(0, 24, 3))
ax1.grid(axis="y", alpha=0.3)

ax2.bar(dow.index, dow.values, color="#2f7d4a", alpha=0.8)
ax2.set_xticks(range(7))
ax2.set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
ax2.set_ylabel("Mean outages per county")
ax2.set_title("Day-of-week pattern")
ax2.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig3_seasonality.png")
plt.close()


# ---------------------------------------------------------
# Figure 4 — Top-10 counties time series (where the outages happen)
# ---------------------------------------------------------
top10_counties = outage.mean(axis=0).sort_values(ascending=False).head(10).index.tolist()

fig, ax = plt.subplots(figsize=(10, 3.5))
cmap = plt.cm.tab10
for i, fips in enumerate(top10_counties):
    ax.plot(outage.index, outage[fips].values, linewidth=0.7, alpha=0.7,
            color=cmap(i), label=fips)
ax.set_title("Hourly outages: Top-10 counties by mean outage")
ax.set_ylabel("Outage count")
ax.legend(ncol=5, fontsize=8, loc="upper left")
ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
ax.grid(alpha=0.3)
plt.savefig(FIG_DIR / "fig4_top_counties_timeseries.png")
plt.close()


# ---------------------------------------------------------
# Figure 5 — County activity heatmap: each row a county, x = time
# ---------------------------------------------------------
# Order counties by total outages (descending) so active ones at top
county_totals = outage.sum(axis=0).sort_values(ascending=False)
ordered = outage[county_totals.index.tolist()]

fig, ax = plt.subplots(figsize=(10, 6))
im = ax.imshow(
    np.log1p(ordered.T.values),
    aspect="auto", origin="upper", cmap="magma",
)
ax.set_yticks(np.arange(0, 83, 10))
ax.set_yticklabels([ordered.columns[i] for i in range(0, 83, 10)])
ax.set_ylabel("County FIPS (sorted by total outages, desc)")
# x ticks: mark every ~2 weeks
tick_idx = np.arange(0, len(ordered), 24*14)
ax.set_xticks(tick_idx)
ax.set_xticklabels([ordered.index[i].strftime("%b %d") for i in tick_idx])
ax.set_title("Outage activity heatmap — log(1+outages), 83 counties × 2161 hours")
cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
cbar.set_label("log(1 + outages)")
plt.savefig(FIG_DIR / "fig5_activity_heatmap.png")
plt.close()


# ---------------------------------------------------------
# Figure 6 — County size (households) vs. outage activity
# ---------------------------------------------------------
mean_outage = outage.mean(axis=0)   # mean hourly outage per county
peak_outage = outage.max(axis=0)

df_sz = pd.DataFrame({
    "households": households,
    "mean_outage": mean_outage,
    "peak_outage": peak_outage,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))

ax1.scatter(df_sz["households"], df_sz["mean_outage"],
            s=20, color="#1e4f8a", alpha=0.6)
ax1.set_xscale("log"); ax1.set_yscale("symlog")
ax1.set_xlabel("Households in county (log)")
ax1.set_ylabel("Mean hourly outages (symlog)")
ax1.set_title("Households vs. mean outage — roughly monotonic")
# Annotate top-3 biggest
for fips, row in df_sz.sort_values("households", ascending=False).head(3).iterrows():
    ax1.annotate(fips, (row["households"], row["mean_outage"]), fontsize=8)

ax2.scatter(df_sz["households"], df_sz["peak_outage"] / df_sz["households"],
            s=20, color="#a03000", alpha=0.6)
ax2.set_xscale("log")
ax2.set_xlabel("Households in county (log)")
ax2.set_ylabel("Peak outage / households")
ax2.set_title("Peak outage RATE — small counties can hit >50% affected")
ax2.axhline(0.2, color="gray", linestyle="--", alpha=0.5, label="20% threshold")
ax2.legend()

plt.tight_layout()
plt.savefig(FIG_DIR / "fig6_households_vs_outage.png")
plt.close()

# Print the stats we'll need for the report
print("\nHouseholds vs outage summary:")
print(df_sz.sort_values("peak_outage", ascending=False).head(10).to_string())


# ---------------------------------------------------------
# Figure 7 — Weather feature correlation with outage
# ---------------------------------------------------------
weather_arr, counties, features, times = get_weather_array(ds)
# Reshape to (T*C, F) and compute correlation with outage ravel
W = weather_arr.reshape(-1, weather_arr.shape[-1])  # (T*C, F)
# Align with outage: outage.values is (T,C), ravel gives (T*C) — but order is C-major vs F-major...
# outage.values has shape (T, C) with index=time, cols=county.
# .values.ravel() -> row-major -> time-major, county-minor. That's (T*C,) with t*C+c ordering.
# weather_arr has shape (T, C, F) -> (T, C, F).reshape(-1, F) also time-major -> same ordering. OK.
y = outage.values.ravel()
corr_with_outage = []
for f in range(W.shape[1]):
    col = W[:, f]
    if col.std() < 1e-9:
        corr_with_outage.append(np.nan)
    else:
        corr_with_outage.append(np.corrcoef(col, y)[0, 1])
corr_series = pd.Series(corr_with_outage, index=features).abs().sort_values(ascending=False)

top20 = corr_series.head(20)
print("\nTop-20 features by |corr| with outage:")
print(top20.to_string())

fig, ax = plt.subplots(figsize=(7, 5.5))
colors = ["#c41230" if corr_with_outage[features.index(f)] > 0 else "#1e4f8a" for f in top20.index]
ax.barh(top20.index[::-1], top20.values[::-1], color=colors[::-1])
ax.set_xlabel("|Pearson correlation| with outage")
ax.set_title("Top-20 weather features most correlated with outages\n(red = positive, blue = negative)")
ax.grid(axis="x", alpha=0.3)
plt.savefig(FIG_DIR / "fig7_weather_correlation.png")
plt.close()


# ---------------------------------------------------------
# Figure 8 — Weather vs outage overlay for the biggest feature
# ---------------------------------------------------------
# Use top-1 correlated feature and plot against state aggregate outage
top_feat = top20.index[0]
fidx = features.index(top_feat)
# Aggregate weather across counties (population-weighted by `households` is more honest)
hh_weights = households.loc[counties].values
hh_weights = hh_weights / hh_weights.sum()
weather_state = (weather_arr[:, :, fidx] * hh_weights[None, :]).sum(axis=1)

fig, ax1 = plt.subplots(figsize=(10, 3.5))
ax1.plot(outage.index, state_total.values, color="#c41230", linewidth=0.9, label="Total outages")
ax1.set_ylabel("Total outages", color="#c41230")
ax1.tick_params(axis="y", labelcolor="#c41230")
ax1.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))

ax2 = ax1.twinx()
ax2.plot(outage.index, weather_state, color="#1e4f8a", linewidth=0.7, alpha=0.8, label=f"{top_feat} (pop-weighted)")
ax2.set_ylabel(f"{top_feat} (weighted state avg)", color="#1e4f8a")
ax2.tick_params(axis="y", labelcolor="#1e4f8a")

ax1.set_title(f"State outages vs. highest-correlated feature: {top_feat}")
plt.savefig(FIG_DIR / "fig8_weather_outage_overlay.png")
plt.close()

print("\nAll 8 EDA figures saved to:", FIG_DIR)
for p in sorted(FIG_DIR.glob("*.png")):
    print("  -", p.name)
