"""
Policy analysis: optimal allocation of 5 portable generators across 83 Michigan counties.

Implements 5 allocation strategies under 4 objective functions, plus sensitivity
analysis on N_generators and per-generator capacity K.

Reads LGB predictions from results/lgb_preds_48h.npy (falls back to exp_decay baseline).
Outputs:
    results/decision.txt               — final 5-county FIPS vector
    results/policy_strategies.csv       — strategy comparison table
    results/policy_sensitivity_n.csv    — sensitivity to N_generators
    results/policy_sensitivity_capacity.csv — sensitivity to capacity K
    figures/fig12_policy_comparison.png — strategy comparison + marginal benefit curves
"""
import sys
sys.path.insert(0, '.')

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.data_utils import RESULTS_DIR, FIG_DIR

N_GENERATORS = 5
CAPACITY_K = 1000
HORIZON_T = 48


def load_predictions():
    """Load (48, 83) prediction matrix and county FIPS list."""
    lgb_path = RESULTS_DIR / "lgb_preds_48h.npy"
    county_path = RESULTS_DIR / "county_order.csv"

    if lgb_path.exists():
        preds = np.load(lgb_path)
        source = "LightGBM"
    else:
        baseline_path = RESULTS_DIR / "sub_exp_decay_tau24h_48h.csv"
        if not baseline_path.exists():
            raise FileNotFoundError("No prediction file found. Run train_lgb.py or run_baselines.py first.")
        df = pd.read_csv(baseline_path)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        counties_sorted = sorted(df["location"].unique())
        times_sorted = sorted(df["timestamp"].unique())
        preds = np.zeros((len(times_sorted), len(counties_sorted)))
        for _, row in df.iterrows():
            t_idx = times_sorted.index(row["timestamp"])
            c_idx = counties_sorted.index(row["location"])
            preds[t_idx, c_idx] = row["pred"]
        pd.Series(counties_sorted).to_csv(county_path, index=False, header=False)
        source = "exp_decay_tau24h (baseline fallback)"

    counties = pd.read_csv(county_path, header=None)[0].astype(str).tolist()
    assert preds.shape == (HORIZON_T, len(counties)), \
        f"Shape mismatch: preds {preds.shape} vs counties {len(counties)}"
    preds = np.clip(preds, 0, None)
    print(f"Loaded predictions from {source}: shape {preds.shape}")
    return preds, counties


# ---------------------------------------------------------------------------
# Objective functions
# ---------------------------------------------------------------------------
def obj_customer_hours(preds, allocation, K):
    """(a) Total customer-hours served: sum_{c,t} min(y_{c,t}, n_c * K)."""
    served = 0.0
    for c, n_c in allocation.items():
        if n_c == 0:
            continue
        served += np.sum(np.minimum(preds[:, c], n_c * K))
    return served


def obj_peak_capped(preds, allocation, K):
    """(b) Sum of peak outages capped by capacity."""
    served = 0.0
    for c, n_c in allocation.items():
        if n_c == 0:
            continue
        served += min(np.max(preds[:, c]), n_c * K)
    return served


def obj_coverage_rate(preds, allocation, K, households):
    """(c) Sum of coverage rates weighted by proportion of county served."""
    rate = 0.0
    for c, n_c in allocation.items():
        if n_c == 0:
            continue
        total_outage = np.sum(preds[:, c])
        hh = households[c] if households[c] > 0 else 1
        rate += min(total_outage, n_c * K * HORIZON_T) / hh
    return rate


# ---------------------------------------------------------------------------
# Strategy implementations
# ---------------------------------------------------------------------------
def strategy_top5_total(preds, counties, N, K):
    """A: Assign 1 generator each to top-5 counties by total outage."""
    total = preds.sum(axis=0)
    top_idx = np.argsort(-total)[:N]
    alloc = {i: 0 for i in range(len(counties))}
    for i in top_idx:
        alloc[i] = 1
    return alloc, [counties[i] for i in top_idx]


def strategy_top5_peak(preds, counties, N, K):
    """B: Assign 1 generator each to top-5 counties by peak outage."""
    peak = preds.max(axis=0)
    top_idx = np.argsort(-peak)[:N]
    alloc = {i: 0 for i in range(len(counties))}
    for i in top_idx:
        alloc[i] = 1
    return alloc, [counties[i] for i in top_idx]


def strategy_coverage(preds, counties, N, K, households):
    """C: Assign 1 generator each to top-5 counties by coverage ratio
    (total outage / households), favoring small underserved counties."""
    total = preds.sum(axis=0)
    ratio = np.array([total[i] / max(households[i], 1) for i in range(len(counties))])
    top_idx = np.argsort(-ratio)[:N]
    alloc = {i: 0 for i in range(len(counties))}
    for i in top_idx:
        alloc[i] = 1
    return alloc, [counties[i] for i in top_idx]


def strategy_greedy(preds, counties, N, K):
    """D: Greedy marginal customer-hours. Submodular → (1-1/e) approximation.
    At each step, allocate the next generator to the county with the highest
    marginal gain in customer-hours served."""
    n_counties = len(counties)
    alloc = {i: 0 for i in range(n_counties)}
    selected = []

    for _ in range(N):
        best_gain, best_c = -1, -1
        for c in range(n_counties):
            current_served = np.sum(np.minimum(preds[:, c], alloc[c] * K))
            new_served = np.sum(np.minimum(preds[:, c], (alloc[c] + 1) * K))
            gain = new_served - current_served
            if gain > best_gain:
                best_gain = gain
                best_c = c
        alloc[best_c] += 1
        selected.append(counties[best_c])

    return alloc, selected


def strategy_risk_aware(preds, counties, N, K):
    """E: Risk-aware greedy — use (mean + 1.5*std) across time as the effective
    demand, then run greedy on the inflated predictions. This over-allocates
    to high-variance counties."""
    mean_pred = preds.mean(axis=0)
    std_pred = preds.std(axis=0)
    inflated = np.clip(mean_pred + 1.5 * std_pred, 0, None)
    risk_preds = np.tile(inflated, (HORIZON_T, 1))

    n_counties = len(counties)
    alloc = {i: 0 for i in range(n_counties)}
    selected = []

    for _ in range(N):
        best_gain, best_c = -1, -1
        for c in range(n_counties):
            current = np.sum(np.minimum(preds[:, c], alloc[c] * K))
            new = np.sum(np.minimum(preds[:, c], (alloc[c] + 1) * K))
            risk_bonus = (std_pred[c] / max(mean_pred[c], 1)) * 0.1 * (new - current)
            gain = (new - current) + risk_bonus
            if gain > best_gain:
                best_gain = gain
                best_c = c
        alloc[best_c] += 1
        selected.append(counties[best_c])

    return alloc, selected


# ---------------------------------------------------------------------------
# Sensitivity analysis
# ---------------------------------------------------------------------------
def sensitivity_n_generators(preds, counties, K, max_n=15):
    """How does greedy customer-hours change as we vary N from 1..max_n?"""
    rows = []
    n_counties = len(counties)
    alloc = {i: 0 for i in range(n_counties)}

    for n in range(1, max_n + 1):
        best_gain, best_c = -1, -1
        for c in range(n_counties):
            current = np.sum(np.minimum(preds[:, c], alloc[c] * K))
            new = np.sum(np.minimum(preds[:, c], (alloc[c] + 1) * K))
            gain = new - current
            if gain > best_gain:
                best_gain = gain
                best_c = c
        alloc[best_c] += 1
        total_served = obj_customer_hours(preds, alloc, K)
        rows.append({
            "n_generators": n,
            "county_added": counties[best_c],
            "marginal_gain": best_gain,
            "total_customer_hours": total_served,
        })
    return pd.DataFrame(rows)


def sensitivity_capacity(preds, counties, N, capacities=None):
    """How does greedy allocation change across different K values?"""
    if capacities is None:
        capacities = [250, 500, 750, 1000, 1500, 2000, 3000, 5000]
    rows = []
    for K in capacities:
        alloc, selected = strategy_greedy(preds, counties, N, K)
        ch = obj_customer_hours(preds, alloc, K)
        unique_counties = len(set(selected))
        rows.append({
            "capacity_K": K,
            "customer_hours": ch,
            "unique_counties": unique_counties,
            "selected_fips": selected,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
def plot_policy_comparison(strategies_df, sensitivity_df, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Left: strategy comparison bar chart
    ax = axes[0]
    colors = ["#2f7d4a", "#1e4f8a", "#c41230", "#e8a317", "#7b2d8e"]
    labels = strategies_df["strategy"].tolist()
    ch = strategies_df["customer_hours"].values
    bars = ax.barh(range(len(labels)), ch, color=colors[:len(labels)])
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Customer-hours served", fontsize=10)
    ax.set_title("Strategy Comparison (customer-hours objective)", fontsize=11)
    ax.grid(axis="x", alpha=0.3)
    for bar, val in zip(bars, ch):
        ax.text(bar.get_width() + max(ch) * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:,.0f}", va="center", fontsize=8)
    ax.invert_yaxis()

    # Right: marginal benefit curve
    ax = axes[1]
    n_vals = sensitivity_df["n_generators"].values
    marginal = sensitivity_df["marginal_gain"].values
    total = sensitivity_df["total_customer_hours"].values

    ax.bar(n_vals, marginal, color="#2f7d4a", alpha=0.7, label="Marginal gain")
    ax2 = ax.twinx()
    ax2.plot(n_vals, total, "o-", color="#c41230", linewidth=2, markersize=5, label="Cumulative")
    ax.set_xlabel("Generator #", fontsize=10)
    ax.set_ylabel("Marginal customer-hours", fontsize=10, color="#2f7d4a")
    ax2.set_ylabel("Total customer-hours", fontsize=10, color="#c41230")
    ax.set_title("Diminishing Marginal Returns", fontsize=11)
    ax.set_xticks(n_vals)
    ax.grid(axis="y", alpha=0.3)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper left")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  saved {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    preds, counties = load_predictions()
    n_counties = len(counties)

    # Approximate households per county from training data (use median tracked)
    # If we can load it, great; otherwise use total outage as a rough proxy
    hh_path = RESULTS_DIR / "county_households.csv"
    if hh_path.exists():
        hh_df = pd.read_csv(hh_path)
        households = {i: hh_df.iloc[i, 1] for i in range(n_counties)}
    else:
        try:
            from src.data_utils import load_train, county_household_size
            ds = load_train()
            hh = county_household_size(ds)
            hh.to_csv(hh_path)
            households = {}
            for i, c in enumerate(counties):
                if c in hh.index or int(c) in hh.index:
                    key = c if c in hh.index else int(c)
                    households[i] = float(hh[key])
                else:
                    households[i] = 1.0
        except Exception:
            total_out = preds.sum(axis=0)
            households = {i: max(total_out[i] * 10, 1) for i in range(n_counties)}

    print(f"\nRunning 5 allocation strategies with N={N_GENERATORS}, K={CAPACITY_K}\n")

    # --- Run all 5 strategies ---
    alloc_a, sel_a = strategy_top5_total(preds, counties, N_GENERATORS, CAPACITY_K)
    alloc_b, sel_b = strategy_top5_peak(preds, counties, N_GENERATORS, CAPACITY_K)
    alloc_c, sel_c = strategy_coverage(preds, counties, N_GENERATORS, CAPACITY_K, households)
    alloc_d, sel_d = strategy_greedy(preds, counties, N_GENERATORS, CAPACITY_K)
    alloc_e, sel_e = strategy_risk_aware(preds, counties, N_GENERATORS, CAPACITY_K)

    strategies = [
        ("A: Top-5 total outage", alloc_a, sel_a),
        ("B: Top-5 peak outage", alloc_b, sel_b),
        ("C: Coverage rate", alloc_c, sel_c),
        ("D: Greedy marginal", alloc_d, sel_d),
        ("E: Risk-aware greedy", alloc_e, sel_e),
    ]

    rows = []
    for name, alloc, selected in strategies:
        ch = obj_customer_hours(preds, alloc, CAPACITY_K)
        pc = obj_peak_capped(preds, alloc, CAPACITY_K)
        cr = obj_coverage_rate(preds, alloc, CAPACITY_K, households)
        unique = sorted(set(selected))
        rows.append({
            "strategy": name,
            "selected_fips": unique,
            "customer_hours": ch,
            "peak_capped": pc,
            "coverage_rate": cr,
        })
        print(f"  {name:30s}  CH={ch:>10,.0f}  Peak={pc:>8,.0f}  "
              f"Coverage={cr:.4f}  FIPS={unique}")

    strat_df = pd.DataFrame(rows)
    strat_df.to_csv(RESULTS_DIR / "policy_strategies.csv", index=False)
    print(f"\n  saved policy_strategies.csv")

    # --- Sensitivity: N generators ---
    print("\nSensitivity analysis: N generators (1..15)...")
    sens_n = sensitivity_n_generators(preds, counties, CAPACITY_K, max_n=15)
    sens_n.to_csv(RESULTS_DIR / "policy_sensitivity_n.csv", index=False)
    print(sens_n.to_string(index=False))
    print(f"  saved policy_sensitivity_n.csv")

    # --- Sensitivity: capacity K ---
    print("\nSensitivity analysis: capacity K...")
    sens_k = sensitivity_capacity(preds, counties, N_GENERATORS)
    sens_k.to_csv(RESULTS_DIR / "policy_sensitivity_capacity.csv", index=False)
    print(sens_k[["capacity_K", "customer_hours", "unique_counties"]].to_string(index=False))
    print(f"  saved policy_sensitivity_capacity.csv")

    # --- Figure 12 ---
    plot_policy_comparison(strat_df, sens_n, FIG_DIR / "fig12_policy_comparison.png")

    # --- decision.txt: use greedy (Strategy D) as final recommendation ---
    alloc_final, sel_final = alloc_d, sel_d
    decision_fips = sel_final
    with open(RESULTS_DIR / "decision.txt", "w") as f:
        f.write(str(decision_fips) + "\n")
    print(f"\n{'='*60}")
    print(f"FINAL RECOMMENDATION (Strategy D: Greedy Marginal)")
    print(f"{'='*60}")
    print(f"  Deploy generators to: {decision_fips}")
    ch_final = obj_customer_hours(preds, alloc_final, CAPACITY_K)
    print(f"  Expected customer-hours served: {ch_final:,.0f}")
    print(f"  decision.txt saved to {RESULTS_DIR / 'decision.txt'}")

    # --- Quick summary for report ---
    print(f"\n{'='*60}")
    print("KEY FINDINGS FOR REPORT")
    print(f"{'='*60}")
    greedy_ch = strat_df[strat_df["strategy"].str.contains("Greedy marginal")]["customer_hours"].values[0]
    coverage_ch = strat_df[strat_df["strategy"].str.contains("Coverage")]["customer_hours"].values[0]
    if coverage_ch > 0:
        ratio = greedy_ch / coverage_ch
        print(f"  Greedy vs Coverage: {ratio:.1f}x more customer-hours")
    first_gen = sens_n.iloc[0]["marginal_gain"]
    fifth_gen = sens_n.iloc[4]["marginal_gain"]
    print(f"  1st generator marginal gain: {first_gen:,.0f} customer-hours")
    print(f"  5th generator marginal gain: {fifth_gen:,.0f} customer-hours")
    print(f"  Diminishing returns ratio (5th/1st): {fifth_gen/first_gen:.2%}")

    print("\nAll policy outputs saved.")


if __name__ == "__main__":
    main()
