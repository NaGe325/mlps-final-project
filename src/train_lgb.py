"""
Train LightGBM for outage forecasting with rolling-origin validation.

Design:
- ONE model predicts outages for ALL (county, horizon) pairs.
- Target transform: log1p(y) → handles heavy-tailed distribution.
- County is a categorical feature; horizon is numeric.
- Training origins spaced by `STRIDE` hours to keep training time manageable.
- Validation: for each rolling-origin window, train on data up to val_start,
  then score on val window for 24h and 48h horizons.
"""
import sys, time
sys.path.insert(0, '.')

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xarray as xr
import lightgbm as lgb

from src.data_utils import (
    load_train, rolling_origin_splits, mean_rmse, rmse_per_county,
    get_outage_df, predictions_to_submission, RESULTS_DIR, FIG_DIR,
)
from src.features import (
    build_training_matrix, build_inference_matrix, compute_county_static,
)

# -----------------------------------------------------------------------------
# Training config
# -----------------------------------------------------------------------------
STRIDE = 6          # sample one origin every 6 hours -> ~330 origins × 48 horizons × 83 counties ≈ 1.3M rows
HORIZONS = list(range(1, 49))
CATEGORICAL_FEATURES = ["county_id"]

LGB_PARAMS = dict(
    objective="regression",
    metric="rmse",
    learning_rate=0.05,
    num_leaves=127,
    min_data_in_leaf=50,
    feature_fraction=0.85,
    bagging_fraction=0.85,
    bagging_freq=5,
    lambda_l2=1.0,
    verbose=-1,
    n_jobs=-1,
)
NUM_ROUNDS = 800
EARLY_STOPPING = 50


def train_and_predict(train_ds: xr.Dataset, origin_time: pd.Timestamp,
                      val_ds: xr.Dataset = None, verbose: bool = True):
    """Train a LightGBM model on train_ds and predict for origin_time + 1..48h.

    If val_ds is provided, uses it for early stopping (the val_ds should
    correspond to a rolling origin *inside* the training window, not the
    final held-out window).

    Returns:
        preds_48h: (48, n_counties) numpy array of predictions (non-negative)
        model: trained LightGBM booster
        feat_importance: pd.Series
    """
    # 1. Build training matrix using STRIDE to keep it manageable
    t0 = time.time()
    static = compute_county_static(train_ds)
    tm = build_training_matrix(
        train_ds, horizons=HORIZONS, origin_stride=STRIDE, county_static=static,
    )
    if verbose:
        print(f"  training matrix built in {time.time() - t0:.1f}s: {len(tm.y):,} rows")

    # 2. Transform target with log1p
    y_train = np.log1p(tm.y)

    # 3. Train/val split WITHIN training window (last 20% of origins used for val)
    origin_times = sorted(tm.meta["origin_time"].unique())
    n_origins = len(origin_times)
    val_origin_start = origin_times[int(n_origins * 0.85)]
    train_mask = tm.meta["origin_time"] < val_origin_start
    val_mask = ~train_mask

    X_tr = tm.X[train_mask]
    y_tr = y_train[train_mask.values]
    X_val = tm.X[val_mask]
    y_val = y_train[val_mask.values]

    if verbose:
        print(f"  internal train: {len(y_tr):,} rows, internal val: {len(y_val):,} rows")

    # 4. Train LightGBM with early stopping
    dtrain = lgb.Dataset(X_tr, label=y_tr, categorical_feature=CATEGORICAL_FEATURES)
    dval = lgb.Dataset(X_val, label=y_val, categorical_feature=CATEGORICAL_FEATURES, reference=dtrain)
    callbacks = [lgb.early_stopping(EARLY_STOPPING, verbose=False)]
    if verbose:
        callbacks.append(lgb.log_evaluation(200))
    t0 = time.time()
    model = lgb.train(
        LGB_PARAMS,
        dtrain,
        num_boost_round=NUM_ROUNDS,
        valid_sets=[dval],
        callbacks=callbacks,
    )
    if verbose:
        print(f"  training done in {time.time() - t0:.1f}s. Best iteration: {model.best_iteration}")

    # 5. Inference at origin_time
    X_inf, meta_inf = build_inference_matrix(
        train_ds, origin_time=origin_time, horizons=HORIZONS, county_static=static,
    )
    y_pred_log = model.predict(X_inf, num_iteration=model.best_iteration)
    y_pred = np.clip(np.expm1(y_pred_log), 0, None)  # non-negative
    # Reshape: meta_inf has n_counties rows per horizon, ordered by (h, county)
    # Verify ordering and reshape to (H, C)
    counties = sorted(meta_inf["county"].unique(), key=lambda x: int(x))
    # Actually counties are in original order; use that
    counties = get_outage_df(train_ds).columns.tolist()
    n_counties = len(counties)
    preds_hc = np.zeros((len(HORIZONS), n_counties))
    for i, (_, row) in enumerate(meta_inf.iterrows()):
        h = row["horizon"]
        c_idx = counties.index(row["county"])
        h_idx = HORIZONS.index(h)
        preds_hc[h_idx, c_idx] = y_pred[i]

    feat_importance = pd.Series(
        model.feature_importance(importance_type="gain"),
        index=tm.X.columns,
    ).sort_values(ascending=False)

    return preds_hc, model, feat_importance


# -----------------------------------------------------------------------------
# Main: rolling-origin evaluation of LightGBM vs. baselines
# -----------------------------------------------------------------------------
def main():
    ds = load_train()
    outage = get_outage_df(ds)
    counties = outage.columns.tolist()

    # Same 3 windows as baselines
    windows = rolling_origin_splits(ds, horizon=48, n_windows=3, step=48)

    results = []
    all_preds = {}   # window_idx -> (48, n_counties)
    all_truths = {}

    for w_idx, (train_part, val_part) in enumerate(windows):
        origin_time = pd.Timestamp(train_part.timestamp.values[-1])
        print(f"\n{'='*60}\nWINDOW {w_idx+1}: train until {origin_time}, val next 48h\n{'='*60}")

        preds_48, model, feat_imp = train_and_predict(
            train_part, origin_time=origin_time, verbose=True,
        )
        y_true_48 = val_part["out"].transpose("timestamp", "location").values.astype(float)

        # 24h and 48h RMSE
        rmse_24 = mean_rmse(y_true_48[:24], preds_48[:24])
        rmse_48 = mean_rmse(y_true_48, preds_48)
        print(f"  RMSE  24h = {rmse_24:.2f}")
        print(f"  RMSE  48h = {rmse_48:.2f}")
        results.append({
            "window": w_idx + 1,
            "val_start": pd.Timestamp(val_part.timestamp.values[0]),
            "rmse_24h": rmse_24,
            "rmse_48h": rmse_48,
        })
        all_preds[w_idx] = preds_48
        all_truths[w_idx] = y_true_48

        # Save feature importance (from window 1 only; most test-like)
        if w_idx == 0:
            feat_imp.to_csv(RESULTS_DIR / "lgb_feature_importance.csv")
            print("\n  Top 20 features by gain importance:")
            print(feat_imp.head(20).to_string())

    # -----------------------------------------------------------
    # Summary
    # -----------------------------------------------------------
    df = pd.DataFrame(results)
    print("\n" + "="*60)
    print("LIGHTGBM RESULTS (rolling-origin)")
    print("="*60)
    print(df.to_string(index=False))
    print(f"\n  mean 24h RMSE = {df['rmse_24h'].mean():.2f}")
    print(f"  mean 48h RMSE = {df['rmse_48h'].mean():.2f}")
    df.to_csv(RESULTS_DIR / "lgb_rolling_results.csv", index=False)

    # -----------------------------------------------------------
    # Train FINAL model on full training data, predict actual test period
    # -----------------------------------------------------------
    print("\n" + "="*60)
    print("TRAINING FINAL MODEL ON FULL DATA & PREDICTING TEST PERIOD")
    print("="*60)
    final_origin = pd.Timestamp("2023-06-30 00:00")
    preds_48, final_model, final_importance = train_and_predict(
        ds, origin_time=final_origin, verbose=True,
    )
    # Save
    preds_24 = preds_48[:24]
    sub_24 = predictions_to_submission(preds_24, 24, counties, final_origin)
    sub_48 = predictions_to_submission(preds_48, 48, counties, final_origin)
    sub_24.to_csv(RESULTS_DIR / "sub_lgb_24h.csv", index=False)
    sub_48.to_csv(RESULTS_DIR / "sub_lgb_48h.csv", index=False)
    print(f"\n  saved sub_lgb_24h.csv ({len(sub_24)} rows)")
    print(f"  saved sub_lgb_48h.csv ({len(sub_48)} rows)")

    # Save final predictions as numpy for later use (policy analysis)
    np.save(RESULTS_DIR / "lgb_preds_48h.npy", preds_48)
    pd.Series(counties).to_csv(RESULTS_DIR / "county_order.csv", index=False, header=False)

    # Save final model importance
    final_importance.to_csv(RESULTS_DIR / "lgb_final_feature_importance.csv")

    # -----------------------------------------------------------
    # Visualize: window 1 predictions for top counties
    # -----------------------------------------------------------
    fig, axes = plt.subplots(3, 2, figsize=(12, 9))
    top_county_idx = np.argsort(-all_truths[0].max(axis=0))[:6]  # top 6 by peak
    axes = axes.flatten()
    val_times_w1 = windows[0][1]["timestamp"].values
    for i, c_idx in enumerate(top_county_idx):
        ax = axes[i]
        ax.plot(val_times_w1, all_truths[0][:, c_idx], "o-", color="#c41230", label="True", markersize=3, linewidth=1)
        ax.plot(val_times_w1, all_preds[0][:, c_idx], "s--", color="#1e4f8a", label="LGB pred", markersize=3, linewidth=1)
        ax.set_title(f"County {counties[c_idx]} — Window 1 (post-storm 48h)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig10_lgb_window1_predictions.png")
    plt.close()

    # -----------------------------------------------------------
    # Top features plot
    # -----------------------------------------------------------
    top20_feats = final_importance.head(20)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(top20_feats.index[::-1], top20_feats.values[::-1], color="#2f7d4a")
    ax.set_xlabel("Gain importance")
    ax.set_title("Top-20 features by LightGBM gain importance")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig11_lgb_feature_importance.png")
    plt.close()

    print("\nAll results saved.")
    return df, final_importance


if __name__ == "__main__":
    main()
