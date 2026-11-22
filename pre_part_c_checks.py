"""
pre_part_c_checks.py – Pre-Part-C Checks (Diagnostics only).
"""

import json
import warnings
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from config import DATA_PATH, SEQ_LEN
from models import FinancialDataset, split_sample_ranges
from baselines import (
    train_return_predictor,
    train_ridge_predictor,
    stage1_diagnostics,
    print_diagnostics,
)


def compute_ic_series(pred: np.ndarray, real: np.ndarray) -> np.ndarray:
    """Compute daily cross-sectional Spearman rank IC series."""
    T = len(pred)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ics = [spearmanr(pred[t], real[t]).statistic for t in range(T)]
    return np.array(ics)


def ic_stats(ic_series: np.ndarray):
    """Return mean IC, SE, and t-statistic."""
    valid = ic_series[~np.isnan(ic_series)]
    T = len(valid)
    if T < 2:
        return float("nan"), float("nan"), float("nan")
    mean_ic = float(np.mean(valid))
    std_ic = float(np.std(valid, ddof=1))
    se_ic = std_ic / np.sqrt(T)
    t_stat = mean_ic / se_ic if se_ic > 1e-12 else float("nan")
    return mean_ic, se_ic, t_stat


def main():
    print("=" * 80)
    print("PRE-PART-C CHECKS")
    print("=" * 80)

    # -----------------------------------------------------------------------
    # CHECK 1: Alignment & Date Verification (SPO Artifacts vs Part B)
    # -----------------------------------------------------------------------
    print("\n[CHECK 1] Test Start/End Dates and Sample Counts Verification")
    print("-" * 80)

    with open("artifacts/meta.json", "r") as f:
        meta = json.load(f)
    art_start = meta["test_start"]
    art_end = meta["test_end"]

    art_returns_df = pd.read_csv("artifacts/asset_returns.csv")
    art_count = len(art_returns_df)
    csv_start = art_returns_df["date"].iloc[0]
    csv_end = art_returns_df["date"].iloc[-1]

    data = torch.load(DATA_PATH, weights_only=True)
    num_assets = len(data["tickers"])
    dataset = FinancialDataset(data["X"], data["y"], num_assets, seq_len=SEQ_LEN)
    ranges = split_sample_ranges(len(data["X"]), SEQ_LEN, data["train_end"], data["val_end"])

    pred_test_dates = [data["target_dates"][dataset.target_row(i)] for i in ranges["test"]]
    pred_count = len(pred_test_dates)
    pred_start = pred_test_dates[0]
    pred_end = pred_test_dates[-1]

    print(f"(a) SPO Artifacts (meta.json):      start = {art_start}, end = {art_end}")
    print(f"    SPO Artifacts (asset_returns):  count = {art_count}, start = {csv_start}, end = {csv_end}")
    print(f"(b) Part B Predictors:              count = {pred_count}, start = {pred_start}, end = {pred_end}")

    assert art_start == pred_start == csv_start, f"Start date mismatch: {art_start} vs {pred_start}"
    assert art_end == pred_end == csv_end, f"End date mismatch: {art_end} vs {pred_end}"
    assert art_count == pred_count, f"Count mismatch: {art_count} vs {pred_count}"
    print("--> ASSERTION PASSED: Exact match between SPO artifacts and Part B test dates/counts.")

    # -----------------------------------------------------------------------
    # Train realizations & Baselines
    # -----------------------------------------------------------------------
    train_real = np.array([dataset[i][1].numpy() for i in ranges["train"]], dtype=np.float64)
    val_real = np.array([dataset[i][1].numpy() for i in ranges["val"]], dtype=np.float64)
    test_real = np.array([dataset[i][1].numpy() for i in ranges["test"]], dtype=np.float64)

    train_mean = train_real.mean(axis=0)
    tm_val_pred = np.broadcast_to(train_mean, val_real.shape)
    tm_test_pred = np.broadcast_to(train_mean, test_real.shape)
    tm_test_mse = float(np.mean((tm_test_pred - test_real) ** 2))

    # -----------------------------------------------------------------------
    # CHECK 4: Ridge alpha grid extension up to 1e7
    # -----------------------------------------------------------------------
    print("\n[CHECK 4] Ridge Extended Alpha Grid (up to 1e7) & Validation Plateau Check")
    print("-" * 80)
    extended_alphas = [1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0, 1000.0, 1e4, 1e5, 1e6, 1e7]

    def extract_xy(sample_range):
        rows = [dataset.target_row(i) for i in sample_range]
        return data["X"][rows].numpy().astype(np.float64), data["y"][rows].numpy().astype(np.float64)

    X_train, y_train = extract_xy(ranges["train"])
    X_val, y_val = extract_xy(ranges["val"])
    X_test, y_test = extract_xy(ranges["test"])

    from sklearn.linear_model import Ridge
    print(f"{'Alpha':<12} {'Val MSE':>16} {'Val MSE diff from min':>24}")
    print("-" * 55)

    ridge_val_mses = {}
    ridge_models = {}
    for a in extended_alphas:
        rm = Ridge(alpha=a, fit_intercept=True).fit(X_train, y_train)
        pred_v = rm.predict(X_val)
        vmse = float(np.mean((pred_v - y_val) ** 2))
        ridge_val_mses[a] = vmse
        ridge_models[a] = rm

    min_vmse = min(ridge_val_mses.values())
    for a in extended_alphas:
        diff = ridge_val_mses[a] - min_vmse
        print(f"{a:<12.1e} {ridge_val_mses[a]:16.8e} {diff:24.2e}")

    best_ridge_alpha = min(ridge_val_mses, key=ridge_val_mses.get)
    best_ridge_model = ridge_models[best_ridge_alpha]
    ridge_test_pred = best_ridge_model.predict(X_test)
    ridge_val_pred = best_ridge_model.predict(X_val)

    # -----------------------------------------------------------------------
    # CHECK 2 & 3: Rank IC with SE / t-stat & LSTM Seeds 1-3
    # -----------------------------------------------------------------------
    print("\n[CHECK 2 & 3] Daily Rank IC (Mean, SE, t-stat) & Test MSE for Seeds 1-3")
    print("-" * 80)

    seeds = [1, 2, 3]
    lstm_results = {}
    lstm_test_mses = []

    for s in seeds:
        res = train_return_predictor(data, seed=s, epochs=50, patience=10, verbose=False)
        lstm_results[s] = res
        tmse = float(np.mean((res["test_pred"] - test_real) ** 2))
        lstm_test_mses.append(tmse)

    print(f"{'Model':<22} {'Split':<6} {'Seed':<6} {'MSE':>14} {'Mean IC':>10} {'SE':>10} {'t-stat':>10}")
    print("-" * 82)

    # Train-mean predictor stats
    for split_name, p, r in [("val", tm_val_pred, val_real), ("test", tm_test_pred, test_real)]:
        ic_s = compute_ic_series(p, r)
        m_ic, se, t = ic_stats(ic_s)
        mse_val = float(np.mean((p - r) ** 2))
        print(f"{'Train-Mean':<22} {split_name:<6} {'-':<6} {mse_val:14.6e} {m_ic:10.4f} {se:10.4f} {t:10.2f}")

    # Ridge predictor stats
    for split_name, p, r in [("val", ridge_val_pred, val_real), ("test", ridge_test_pred, test_real)]:
        ic_s = compute_ic_series(p, r)
        m_ic, se, t = ic_stats(ic_s)
        mse_val = float(np.mean((p - r) ** 2))
        print(f"{'Ridge (alpha=' + f'{best_ridge_alpha:g}' + ')':<22} {split_name:<6} {'-':<6} {mse_val:14.6e} {m_ic:10.4f} {se:10.4f} {t:10.2f}")

    # LSTM seeds 1-3
    for s in seeds:
        res = lstm_results[s]
        for split_name, p, r in [("val", res["val_pred"], val_real), ("test", res["test_pred"], test_real)]:
            ic_s = compute_ic_series(p, r)
            m_ic, se, t = ic_stats(ic_s)
            mse_val = float(np.mean((p - r) ** 2))
            print(f"{'LSTM':<22} {split_name:<6} {s:<6} {mse_val:14.6e} {m_ic:10.4f} {se:10.4f} {t:10.2f}")

    print("\nSummary of LSTM Test MSE across Seeds 1-3 vs Train-Mean:")
    print(f"  Train-Mean Predictor Test MSE : {tm_test_mse:.6e}")
    print(f"  LSTM Test MSE (Seeds 1-3)     : mean = {np.mean(lstm_test_mses):.6e}, range = [{np.min(lstm_test_mses):.6e}, {np.max(lstm_test_mses):.6e}]")
    all_beat = all(m < tm_test_mse for m in lstm_test_mses)
    print(f"  Does LSTM beat Train-Mean on Test MSE across all 3 seeds? {'YES' if all_beat else 'NO'}")

    # -----------------------------------------------------------------------
    # CHECK 5: Diagnostics Table with Zero Predictor as n/a
    # -----------------------------------------------------------------------
    print("\n[CHECK 5] Stage-1 Diagnostics Table (Zero Predictor Display Check)")
    print("-" * 80)
    all_test_preds = {
        "lstm": lstm_results[1]["test_pred"],
        "ridge": ridge_test_pred,
    }
    diag = stage1_diagnostics(all_test_preds, test_real, train_realized=train_real)
    print_diagnostics(diag, title="Test Set Diagnostics Table (Seed 1)")


if __name__ == "__main__":
    main()
