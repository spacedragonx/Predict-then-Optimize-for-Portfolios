"""
run_phase2_part_c.py – Run Phase 2 Part C two-stage baseline pipeline.
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
import torch

from config import DATA_PATH, SEQ_LEN
from models import FinancialDataset, split_sample_ranges
from baselines import (
    train_return_predictor,
    ensemble_predictions,
    two_stage_weights,
    tune_two_stage,
    paired_block_bootstrap_sharpe_diff,
    rolling_covariance,
)
from metrics import summarize
import app_data


def main():
    sys.stdout.reconfigure(line_buffering=True)
    t_start = time.time()
    print("=" * 80)
    print("PHASE 2 PART C: TWO-STAGE MEAN-VARIANCE & BASELINE TUNING")
    print("=" * 80)

    # 1. Load Data
    data = torch.load(DATA_PATH, weights_only=True)
    X, y = data["X"], data["y"]
    tickers = data["tickers"]
    target_dates = data["target_dates"]
    train_end = data["train_end"]
    val_end = data["val_end"]
    # The validation period scoring dates end at the target date of row val_end - 1 (2024-12-31),
    # strictly before the test period start date (2025-01-02).
    val_end_date = data["target_dates"][val_end - 1]
    num_assets = len(tickers)

    dataset = FinancialDataset(X, y, num_assets, seq_len=SEQ_LEN)
    ranges = split_sample_ranges(len(X), SEQ_LEN, train_end, val_end)

    all_returns_np = y.numpy().astype(np.float64)

    val_sample_indices = list(ranges["val"])
    test_sample_indices = list(ranges["test"])

    val_decision_rows = [dataset.target_row(i) for i in val_sample_indices]
    test_decision_rows = [dataset.target_row(i) for i in test_sample_indices]

    val_dates = [target_dates[dataset.target_row(i)] for i in val_sample_indices]
    test_dates = [target_dates[dataset.target_row(i)] for i in test_sample_indices]

    val_realized = pd.DataFrame(all_returns_np[val_decision_rows], index=val_dates, columns=tickers)
    test_realized = pd.DataFrame(all_returns_np[test_decision_rows], index=test_dates, columns=tickers)

    # 2. Train Multi-Seed Ensemble (Seeds 1, 2, 3, 42)
    seeds = [1, 2, 3, 42]
    print(f"\nTraining stage-1 ReturnPredictor models across seeds {seeds}...")
    models_res = {}
    for s in seeds:
        print(f"  Training seed {s}...")
        models_res[s] = train_return_predictor(data, seed=s, epochs=50, patience=10, verbose=False)

    val_pred_ens = ensemble_predictions([models_res[s]["val_pred"] for s in seeds])
    test_pred_ens = ensemble_predictions([models_res[s]["test_pred"] for s in seeds])

    # Plain Train-Mean Predictor
    train_target_rows = [dataset.target_row(i) for i in ranges["train"]]
    train_mean = all_returns_np[train_target_rows].mean(axis=0)  # (A,)
    val_pred_tm = np.broadcast_to(train_mean, val_pred_ens.shape)
    test_pred_tm = np.broadcast_to(train_mean, test_pred_ens.shape)

    # 3. Numeric Scale Sanity Check
    print("\n" + "=" * 80)
    print("NUMERIC SCALE SANITY CHECK (Daily mu vs Sigma)")
    print("=" * 80)

    # Typical daily pairwise |mu_i - mu_j|
    daily_spreads = []
    for k in range(len(val_pred_ens)):
        mu_k = val_pred_ens[k]
        # max minus min spread
        daily_spreads.append(mu_k.max() - mu_k.min())
    typical_spread = float(np.mean(daily_spreads))

    # Typical diagonal of Sigma across validation days
    diag_sigmas = []
    for t in val_decision_rows:
        Sig = rolling_covariance(all_returns_np, t, window=60)
        diag_sigmas.append(np.diag(Sig).mean())
    typical_var = float(np.mean(diag_sigmas))

    # Transition gamma
    gamma_transition = typical_spread / typical_var if typical_var > 0 else float("nan")

    print(f"Typical daily return spread |mu_max - mu_min| : {typical_spread:.6f} ({typical_spread*10000:.1f} bps)")
    print(f"Typical rolling Sigma diagonal (daily variance): {typical_var:.6e} (daily vol ~ {np.sqrt(typical_var)*100:.2f}%)")
    print(f"Theoretical transition gamma (|Delta mu| / var) : {gamma_transition:.2f}")
    print("Gamma interpretation:")
    print("  - gamma << 3.0  : Return term dominates -> corner (single-asset) solutions.")
    print("  - gamma >> 30.0 : Variance term dominates -> highly diversified, near min-variance.")
    print("Grid spanning 0.1 to 1000 properly covers both extremes.")

    # 4. Tune Two-Stage on Validation Set
    print("\n" + "=" * 80)
    print("TUNING TWO-STAGE PARAMETERS (Validation Set Only)")
    print("=" * 80)

    gamma_grid = np.logspace(np.log10(0.1), np.log10(1000.0), 10).tolist()
    max_weight_grid = [None, 0.25]
    turnover_penalty_grid = [0.0, 0.0005, 0.002, 0.005]

    best_params, tuning_df = tune_two_stage(
        val_pred=val_pred_ens,
        all_returns=all_returns_np,
        val_decision_rows=val_decision_rows,
        val_realized_returns=val_realized,
        val_dates=val_dates,
        tickers=tickers,
        gamma_grid=gamma_grid,
        max_weight_grid=max_weight_grid,
        turnover_penalty_grid=turnover_penalty_grid,
        fee_bps=5.0,
        val_end_date=val_end_date,
        verbose=True,
    )

    # Save complete grid to artifacts/baseline_tuning.csv
    tuning_df.to_csv("artifacts/baseline_tuning.csv", index=False, float_format="%.17g")
    print(f"\nSaved complete tuning grid ({len(tuning_df)} configs) to artifacts/baseline_tuning.csv")

    print("\nTop 5 Validation Configurations:")
    print(tuning_df.head(5).to_string(index=False))

    print("\nBottom 5 Validation Configurations:")
    print(tuning_df.tail(5).to_string(index=False))

    # 5. Produce Test Weights
    print("\n" + "=" * 80)
    print("PRODUCING TEST WEIGHTS & STRATEGY RETURNS")
    print("=" * 80)

    # Naive two-stage: middle gamma (~6.0), no cap, no penalty
    middle_gamma = gamma_grid[len(gamma_grid) // 2]  # ~6.0
    naive_params = {"gamma": middle_gamma, "max_weight": None, "turnover_penalty": 0.0, "window": 60}
    print(f"Generating twostage_naive weights with params: {naive_params}...")
    w_naive, f_naive = two_stage_weights(
        test_pred_ens, all_returns_np, naive_params, decision_rows=test_decision_rows, dates=test_dates, tickers=tickers
    )

    # Tuned two-stage: best validation config
    print(f"Generating twostage_tuned weights with params: {best_params}...")
    w_tuned, f_tuned = two_stage_weights(
        test_pred_ens, all_returns_np, best_params, decision_rows=test_decision_rows, dates=test_dates, tickers=tickers
    )

    # Trainmean two-stage: same best validation config using train-mean predictor
    print(f"Generating twostage_trainmean weights with params: {best_params}...")
    w_tm, f_tm = two_stage_weights(
        test_pred_tm, all_returns_np, best_params, decision_rows=test_decision_rows, dates=test_dates, tickers=tickers
    )

    print(f"Solver failures on test: naive={f_naive}, tuned={f_tuned}, trainmean={f_tm}")

    # Re-cost all three at 5.0 bps
    s_naive = app_data.recost(w_naive, test_realized, fee_bps=5.0)
    s_tuned = app_data.recost(w_tuned, test_realized, fee_bps=5.0)
    s_tm = app_data.recost(w_tm, test_realized, fee_bps=5.0)

    # Save to artifacts
    for name, w_df, s_df in [
        ("twostage_naive", w_naive, s_naive),
        ("twostage_tuned", w_tuned, s_tuned),
        ("twostage_trainmean", w_tm, s_tm),
    ]:
        w_df.reset_index().rename(columns={"index": "date"}).to_csv(
            f"artifacts/weights_{name}.csv", index=False, float_format="%.17g"
        )
        s_df.reset_index().rename(columns={"index": "date"}).to_csv(
            f"artifacts/strategy_{name}.csv", index=False, float_format="%.17g"
        )
        print(f"Saved artifacts/weights_{name}.csv and artifacts/strategy_{name}.csv")

    # 6. Paired Block-Bootstrap vs Equal Weight
    print("\n" + "=" * 80)
    print("PAIRED BLOCK-BOOTSTRAP (2000 resamples, block length 10) vs EQUAL WEIGHT")
    print("=" * 80)

    benchmarks_df = pd.read_csv("artifacts/benchmarks.csv", index_col=0)
    ew_ret = benchmarks_df["equal_weight"].to_numpy(dtype=np.float64)

    # Strategy return series dict
    strategy_returns = {
        "twostage_naive": s_naive["net"].to_numpy(dtype=np.float64),
        "twostage_tuned": s_tuned["net"].to_numpy(dtype=np.float64),
        "twostage_trainmean": s_tm["net"].to_numpy(dtype=np.float64),
    }

    # Also load the existing SPO fee models from artifacts
    for fee in [0, 5, 10, 25, 50]:
        s_file = f"artifacts/strategy_fee{fee}.csv"
        if os.path.exists(s_file):
            df_s = pd.read_csv(s_file)
            strategy_returns[f"fee_{fee}"] = df_s["net"].to_numpy(dtype=np.float64)

    if "spy" in benchmarks_df.columns:
        strategy_returns["spy"] = benchmarks_df["spy"].to_numpy(dtype=np.float64)

    bootstrap_results = {}
    print(f"{'Strategy':<22} {'Sharpe':>8} {'EW Sharpe':>10} {'Mean Diff':>12} {'90% CI Lower':>14} {'90% CI Upper':>14} {'P(Diff > 0)':>12}")
    print("-" * 96)

    ew_sharpe = (ew_ret.mean() / (ew_ret.std(ddof=1) + 1e-12)) * np.sqrt(252)

    for strat_name, r_strat in strategy_returns.items():
        s_res = paired_block_bootstrap_sharpe_diff(
            ret_strategy=r_strat,
            ret_benchmark=ew_ret,
            block_length=10,
            n_resamples=2000,
            seed=42,
            alpha=0.10,
        )
        strat_sharpe = (r_strat.mean() / (r_strat.std(ddof=1) + 1e-12)) * np.sqrt(252)
        bootstrap_results[strat_name] = s_res

        print(f"{strat_name:<22} {strat_sharpe:8.2f} {ew_sharpe:10.2f} {s_res['mean_diff']:12.2f} {s_res['ci_90_lower']:14.2f} {s_res['ci_90_upper']:14.2f} {s_res['prob_positive']*100:11.1f}%")

    # 7. Update artifacts/metrics.json
    print("\nUpdating artifacts/metrics.json...")
    with open("artifacts/metrics.json", "r", encoding="utf-8") as f:
        metrics_data = json.load(f)

    metrics_data["sharpe_diff_vs_equal_weight"] = bootstrap_results

    # Stage 1 diagnostics for metrics.json
    from scipy.stats import spearmanr
    def calc_ic_stats(pred_mat, real_mat):
        with np.errstate(all="ignore"):
            ics = [spearmanr(pred_mat[t], real_mat[t]).statistic for t in range(len(pred_mat))]
        v_ics = [ic for ic in ics if not np.isnan(ic)]
        m_ic = float(np.mean(v_ics)) if v_ics else float("nan")
        se_ic = float(np.std(v_ics, ddof=1) / np.sqrt(len(v_ics))) if len(v_ics) > 1 else float("nan")
        t_stat = float(m_ic / se_ic) if se_ic > 1e-12 else float("nan")
        return m_ic, se_ic, t_stat

    m_ic_ens, se_ic_ens, t_stat_ens = calc_ic_stats(test_pred_ens, test_realized.values)
    m_ic_tm, se_ic_tm, t_stat_tm = calc_ic_stats(test_pred_tm, test_realized.values)

    metrics_data["stage1_diagnostics"] = {
        "lstm_ensemble": {
            "mse": float(np.mean((test_pred_ens - test_realized.values) ** 2)),
            "mean_ic": m_ic_ens,
            "se_ic": se_ic_ens,
            "t_stat": t_stat_ens,
            "dir_accuracy": float(np.mean(np.sign(test_pred_ens) == np.sign(test_realized.values))),
        },
        "train_mean": {
            "mse": float(np.mean((test_pred_tm - test_realized.values) ** 2)),
            "mean_ic": m_ic_tm,
            "se_ic": se_ic_tm,
            "t_stat": t_stat_tm,
            "dir_accuracy": float(np.mean(np.sign(test_pred_tm) == np.sign(test_realized.values))),
        },
        "zero": {
            "mse": float(np.mean(test_realized.values ** 2)),
            "mean_ic": "n/a",
            "se_ic": "n/a",
            "t_stat": "n/a",
            "dir_accuracy": "n/a",
        },
    }

    # Also add performance summary for the two-stage baselines
    for name, s_df in [
        ("twostage_naive", s_naive),
        ("twostage_tuned", s_tuned),
        ("twostage_trainmean", s_tm),
    ]:
        s_stats = summarize(s_df["net"], turnover=s_df["turnover"])
        metrics_data[name] = s_stats

    with open("artifacts/metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_data, f, indent=2)
    print("artifacts/metrics.json updated successfully.")

    t_end = time.time()
    runtime = t_end - t_start
    print(f"\nPart C Pipeline completed in {runtime:.1f} seconds.")


if __name__ == "__main__":
    main()
