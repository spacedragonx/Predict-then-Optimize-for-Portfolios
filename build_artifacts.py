"""
build_artifacts.py  –  Export pipeline for Phase 1.

Precomputes a small, versioned folder artifacts/ so that downstream dashboards
(Streamlit) can load instantly without requiring PyTorch or model training.

CLI:
    python build_artifacts.py --fees 0,5,10,25,50 --seeds 42 --epochs 25 --out artifacts
"""

import argparse
import datetime
import json
import os
import subprocess
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch

from config import (DATA_PATH, SEQ_LEN, HIDDEN_SIZE, BATCH_SIZE, LR, EPOCHS)
from main import train_and_evaluate
from metrics import summarize, format_row, HEADER
from models import FinancialDataset, split_sample_ranges
from baselines import (
    train_return_predictor,
    ensemble_predictions,
    two_stage_weights,
    tune_two_stage,
    rolling_covariance,
    min_variance_weights,
    inverse_vol_weights,
)
from scipy.stats import spearmanr


def get_git_commit_hash() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def recompute_strategy_from_weights(
    weights: np.ndarray,
    asset_returns: np.ndarray,
    fee_bps: float,
    drift_aware: bool = True,
) -> dict:
    """
    Given (T, A) weights and (T, A) asset returns, compute gross, net, turnover.
    Initial weight before day 0 is equal-weight (1/A).
    If drift_aware=True, turnover accounts for asset price drift from day t-1.
    """
    num_assets = weights.shape[1]
    T = len(weights)
    init_weight = np.full((1, num_assets), 1.0 / num_assets, dtype=np.float64)

    if not drift_aware:
        w_prev = np.vstack([init_weight, weights[:-1]])
        turnover = np.sum(np.abs(weights - w_prev), axis=1)
    else:
        turnover = np.empty(T, dtype=np.float64)
        turnover[0] = np.sum(np.abs(weights[0] - init_weight[0]))
        if T > 1:
            prev_w = weights[:-1]
            prev_r = asset_returns[:-1]
            port_ret = np.sum(prev_w * prev_r, axis=1, keepdims=True)
            w_held = (prev_w * (1.0 + prev_r)) / (1.0 + port_ret)
            turnover[1:] = np.sum(np.abs(weights[1:] - w_held), axis=1)

    gross = np.sum(weights * asset_returns, axis=1)
    cost_rate = float(fee_bps) / 10_000.0
    net = gross - cost_rate * turnover

    return {
        "gross": gross,
        "net": net,
        "turnover": turnover,
    }


def parse_args():
    p = argparse.ArgumentParser(description="Phase 1 Artifacts Exporter")
    p.add_argument("--data-path", default=DATA_PATH,
                   help="Path to preprocessed data .pt file")
    p.add_argument("--fees", default="0,5,10,25,50",
                   help="Comma-separated training fee grid in bps")
    p.add_argument("--seeds", default="42",
                   help="Comma-separated random seeds (if multiple, ensembles weights)")
    p.add_argument("--epochs", type=int, default=EPOCHS,
                   help="Number of epochs to train each model")
    p.add_argument("--out", default="artifacts",
                   help="Output directory for artifacts")
    p.add_argument("--baselines", action=argparse.BooleanOptionalAction, default=True,
                   help="Whether to compute and export Phase 2 baselines")
    return p.parse_args()


def main():
    args = parse_args()
    fee_grid = [int(f.strip()) if f.strip().isdigit() else float(f.strip())
                for f in args.fees.split(",") if f.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("PHASE 1: ARTIFACTS EXPORT PIPELINE")
    print(f"Data: {args.data_path}")
    print(f"Fee grid (bps): {fee_grid}")
    print(f"Seeds: {seeds}")
    print(f"Epochs per model: {args.epochs}")
    print(f"Output directory: {out_dir}")
    print("=" * 60)

    # 1. Load data
    data = torch.load(args.data_path, weights_only=True)
    tickers = data["tickers"]
    target_dates = data["target_dates"]
    train_end = data["train_end"]
    val_end = data["val_end"]
    num_assets = len(tickers)

    dataset = FinancialDataset(data["X"], data["y"], num_assets, seq_len=SEQ_LEN)
    ranges = split_sample_ranges(len(data["X"]), SEQ_LEN, train_end, val_end)
    test_range = ranges["test"]
    val_range = ranges["val"]

    test_decision_rows = [dataset.target_row(i) for i in test_range]
    val_decision_rows = [dataset.target_row(i) for i in val_range]

    test_dates = [target_dates[t] for t in test_decision_rows]
    val_dates = [target_dates[t] for t in val_decision_rows]

    all_returns_np = data["y"].numpy().astype(np.float64)

    spy_ret = data["spy_y"][[dataset.target_row(i) for i in test_range]].numpy()

    # Asset returns for test period: (T, A) in float64
    asset_ret_tensor = torch.stack([dataset[i][1] for i in test_range])
    asset_returns_np = asset_ret_tensor.numpy().astype(np.float64)

    # 2. Write asset_returns.csv
    asset_returns_df = pd.DataFrame(
        asset_returns_np,
        index=test_dates,
        columns=tickers,
    )
    asset_returns_df.index.name = "date"
    asset_returns_df.to_csv(out_dir / "asset_returns.csv", float_format="%.17g")

    # Equal weight return: daily rebalanced mean of asset returns
    ew_ret = asset_returns_df.mean(axis=1).to_numpy()

    # 3. Write benchmarks.csv
    benchmarks_df = pd.DataFrame(
        {
            "equal_weight": ew_ret,
            "spy": spy_ret.astype(np.float64),
        },
        index=test_dates,
    )
    benchmarks_df.index.name = "date"
    benchmarks_df.to_csv(out_dir / "benchmarks.csv", float_format="%.17g")

    # Benchmarks metrics
    metrics_dict = {
        "equal_weight": summarize(ew_ret),
        "spy": summarize(spy_ret),
    }

    per_fee_val_scores = {}
    strategy_results_for_table = {}

    # 4. Train grid
    for fee in fee_grid:
        print(f"\n--- Training for fee: {fee} bps ---")
        seed_weights = []
        seed_val_scores = {}

        for seed in seeds:
            print(f"  Seed {seed}...")
            res = train_and_evaluate(
                cost_bps=float(fee),
                seed=seed,
                epochs=args.epochs,
                data=data,
                hidden_size=HIDDEN_SIZE,
                lr=LR,
                batch_size=BATCH_SIZE,
            )
            seed_weights.append(res["weights"])
            seed_val_scores[str(seed)] = {
                "best_epoch": res["best_epoch"],
                "val_score": res["val_score"],
            }

        per_fee_val_scores[str(fee)] = seed_val_scores

        # Ensemble across seeds if multiple seeds given
        if len(seeds) > 1:
            avg_w = np.mean(seed_weights, axis=0, dtype=np.float64)
            # Re-normalize to sum to 1.0 exactly
            avg_w = avg_w / np.sum(avg_w, axis=1, keepdims=True)
            final_weights = avg_w.astype(np.float64)
        else:
            final_weights = seed_weights[0].astype(np.float64)

        # Ensure weights are normalized float64
        final_weights = final_weights / np.sum(final_weights, axis=1, keepdims=True)

        # Save weights_fee{bps}.csv first so strategy is 100% consistent with CSV weights
        w_df = pd.DataFrame(final_weights, index=test_dates, columns=tickers)
        w_df.index.name = "date"
        w_df.to_csv(out_dir / f"weights_fee{fee}.csv", float_format="%.17g")

        # Compute strategy from the exact float64 weights and asset returns
        strat = recompute_strategy_from_weights(final_weights, asset_returns_df.to_numpy(dtype=np.float64), float(fee))
        final_gross = strat["gross"]
        final_net = strat["net"]
        final_turnover = strat["turnover"]

        # Save strategy_fee{bps}.csv
        s_df = pd.DataFrame(
            {
                "gross": final_gross,
                "net": final_net,
                "turnover": final_turnover,
            },
            index=test_dates,
        )
        s_df.index.name = "date"
        s_df.to_csv(out_dir / f"strategy_fee{fee}.csv", float_format="%.17g")

        # Metrics for this fee
        fee_metrics = summarize(final_net, final_turnover)
        metrics_dict[f"fee_{fee}"] = fee_metrics
        strategy_results_for_table[fee] = {
            "gross": summarize(final_gross, final_turnover),
            "net": fee_metrics,
        }

    # 5. Baseline computations (Phase 2 Part D)
    baseline_meta = {}
    if args.baselines:
        print("\n" + "=" * 60)
        print("COMPUTING PHASE 2 BASELINES")
        print("=" * 60)

        # A. Forecast-Free Baselines (min-variance & inverse-vol)
        print("  Generating min-variance and inverse-volatility weights...")
        minvar_weights = []
        invvol_weights = []
        minvar_failures = 0

        for t in test_decision_rows:
            Sigma = rolling_covariance(all_returns_np, t, window=60)
            w_mv, succ = min_variance_weights(Sigma)
            if not succ:
                minvar_failures += 1
            minvar_weights.append(w_mv)

            w_iv = inverse_vol_weights(all_returns_np, t, window=60)
            invvol_weights.append(w_iv)

        minvar_weights = np.array(minvar_weights, dtype=np.float64)
        invvol_weights = np.array(invvol_weights, dtype=np.float64)

        # Normalize to sum to 1.0 exactly
        minvar_weights = minvar_weights / np.sum(minvar_weights, axis=1, keepdims=True)
        invvol_weights = invvol_weights / np.sum(invvol_weights, axis=1, keepdims=True)

        w_minvar_df = pd.DataFrame(minvar_weights, index=test_dates, columns=tickers)
        w_minvar_df.index.name = "date"
        w_minvar_df.to_csv(out_dir / "weights_minvar.csv", float_format="%.17g")

        w_invvol_df = pd.DataFrame(invvol_weights, index=test_dates, columns=tickers)
        w_invvol_df.index.name = "date"
        w_invvol_df.to_csv(out_dir / "weights_invvol.csv", float_format="%.17g")

        strat_minvar = recompute_strategy_from_weights(minvar_weights, asset_returns_np, 5.0)
        strat_invvol = recompute_strategy_from_weights(invvol_weights, asset_returns_np, 5.0)

        s_minvar_df = pd.DataFrame(strat_minvar, index=test_dates)
        s_minvar_df.index.name = "date"
        s_minvar_df.to_csv(out_dir / "strategy_minvar.csv", float_format="%.17g")

        s_invvol_df = pd.DataFrame(strat_invvol, index=test_dates)
        s_invvol_df.index.name = "date"
        s_invvol_df.to_csv(out_dir / "strategy_invvol.csv", float_format="%.17g")

        metrics_dict["min_variance"] = summarize(strat_minvar["net"], strat_minvar["turnover"])
        metrics_dict["inverse_vol"] = summarize(strat_invvol["net"], strat_invvol["turnover"])

        # B. Two-Stage Baselines
        print("  Training stage-1 ReturnPredictor ensemble (seeds 1, 2, 3, 42)...")
        b_seeds = [1, 2, 3, 42]
        models_res = {}
        for s in b_seeds:
            models_res[s] = train_return_predictor(data, seed=s, epochs=50, patience=10, verbose=False)

        val_pred_ens = ensemble_predictions([models_res[s]["val_pred"] for s in b_seeds])
        test_pred_ens = ensemble_predictions([models_res[s]["test_pred"] for s in b_seeds])

        # Train-Mean Predictor
        train_target_rows = [dataset.target_row(i) for i in ranges["train"]]
        train_mean = all_returns_np[train_target_rows].mean(axis=0)
        val_pred_tm = np.broadcast_to(train_mean, val_pred_ens.shape)
        test_pred_tm = np.broadcast_to(train_mean, test_pred_ens.shape)

        # Stage 1 diagnostics
        def calc_ic_stats(pred_mat, real_mat):
            with np.errstate(all="ignore"):
                ics = [spearmanr(pred_mat[k], real_mat[k]).statistic for k in range(len(pred_mat))]
            v_ics = [ic for ic in ics if not np.isnan(ic)]
            m_ic = float(np.mean(v_ics)) if v_ics else float("nan")
            se_ic = float(np.std(v_ics, ddof=1) / np.sqrt(len(v_ics))) if len(v_ics) > 1 else float("nan")
            t_stat = float(m_ic / se_ic) if se_ic > 1e-12 else float("nan")
            return m_ic, se_ic, t_stat

        m_ic_ens, se_ic_ens, t_stat_ens = calc_ic_stats(test_pred_ens, asset_returns_np)
        m_ic_tm, se_ic_tm, t_stat_tm = calc_ic_stats(test_pred_tm, asset_returns_np)

        metrics_dict["stage1_diagnostics"] = {
            "lstm_ensemble": {
                "mse": float(np.mean((test_pred_ens - asset_returns_np) ** 2)),
                "mean_ic": m_ic_ens,
                "se_ic": se_ic_ens,
                "t_stat": t_stat_ens,
                "dir_accuracy": float(np.mean(np.sign(test_pred_ens) == np.sign(asset_returns_np))),
            },
            "train_mean": {
                "mse": float(np.mean((test_pred_tm - asset_returns_np) ** 2)),
                "mean_ic": m_ic_tm,
                "se_ic": se_ic_tm,
                "t_stat": t_stat_tm,
                "dir_accuracy": float(np.mean(np.sign(test_pred_tm) == np.sign(asset_returns_np))),
            },
            "zero": {
                "mse": float(np.mean(asset_returns_np ** 2)),
                "mean_ic": "n/a",
                "se_ic": "n/a",
                "t_stat": "n/a",
                "dir_accuracy": "n/a",
            },
        }

        # Validation tuning
        print("  Tuning two-stage hyperparameters on validation set...")
        val_end_date = data["target_dates"][val_end - 1]
        val_realized = pd.DataFrame(all_returns_np[val_decision_rows], index=val_dates, columns=tickers)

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
            verbose=False,
        )
        tuning_df.to_csv(out_dir / "baseline_tuning.csv", index=False, float_format="%.17g")

        # Two-stage naive
        middle_gamma = gamma_grid[len(gamma_grid) // 2]
        naive_params = {"gamma": middle_gamma, "max_weight": None, "turnover_penalty": 0.0, "window": 60}
        w_naive_df, f_naive = two_stage_weights(
            test_pred_ens, all_returns_np, naive_params, decision_rows=test_decision_rows, dates=test_dates, tickers=tickers
        )
        w_naive_np = w_naive_df.to_numpy(dtype=np.float64)
        w_naive_np = w_naive_np / np.sum(w_naive_np, axis=1, keepdims=True)
        w_naive_df = pd.DataFrame(w_naive_np, index=test_dates, columns=tickers)
        w_naive_df.index.name = "date"
        w_naive_df.to_csv(out_dir / "weights_twostage_naive.csv", float_format="%.17g")

        strat_naive = recompute_strategy_from_weights(w_naive_np, asset_returns_np, 5.0)
        s_naive_df = pd.DataFrame(strat_naive, index=test_dates)
        s_naive_df.index.name = "date"
        s_naive_df.to_csv(out_dir / "strategy_twostage_naive.csv", float_format="%.17g")
        metrics_dict["twostage_naive"] = summarize(strat_naive["net"], strat_naive["turnover"])

        # Two-stage tuned
        w_tuned_df, f_tuned = two_stage_weights(
            test_pred_ens, all_returns_np, best_params, decision_rows=test_decision_rows, dates=test_dates, tickers=tickers
        )
        w_tuned_np = w_tuned_df.to_numpy(dtype=np.float64)
        w_tuned_np = w_tuned_np / np.sum(w_tuned_np, axis=1, keepdims=True)
        w_tuned_df = pd.DataFrame(w_tuned_np, index=test_dates, columns=tickers)
        w_tuned_df.index.name = "date"
        w_tuned_df.to_csv(out_dir / "weights_twostage_tuned.csv", float_format="%.17g")

        strat_tuned = recompute_strategy_from_weights(w_tuned_np, asset_returns_np, 5.0)
        s_tuned_df = pd.DataFrame(strat_tuned, index=test_dates)
        s_tuned_df.index.name = "date"
        s_tuned_df.to_csv(out_dir / "strategy_twostage_tuned.csv", float_format="%.17g")
        metrics_dict["twostage_tuned"] = summarize(strat_tuned["net"], strat_tuned["turnover"])

        # Two-stage trainmean
        w_tm_df, f_tm = two_stage_weights(
            test_pred_tm, all_returns_np, best_params, decision_rows=test_decision_rows, dates=test_dates, tickers=tickers
        )
        w_tm_np = w_tm_df.to_numpy(dtype=np.float64)
        w_tm_np = w_tm_np / np.sum(w_tm_np, axis=1, keepdims=True)
        w_tm_df = pd.DataFrame(w_tm_np, index=test_dates, columns=tickers)
        w_tm_df.index.name = "date"
        w_tm_df.to_csv(out_dir / "weights_twostage_trainmean.csv", float_format="%.17g")

        strat_tm = recompute_strategy_from_weights(w_tm_np, asset_returns_np, 5.0)
        s_tm_df = pd.DataFrame(strat_tm, index=test_dates)
        s_tm_df.index.name = "date"
        s_tm_df.to_csv(out_dir / "strategy_twostage_trainmean.csv", float_format="%.17g")
        metrics_dict["twostage_trainmean"] = summarize(strat_tm["net"], strat_tm["turnover"])

        baseline_meta = {
            "baseline_hyperparameters": {
                "twostage_tuned": best_params,
                "twostage_naive": naive_params,
            },
            "covariance_window": 60,
            "covariance_shrinkage_method": "Ledoit-Wolf",
            "solver_failure_counts": {
                "twostage_naive": f_naive,
                "twostage_tuned": f_tuned,
                "twostage_trainmean": f_tm,
                "min_variance": minvar_failures,
            },
            "baseline_seeds": b_seeds,
            "baseline_reference_fee_bps": 5.0,
        }

    # 6. Write metrics.json
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_dict, f, indent=2)

    # 7. Write meta.json
    meta = {
        "tickers": tickers,
        "test_start": test_dates[0],
        "test_end": test_dates[-1],
        "train_end_date": data.get("train_last_date", ""),
        "val_end_date": data.get("val_last_date", ""),
        "seq_len": SEQ_LEN,
        "hidden_size": HIDDEN_SIZE,
        "epochs": args.epochs,
        "seeds": seeds,
        "fee_grid_bps": fee_grid,
        "cost_definition": "cost = fee_bps/10000 * L1 drift-aware turnover per day, charged on traded notional",
        "return_type": "simple, daily",
        "data_source_note": "Alpaca daily OHLCV; raw prices not redistributed",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_commit_hash": get_git_commit_hash(),
        "torch_version": torch.__version__,
        "validation_scores": per_fee_val_scores,
    }
    if baseline_meta:
        meta.update(baseline_meta)

    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"\nAll artifacts successfully written to: {out_dir}")

    # 8. Print plain summary table
    print("\n" + "=" * 80)
    print("SUMMARY TABLE (Out-Of-Sample Test Period @ Reference Fee 5 bps)")
    print("=" * 80)
    print(HEADER)
    # SPO fee-trained models
    for fee in fee_grid:
        net_m = strategy_results_for_table[fee]["net"]
        print(format_row(f"SPO trained @ {fee:2} bps (net)", net_m))
    print("-" * 80)
    # Baselines (if computed)
    if "twostage_naive" in metrics_dict:
        print(format_row("Two-stage naive (net)", metrics_dict["twostage_naive"]))
    if "twostage_tuned" in metrics_dict:
        print(format_row("Two-stage tuned (net)", metrics_dict["twostage_tuned"]))
    if "min_variance" in metrics_dict:
        print(format_row("Minimum-variance (net)", metrics_dict["min_variance"]))
    if "inverse_vol" in metrics_dict:
        print(format_row("Inverse-volatility (net)", metrics_dict["inverse_vol"]))
    print("-" * 80)
    print(format_row("Equal weight (daily rebal.)", metrics_dict["equal_weight"]))
    print(format_row("SPY buy & hold", metrics_dict["spy"]))
    print("=" * 80)


if __name__ == "__main__":
    main()
