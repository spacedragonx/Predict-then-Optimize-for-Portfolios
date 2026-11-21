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
) -> dict:
    """
    Given (T, A) weights and (T, A) asset returns, compute gross, net, turnover.
    Initial weight before day 0 is equal-weight (1/A).
    """
    num_assets = weights.shape[1]
    init_weight = np.full((1, num_assets), 1.0 / num_assets, dtype=np.float64)
    w_prev = np.vstack([init_weight, weights[:-1]])
    turnover = np.sum(np.abs(weights - w_prev), axis=1)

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

    test_dates = [target_dates[dataset.target_row(i)] for i in test_range]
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

    # 5. Write metrics.json
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_dict, f, indent=2)

    # 6. Write meta.json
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
        "cost_definition": "cost = fee_bps/10000 * L1 turnover per day, charged on traded notional",
        "return_type": "simple, daily",
        "data_source_note": "Alpaca daily OHLCV; raw prices not redistributed",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_commit_hash": get_git_commit_hash(),
        "torch_version": torch.__version__,
        "validation_scores": per_fee_val_scores,
    }

    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"\nAll artifacts successfully written to: {out_dir}")

    # 7. Print plain summary table
    print("\n" + "=" * 80)
    print("PHASE 1 SUMMARY TABLE (Out-Of-Sample Test Period)")
    print("=" * 80)
    print(HEADER)
    print(format_row("Equal weight (daily rebal.)", metrics_dict["equal_weight"]))
    print(format_row("SPY buy & hold", metrics_dict["spy"]))
    print("-" * 80)
    for fee in fee_grid:
        net_m = strategy_results_for_table[fee]["net"]
        print(format_row(f"SPO trained @ {fee:2} bps (net)", net_m))
    print("=" * 80)


if __name__ == "__main__":
    main()
