# ============================
# SPO LSTM Training Script
# ============================
# Phase 0 version: aligned targets, train-only scaler (see prepro.py),
# train/val/test split, transaction costs in the loss with the previous
# batch's last weight carried across batch boundaries, best-on-validation
# model selection, seeded, and a net-of-cost backtest.
#
# Usage:
#   python main.py                      # 5 bps cost, tag "v1"
#   python main.py --cost-bps 10 --tag fee10

import argparse
import random

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import (FinancialDataset, PortfolioNet, spo_sharpe_loss,
                    split_sample_ranges, evaluate_sequence)
from metrics import equity_curve, summarize, format_row, HEADER

DATA_PATH = "data_save/spo_data_v1.pt"
SEQ_LEN = 20
BATCH_SIZE = 64
HIDDEN_SIZE = 64
LR = 1e-3


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def val_sharpe(model, dataset, rng, device, cost_rate):
    """Net daily Sharpe over a contiguous range (higher is better)."""
    out = evaluate_sequence(model, dataset, rng, device, cost_rate)
    r = out["net_returns"]
    return float(r.mean() / (r.std(ddof=1) + 1e-6))


def main(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cost_rate = args.cost_bps / 10_000.0

    # ----------------------------
    # 1. Load data
    # ----------------------------
    data = torch.load(DATA_PATH, weights_only=True)
    X, y = data["X"], data["y"]
    tickers = data["tickers"]
    target_dates = data["target_dates"]
    train_end, val_end = data["train_end"], data["val_end"]

    num_assets = len(tickers)
    num_features = X.shape[1] // num_assets

    dataset = FinancialDataset(X, y, num_assets, seq_len=SEQ_LEN)
    ranges = split_sample_ranges(len(X), SEQ_LEN, train_end, val_end)

    train_ds = Subset(dataset, ranges["train"])
    # drop_last: a final batch of 1 sample would make std() undefined
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=True)

    print(f"Samples  train={len(ranges['train'])}  val={len(ranges['val'])}  test={len(ranges['test'])}")
    print(f"Test period: {target_dates[dataset.target_row(ranges['test'][0])]} -> "
          f"{target_dates[dataset.target_row(ranges['test'][-1])]}")

    model = PortfolioNet(num_assets, num_features, hidden_size=HIDDEN_SIZE).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    # ----------------------------
    # 2. Training (contiguous batches, turnover carried across batches)
    # ----------------------------
    best_val, best_state, best_epoch = -np.inf, None, -1
    train_losses, val_scores = [], []
    equal_w = torch.full((num_assets,), 1.0 / num_assets, device=device)

    print("\nStarting Training...\n")
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        prev_weight = equal_w            # portfolio starts equal-weight each epoch

        for X_seq, y_next in train_loader:
            X_seq, y_next = X_seq.to(device), y_next.to(device)

            optimizer.zero_grad()
            weights = model(X_seq)
            loss = spo_sharpe_loss(weights, y_next, prev_weight, cost_rate)
            loss.backward()
            optimizer.step()

            prev_weight = weights[-1].detach()     # true predecessor for next batch
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        v = val_sharpe(model, dataset, ranges["val"], device, cost_rate)
        train_losses.append(avg_loss)
        val_scores.append(v)

        if v > best_val:
            best_val, best_epoch = v, epoch + 1
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch + 1:>2}/{args.epochs} | train neg-Sharpe: {avg_loss:.4f} "
                  f"| val daily Sharpe: {v:.4f}")

    model.load_state_dict(best_state)
    print(f"\nBest validation epoch: {best_epoch} (val daily Sharpe {best_val:.4f})")

    # ----------------------------
    # 3. Backtest on the untouched test set (contiguous, net of costs)
    # ----------------------------
    test = evaluate_sequence(model, dataset, ranges["test"], device, cost_rate)
    test_dates = [target_dates[dataset.target_row(i)] for i in ranges["test"]]

    spy_ret = data["spy_y"][[dataset.target_row(i) for i in ranges["test"]]].numpy()
    ew_ret = test["asset_returns"].mean(axis=1)

    print("\n" + HEADER)
    print(format_row(f"SPO (gross)", summarize(test["gross_returns"], test["turnover"])))
    print(format_row(f"SPO (net {args.cost_bps:g} bps)", summarize(test["net_returns"], test["turnover"])))
    print(format_row("Equal weight (daily rebal.)", summarize(ew_ret)))
    print(format_row("SPY buy & hold", summarize(spy_ret)))

    # ----------------------------
    # 4. Save results + checkpoint (everything needed for later phases)
    # ----------------------------
    results = {
        "dates": test_dates,
        "tickers": tickers,
        "weights": test["weights"],
        "asset_returns": test["asset_returns"],
        "gross_returns": test["gross_returns"],
        "net_returns": test["net_returns"],
        "turnover": test["turnover"],
        "benchmark_returns": ew_ret,
        "spy_returns": spy_ret,
        "cost_rate": cost_rate,
    }
    torch.save(results, f"Results/test_outputs_{args.tag}.pt")

    checkpoint = {
        "model_state_dict": best_state,
        "num_assets": num_assets,
        "num_features": num_features,
        "hidden_size": HIDDEN_SIZE,
        "seq_len": SEQ_LEN,
        "tickers": tickers,
        "feature_names": data["feature_names"],
        "scaler_mean": data["scaler_mean"],
        "scaler_scale": data["scaler_scale"],
        "train_end_date": data["dates"][train_end - 1],
        "val_end_date": data["dates"][val_end - 1],
        "cost_rate": cost_rate,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "epochs": args.epochs,
    }
    torch.save(checkpoint, f"Trained_Models/spo_portfolio_model_{args.tag}.pt")
    print(f"\nSaved Results/test_outputs_{args.tag}.pt and Trained_Models/spo_portfolio_model_{args.tag}.pt")

    # ----------------------------
    # 5. Plot
    # ----------------------------
    plt.figure(figsize=(10, 5))
    plt.plot(equity_curve(test["net_returns"]), label=f"SPO LSTM (net {args.cost_bps:g} bps)", linewidth=2)
    plt.plot(equity_curve(ew_ret), label="Equal Weight", linestyle="--")
    plt.plot(equity_curve(spy_ret), label="SPY", linestyle=":")
    plt.title("Out-of-sample test period")
    plt.xlabel("Trading Days")
    plt.ylabel("Normalized Portfolio Value")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(f"Graphs/spo_vs_benchmark_{args.tag}.png", dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cost-bps", type=float, default=5.0, help="cost per unit L1 turnover, in bps")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag", type=str, default="v1")
    main(p.parse_args())
