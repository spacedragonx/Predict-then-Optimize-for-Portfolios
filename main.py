# ============================
# SPO LSTM Training Script  (v2 – config-driven, sklearn scaler)
# ============================
# All constants (paths, SEQ_LEN, HIDDEN_SIZE, …) come from config.py.
# The split (train_end, val_end) and scaler stats are loaded from the .pt
# file produced by prepro.py – they were computed there and are never
# recomputed here.
#
# Usage:
#   python main.py                           # defaults from config.py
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

from config import (DATA_PATH, SEQ_LEN, HIDDEN_SIZE, BATCH_SIZE,
                    LR, EPOCHS, COST_BPS)
from models import (FinancialDataset, PortfolioNet, spo_sharpe_loss,
                    split_sample_ranges, evaluate_sequence)
from metrics import equity_curve, summarize, format_row, HEADER


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def val_sharpe(model, dataset, rng, device, cost_rate) -> float:
    """Net daily Sharpe over a contiguous range (higher is better)."""
    out = evaluate_sequence(model, dataset, rng, device, cost_rate)
    r = out["net_returns"]
    return float(r.mean() / (r.std(ddof=1) + 1e-6))


def train_and_evaluate(cost_bps: float, seed: int, epochs: int, data: dict,
                       hidden_size: int = HIDDEN_SIZE, lr: float = LR,
                       batch_size: int = BATCH_SIZE, device: torch.device = None):
    """
    Train a single PortfolioNet on the provided preprocessed data dict and evaluate on test set.

    Parameters
    ----------
    cost_bps : float
        Transaction cost in basis points (e.g. 5.0).
    seed : int
        Random seed for reproducibility.
    epochs : int
        Number of training epochs.
    data : dict
        Preprocessed data dict (from prepro.py).
    hidden_size : int
        LSTM hidden dimension.
    lr : float
        Learning rate for Adam.
    batch_size : int
        Batch size for training.
    device : torch.device
        Device to use (defaults to cuda if available, else cpu).

    Returns
    -------
    dict
        weights: (T, A) numpy array
        asset_returns: (T, A) numpy array
        gross_returns: (T,) numpy array
        net_returns: (T,) numpy array
        turnover: (T,) numpy array
        dates: list of T str (target dates for test set)
        best_epoch: int
        val_score: float (best validation net Sharpe)
        best_state: dict of cloned model state tensors
        model: PortfolioNet loaded with best_state
        test_ranges: range of sample indices for test set
        dataset: FinancialDataset instance
    """
    set_seed(seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cost_rate = cost_bps / 10_000.0

    X, y         = data["X"], data["y"]
    tickers      = data["tickers"]
    target_dates = data["target_dates"]
    train_end    = data["train_end"]
    val_end      = data["val_end"]

    num_assets   = len(tickers)
    num_features = X.shape[1] // num_assets

    dataset = FinancialDataset(X, y, num_assets, seq_len=SEQ_LEN)
    ranges  = split_sample_ranges(len(X), SEQ_LEN, train_end, val_end)

    train_ds     = Subset(dataset, ranges["train"])
    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=False, drop_last=True)

    model     = PortfolioNet(num_assets, num_features,
                             hidden_size=hidden_size).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val, best_state, best_epoch = -np.inf, None, -1
    equal_w = torch.full((num_assets,), 1.0 / num_assets, device=device)

    for epoch in range(epochs):
        model.train()
        epoch_loss  = 0.0
        prev_weight = equal_w

        for X_seq, y_next in train_loader:
            X_seq, y_next = X_seq.to(device), y_next.to(device)
            optimizer.zero_grad()
            weights = model(X_seq)
            loss    = spo_sharpe_loss(weights, y_next, prev_weight, cost_rate)
            loss.backward()
            optimizer.step()
            prev_weight = weights[-1].detach()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        v        = val_sharpe(model, dataset, ranges["val"], device, cost_rate)

        if v > best_val:
            best_val, best_epoch = v, epoch + 1
            best_state = {k: t.detach().cpu().clone()
                          for k, t in model.state_dict().items()}

        if (epoch + 1) % 5 == 0 or epoch == 0 or epoch == epochs - 1:
            print(f"Epoch {epoch + 1:>2}/{epochs} | "
                  f"train neg-Sharpe: {avg_loss:.4f} | "
                  f"val net Sharpe: {v:.4f}")

    model.load_state_dict(best_state)

    test = evaluate_sequence(model, dataset, ranges["test"],
                             device, cost_rate)
    test_dates = [target_dates[dataset.target_row(i)] for i in ranges["test"]]

    return {
        "weights": test["weights"],
        "asset_returns": test["asset_returns"],
        "gross_returns": test["gross_returns"],
        "net_returns": test["net_returns"],
        "turnover": test["turnover"],
        "dates": test_dates,
        "best_epoch": best_epoch,
        "val_score": best_val,
        "best_state": best_state,
        "model": model,
        "dataset": dataset,
        "ranges": ranges,
        "cost_rate": cost_rate,
    }


def main(args) -> None:
    set_seed(args.seed)
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cost_rate = args.cost_bps / 10_000.0

    # ── 1. Load data ───────────────────────────────────────────────────────────
    data = torch.load(args.data_path, weights_only=True)
    X, y         = data["X"], data["y"]
    tickers      = data["tickers"]
    target_dates = data["target_dates"]
    train_end    = data["train_end"]
    val_end      = data["val_end"]

    # Print the split dates exactly as saved by prepro.py
    print("=" * 60)
    print(f"Data           : {args.data_path}")
    print(f"Split  (train) : rows 0–{train_end - 1}  "
          f"→ last training date  {data['train_last_date']}")
    print(f"Split  (val)   : rows {train_end}–{val_end - 1}  "
          f"→ last val date       {data['val_last_date']}")
    print(f"Split  (test)  : rows {val_end}–{len(X)-1}  "
          f"→ {data['test_first_date']} → {data['test_last_date']}")
    print(f"Scaler fit on  : {data['scaler_n_samples']} training rows  "
          f"(mean range [{data['scaler_mean'].min():.4f}, "
          f"{data['scaler_mean'].max():.4f}])")
    print("=" * 60)

    num_assets   = len(tickers)
    num_features = X.shape[1] // num_assets

    dataset = FinancialDataset(X, y, num_assets, seq_len=SEQ_LEN)
    ranges  = split_sample_ranges(len(X), SEQ_LEN, train_end, val_end)

    print(f"\nSamples  train={len(ranges['train'])}  "
          f"val={len(ranges['val'])}  test={len(ranges['test'])}")
    print(f"Test period (target dates): "
          f"{target_dates[dataset.target_row(ranges['test'][0])]} → "
          f"{target_dates[dataset.target_row(ranges['test'][-1])]}")

    print("\nStarting training…\n")
    res = train_and_evaluate(cost_bps=args.cost_bps, seed=args.seed,
                             epochs=args.epochs, data=data,
                             hidden_size=HIDDEN_SIZE, lr=LR,
                             batch_size=BATCH_SIZE, device=device)

    best_epoch = res["best_epoch"]
    best_val   = res["val_score"]
    best_state = res["best_state"]
    test_dates = res["dates"]

    print(f"\nBest validation epoch : {best_epoch}  "
          f"(val net Sharpe {best_val:.4f})")

    # ── 3. Backtest (test set, net of costs) ───────────────────────────────────
    spy_ret    = data["spy_y"][
                     [dataset.target_row(i) for i in ranges["test"]]
                 ].numpy()
    ew_ret     = res["asset_returns"].mean(axis=1)

    print("\n" + HEADER)
    print(format_row("SPO (gross)",
                     summarize(res["gross_returns"], res["turnover"])))
    print(format_row(f"SPO (net {args.cost_bps:g} bps)",
                     summarize(res["net_returns"], res["turnover"])))
    print(format_row("Equal weight (daily rebal.)", summarize(ew_ret)))
    print(format_row("SPY buy & hold",              summarize(spy_ret)))

    # ── 4. Save results + model checkpoint ────────────────────────────────────
    results = {
        "dates":              test_dates,
        "tickers":            tickers,
        "weights":            res["weights"],
        "asset_returns":      res["asset_returns"],
        "gross_returns":      res["gross_returns"],
        "net_returns":        res["net_returns"],
        "turnover":           res["turnover"],
        "benchmark_returns":  ew_ret,
        "spy_returns":        spy_ret,
        "cost_rate":          cost_rate,
    }
    torch.save(results, f"Results/test_outputs_{args.tag}.pt")

    checkpoint = {
        "model_state_dict": best_state,
        "num_assets":       num_assets,
        "num_features":     num_features,
        "hidden_size":      HIDDEN_SIZE,
        "seq_len":          SEQ_LEN,
        "tickers":          tickers,
        "feature_names":    data["feature_names"],
        # scaler – from the .pt, not recomputed
        "scaler_mean":      data["scaler_mean"],
        "scaler_scale":     data["scaler_scale"],
        # split dates – human-readable
        "train_last_date":  data["train_last_date"],
        "val_last_date":    data["val_last_date"],
        "test_first_date":  data["test_first_date"],
        "test_last_date":   data["test_last_date"],
        # run metadata
        "cost_rate":        cost_rate,
        "seed":             args.seed,
        "best_epoch":       best_epoch,
        "epochs":           args.epochs,
    }
    torch.save(checkpoint, f"Trained_Models/spo_portfolio_model_{args.tag}.pt")
    print(f"\nSaved Results/test_outputs_{args.tag}.pt  and  "
          f"Trained_Models/spo_portfolio_model_{args.tag}.pt")

    # ── 5. Plot ────────────────────────────────────────────────────────────────
    plt.figure(figsize=(10, 5))
    plt.plot(equity_curve(res["net_returns"]),
             label=f"SPO LSTM (net {args.cost_bps:g} bps)", linewidth=2)
    plt.plot(equity_curve(ew_ret),  label="Equal Weight",  linestyle="--")
    plt.plot(equity_curve(spy_ret), label="SPY",           linestyle=":")
    plt.title(f"Out-of-sample test period  "
              f"({data['test_first_date']} → {data['test_last_date']})")
    plt.xlabel("Trading Days")
    plt.ylabel("Normalised Portfolio Value")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(f"Graphs/spo_vs_benchmark_{args.tag}.png",
                dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Plot saved → Graphs/spo_vs_benchmark_{args.tag}.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-path",  default=DATA_PATH,
                   help="path to .pt data file from prepro.py")
    p.add_argument("--cost-bps",   type=float, default=COST_BPS,
                   help="cost per unit L1 turnover in bps (default from config.py)")
    p.add_argument("--epochs",     type=int,   default=EPOCHS)
    p.add_argument("--seed",       type=int,   default=42)
    p.add_argument("--tag",        type=str,   default="v2")
    main(p.parse_args())
