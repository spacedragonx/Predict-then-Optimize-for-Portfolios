"""
diagnose_stage1.py – Diagnostic investigation of ReturnPredictor MSE vs Naive baselines.

DIAGNOSTICS ONLY. Does not modify model code, training code, artifacts, or git state.
"""

import sys
import os
import random
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from scipy.stats import spearmanr
import pytest

from config import DATA_PATH, SEQ_LEN, HIDDEN_SIZE, BATCH_SIZE, LR
from models import FinancialDataset, split_sample_ranges
from baselines import (
    ReturnPredictor,
    train_return_predictor,
    train_ridge_predictor,
    train_shrunk_lstm,
    _predict_sequence,
    stage1_diagnostics,
    print_diagnostics,
    _set_seed,
)


def load_data():
    return torch.load(DATA_PATH, weights_only=True)


# ---------------------------------------------------------------------------
# Check 1: Validation vs test MSE
# ---------------------------------------------------------------------------
def check_1_splits_mse(data, res42):
    print("\n" + "=" * 70)
    print("CHECK 1: Validation vs Test MSE (Calibrated LSTM Seed 42)")
    print("=" * 70)

    dataset = res42["dataset"]
    ranges = res42["ranges"]
    model = res42["model"]
    device = torch.device("cpu")
    t_mean = res42["target_mean"]
    t_std = res42["target_std"]

    splits_data = {}
    for split_name in ["train", "val", "test"]:
        pred, real = _predict_sequence(model, dataset, ranges[split_name], device,
                                       target_mean=t_mean, target_std=t_std)
        splits_data[split_name] = (pred, real)

    train_real = splits_data["train"][1]
    train_mean = train_real.mean(axis=0)

    header = f"{'Split':<8} {'Model MSE':>14} {'Zero MSE':>14} {'Train-Mean MSE':>16} {'Ratio (M/Z)':>12}"
    print(header)
    print("-" * 68)

    for split_name in ["train", "val", "test"]:
        pred, real = splits_data[split_name]
        T, A = real.shape
        model_mse = float(np.mean((pred - real) ** 2))
        zero_mse = float(np.mean(real ** 2))
        tm_pred = np.broadcast_to(train_mean, (T, A))
        tm_mse = float(np.mean((tm_pred - real) ** 2))
        ratio = model_mse / zero_mse
        print(f"{split_name:<8} {model_mse:14.6e} {zero_mse:14.6e} {tm_mse:16.6e} {ratio:12.3f}")

    return splits_data, train_mean


# ---------------------------------------------------------------------------
# Check 2: Per-epoch curve
# ---------------------------------------------------------------------------
def check_2_per_epoch_curve(data, seed=42, max_epochs=40, patience=10):
    print("\n" + "=" * 70)
    print("CHECK 2: Per-Epoch Learning Curve (Standardized Targets, Small Head Init, Dropout, Weight Decay)")
    print("=" * 70)

    _set_seed(seed)
    device = torch.device("cpu")

    X, y = data["X"], data["y"]
    num_assets = len(data["tickers"])
    num_features = X.shape[1] // num_assets

    dataset = FinancialDataset(X, y, num_assets, seq_len=SEQ_LEN)
    ranges = split_sample_ranges(len(X), SEQ_LEN, data["train_end"], data["val_end"])

    train_target_rows = [dataset.target_row(i) for i in ranges["train"]]
    y_train = y[train_target_rows]
    target_mean_t = y_train.mean(dim=0, keepdim=True)
    target_std_t = y_train.std(dim=0, keepdim=True)
    target_std_t = torch.clamp(target_std_t, min=1e-8)

    target_mean_dev = target_mean_t.to(device)
    target_std_dev = target_std_t.to(device)
    t_mean_np = target_mean_t.squeeze(0).numpy().astype(np.float64)
    t_std_np = target_std_t.squeeze(0).numpy().astype(np.float64)

    train_ds = Subset(dataset, ranges["train"])
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=True)

    model = ReturnPredictor(num_assets, num_features, hidden_size=HIDDEN_SIZE, dropout=0.2).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    mse_loss = nn.MSELoss()

    def eval_epoch():
        t_pred, t_real = _predict_sequence(model, dataset, ranges["train"], device,
                                           target_mean=t_mean_np, target_std=t_std_np)
        v_pred, v_real = _predict_sequence(model, dataset, ranges["val"], device,
                                           target_mean=t_mean_np, target_std=t_std_np)
        te_pred, te_real = _predict_sequence(model, dataset, ranges["test"], device,
                                            target_mean=t_mean_np, target_std=t_std_np)

        t_mse = float(np.mean((t_pred - t_real) ** 2))
        v_mse = float(np.mean((v_pred - v_real) ** 2))
        te_mse = float(np.mean((te_pred - te_real) ** 2))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ics = [spearmanr(v_pred[t], v_real[t]).statistic for t in range(len(v_pred))]
        valid_ics = [ic for ic in ics if not np.isnan(ic)]
        val_ic = float(np.mean(valid_ics)) if valid_ics else float("nan")

        v_std = float(v_pred.std())
        return t_mse, v_mse, te_mse, val_ic, v_std

    header = f"{'Epoch':<6} {'Train MSE':>12} {'Val MSE':>12} {'Test MSE':>12} {'Val Rank IC':>12} {'Val Pred Std':>13}"
    print(header)
    print("-" * 70)

    # Epoch 0 (untrained)
    t0, v0, te0, ic0, std0 = eval_epoch()
    print(f"{0:<6} {t0:12.6e} {v0:12.6e} {te0:12.6e} {ic0:12.4f} {std0:13.6f}")

    best_val_mse = v0
    best_epoch = 0
    epochs_no_imp = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for X_seq, y_next in train_loader:
            y_next_std = (y_next.to(device) - target_mean_dev) / target_std_dev
            optimizer.zero_grad()
            loss = mse_loss(model(X_seq.to(device)), y_next_std)
            loss.backward()
            optimizer.step()

        t_m, v_m, te_m, ic_m, std_m = eval_epoch()
        if v_m < best_val_mse:
            best_val_mse = v_m
            best_epoch = epoch
            epochs_no_imp = 0
            marker = " *"
        else:
            epochs_no_imp += 1
            marker = ""

        if epoch <= 15 or epoch % 5 == 0 or marker or epochs_no_imp >= patience:
            print(f"{epoch:<6} {t_m:12.6e} {v_m:12.6e} {te_m:12.6e} {ic_m:12.4f} {std_m:13.6f}{marker}")

        if epochs_no_imp >= patience:
            print(f"Early stopping triggered at epoch {epoch} (patience {patience} reached).")
            break

    print(f"\nSelected Epoch by Validation MSE: Epoch {best_epoch} (Val MSE = {best_val_mse:.6e})")
    print(f"Epoch 0 Prediction Std: {std0:.6e}")


# ---------------------------------------------------------------------------
# Check 3: Prediction scale & variance decomposition
# ---------------------------------------------------------------------------
def check_3_prediction_scale(splits_data):
    print("\n" + "=" * 70)
    print("CHECK 3: Prediction Scale & Variance Decomposition (Val vs Test)")
    print("=" * 70)

    header = f"{'Split':<6} {'Pred Mean':>12} {'Real Mean':>12} {'Pred Std':>12} {'Real Std':>12} {'Std Ratio':>10}"
    print(header)
    print("-" * 68)

    for split_name in ["val", "test"]:
        pred, real = splits_data[split_name]
        p_mean = float(pred.mean())
        r_mean = float(real.mean())
        p_std = float(pred.std())
        r_std = float(real.std())
        ratio = p_std / r_std if r_std > 0 else 0.0
        print(f"{split_name:<6} {p_mean:12.6e} {r_mean:12.6e} {p_std:12.6e} {r_std:12.6e} {ratio:10.3f}")

    print("\nVariance Decomposition of Predictions:")
    print(f"{'Split':<6} {'Total Var':>12} {'Cross-Sec Var':>14} {'Time-Ser Var':>14} {'% Cross-Sec':>12} {'% Time-Ser':>12}")
    print("-" * 72)

    for split_name in ["val", "test"]:
        pred, _ = splits_data[split_name]
        total_var = float(np.var(pred))
        daily_mkt = pred.mean(axis=1)
        time_var = float(np.var(daily_mkt))
        cross_var = float(np.mean(np.var(pred, axis=1)))
        pct_cross = (cross_var / total_var) * 100.0 if total_var > 0 else 0.0
        pct_time = (time_var / total_var) * 100.0 if total_var > 0 else 0.0
        print(f"{split_name:<6} {total_var:12.6e} {cross_var:14.6e} {time_var:14.6e} {pct_cross:11.1f}% {pct_time:11.1f}%")


# ---------------------------------------------------------------------------
# Check 4: Output bias
# ---------------------------------------------------------------------------
def check_4_output_bias(splits_data):
    print("\n" + "=" * 70)
    print("CHECK 4: Output Bias & De-biased MSE")
    print("=" * 70)

    header = f"{'Split':<6} {'Pred Mean':>12} {'Real Mean':>12} {'Bias (P - R)':>14} {'Raw MSE':>12} {'De-biased MSE':>14} {'Gap Closed %':>13}"
    print(header)
    print("-" * 88)

    for split_name in ["val", "test"]:
        pred, real = splits_data[split_name]
        p_mean = float(pred.mean())
        r_mean = float(real.mean())
        bias = p_mean - r_mean
        raw_mse = float(np.mean((pred - real) ** 2))
        zero_mse = float(np.mean(real ** 2))

        pred_debiased = pred - bias
        debiased_mse = float(np.mean((pred_debiased - real) ** 2))

        gap_closed = (raw_mse - debiased_mse) / (raw_mse - zero_mse) * 100.0 if raw_mse != zero_mse else 0.0
        print(f"{split_name:<6} {p_mean:12.6e} {r_mean:12.6e} {bias:14.6e} {raw_mse:12.6e} {debiased_mse:14.6e} {gap_closed:12.1f}%")


# ---------------------------------------------------------------------------
# Check 5: Shrinkage test
# ---------------------------------------------------------------------------
def check_5_shrinkage_test(splits_data):
    print("\n" + "=" * 70)
    print("CHECK 5: Shrinkage Test (k * prediction)")
    print("=" * 70)

    v_pred, v_real = splits_data["val"]
    te_pred, te_real = splits_data["test"]

    k_grid = [0.0, 0.05, 0.1, 0.25, 0.5, 1.0]

    header = f"{'k':<6} {'Val MSE':>14} {'Test MSE':>14} {'Test MSE / Zero':>16}"
    print(header)
    print("-" * 52)

    val_mses = {}
    test_mses = {}
    te_zero_mse = float(np.mean(te_real ** 2))

    for k in k_grid:
        v_mse = float(np.mean((k * v_pred - v_real) ** 2))
        te_mse = float(np.mean((k * te_pred - te_real) ** 2))
        val_mses[k] = v_mse
        test_mses[k] = te_mse
        ratio = te_mse / te_zero_mse
        print(f"{k:<6.2f} {v_mse:14.6e} {te_mse:14.6e} {ratio:16.3f}")

    best_k = min(val_mses, key=val_mses.get)
    print(f"\nOptimal k on Validation set : k = {best_k:.2f} (Val MSE = {val_mses[best_k]:.6e})")
    print(f"Test MSE at optimal Val k   : {test_mses[best_k]:.6e} (vs Zero MSE = {te_zero_mse:.6e})")


# ---------------------------------------------------------------------------
# Check 6: Alignment sanity
# ---------------------------------------------------------------------------
def check_6_alignment_sanity(data, res42):
    print("\n" + "=" * 70)
    print("CHECK 6: Alignment Sanity & Independent Return Cross-Check")
    print("=" * 70)

    dataset = res42["dataset"]
    ranges = res42["ranges"]
    test_range = list(ranges["test"])
    target_dates = data["target_dates"]
    dates = data["dates"]
    tickers = data["tickers"]

    art_df = None
    if os.path.exists("artifacts/asset_returns.csv"):
        art_df = pd.read_csv("artifacts/asset_returns.csv")

    rng = random.Random(42)
    sample_indices = rng.sample(test_range, 3)

    print(f"{'Sample idx':<10} {'Window End Row':<15} {'Window Last Date':<17} {'Target Date':<14} {'Match asset_returns.csv?'}")
    print("-" * 80)

    for s_idx in sample_indices:
        last_row = dataset.target_row(s_idx)
        last_date = dates[last_row]
        t_date = target_dates[last_row]

        _, y_target = dataset[s_idx]
        y_target_np = y_target.numpy()

        match_str = "N/A"
        if art_df is not None:
            row_match = art_df[art_df["date"] == t_date]
            if len(row_match) > 0:
                ret_from_art = row_match[tickers].values[0]
                diff = np.max(np.abs(y_target_np - ret_from_art))
                match_str = f"YES (max diff={diff:.1e})"
            else:
                match_str = "Date not in CSV"

        print(f"{s_idx:<10} {last_row:<15} {last_date:<17} {t_date:<14} {match_str}")

    print("\nRunning tests/test_phase2_part_b.py::TestAlignmentAndShapes...")
    retcode = pytest.main(["-q", "tests/test_phase2_part_b.py::TestAlignmentAndShapes"])
    status = "PASSED" if retcode == 0 else f"FAILED (code {retcode})"
    print(f"Alignment Unit Test Status: {status}")


# ---------------------------------------------------------------------------
# Check 7: Regime shift
# ---------------------------------------------------------------------------
def check_7_regime_shift(splits_data):
    print("\n" + "=" * 70)
    print("CHECK 7: Regime Shift (Realized Returns & Model Ratio per Split)")
    print("=" * 70)

    header = f"{'Split':<8} {'Real Mean':>14} {'Real Std':>14} {'Zero MSE':>14} {'Model MSE':>14} {'Model / Zero':>14}"
    print(header)
    print("-" * 80)

    for split_name in ["train", "val", "test"]:
        pred, real = splits_data[split_name]
        r_mean = float(real.mean())
        r_std = float(real.std())
        zero_mse = float(np.mean(real ** 2))
        model_mse = float(np.mean((pred - real) ** 2))
        ratio = model_mse / zero_mse
        print(f"{split_name:<8} {r_mean:14.6e} {r_std:14.6e} {zero_mse:14.6e} {model_mse:14.6e} {ratio:14.3f}")


# ---------------------------------------------------------------------------
# Check 8: Seed variation
# ---------------------------------------------------------------------------
def check_8_seed_variation(data):
    print("\n" + "=" * 70)
    print("CHECK 8: Seed Variation across Seeds 1, 2, 3")
    print("=" * 70)

    seeds = [1, 2, 3]
    records = []

    for s in seeds:
        res = train_return_predictor(data, seed=s, epochs=50, patience=10, verbose=False)
        v_mse = float(np.mean((res["val_pred"] - res["val_realized"]) ** 2))
        te_mse = float(np.mean((res["test_pred"] - res["test_realized"]) ** 2))
        v_std = float(res["val_pred"].std())
        te_std = float(res["test_pred"].std())
        records.append({
            "seed": s,
            "best_epoch": res["best_epoch"],
            "total_epochs": res["total_epochs"],
            "val_mse": v_mse,
            "test_mse": te_mse,
            "val_std": v_std,
            "test_std": te_std,
            "best_k": res["best_k"],
        })

    header = f"{'Seed':<6} {'Best/Total':<12} {'Val MSE':>14} {'Test MSE':>14} {'Val Pred Std':>14} {'Best k':>8}"
    print(header)
    print("-" * 72)
    for r in records:
        ep_str = f"{r['best_epoch']}/{r['total_epochs']}"
        print(f"{r['seed']:<6} {ep_str:<12} {r['val_mse']:14.6e} {r['test_mse']:14.6e} {r['val_std']:14.6e} {r['best_k']:8.2f}")

    val_mses = [r["val_mse"] for r in records]
    test_mses = [r["test_mse"] for r in records]
    val_stds = [r["val_std"] for r in records]
    test_stds = [r["test_std"] for r in records]

    print("\nSummary Across Seeds (1, 2, 3):")
    print(f"Val MSE       : mean = {np.mean(val_mses):.6e}, range = [{np.min(val_mses):.6e}, {np.max(val_mses):.6e}]")
    print(f"Test MSE      : mean = {np.mean(test_mses):.6e}, range = [{np.min(test_mses):.6e}, {np.max(test_mses):.6e}]")
    print(f"Val Pred Std  : mean = {np.mean(val_stds):.6e}, range = [{np.min(val_stds):.6e}, {np.max(val_stds):.6e}]")
    print(f"Test Pred Std : mean = {np.mean(test_stds):.6e}, range = [{np.min(test_stds):.6e}, {np.max(test_stds):.6e}]")


# ---------------------------------------------------------------------------
# Extra Predictors Check: Ridge & Shrunk-LSTM
# ---------------------------------------------------------------------------
def check_extra_predictors(data, res42):
    print("\n" + "=" * 70)
    print("ALL PREDICTORS COMPARISON (Test Set Diagnostics)")
    print("=" * 70)

    print("Fitting RidgePredictor on flattened last-day features (tuning alpha on val)...")
    res_ridge = train_ridge_predictor(data, verbose=True)

    test_real = res42["test_realized"]
    train_real = [res42["dataset"][i][1].numpy() for i in res42["ranges"]["train"]]
    train_real = np.array(train_real)

    all_preds = {
        "lstm": res42["test_pred"],
        "shrunk_lstm": res42["test_pred_shrunk"],
        "ridge": res_ridge["test_pred"],
    }

    diag = stage1_diagnostics(all_preds, test_real, train_realized=train_real)
    print_diagnostics(diag, title="Stage-1 Diagnostics: Calibrated LSTM, Shrunk LSTM, Ridge vs Baselines")

    val_real = res42["val_realized"]
    val_zero_mse = float(np.mean(val_real ** 2))
    val_tm = train_real.mean(axis=0)
    val_tm_mse = float(np.mean((np.broadcast_to(val_tm, val_real.shape) - val_real) ** 2))

    print("Validation Set MSE Comparison:")
    print(f"  Zero Predictor Val MSE        : {val_zero_mse:.6e}")
    print(f"  Train-Mean Predictor Val MSE  : {val_tm_mse:.6e}")
    print(f"  LSTM (raw) Val MSE            : {res42['best_val_mse']:.6e} (Selected Epoch: {res42['best_epoch']}/{res42['total_epochs']})")
    print(f"  Shrunk LSTM Val MSE           : {res42['best_val_mse_shrunk']:.6e} (Chosen k: {res42['best_k']:.2f})")
    print(f"  Ridge Predictor Val MSE       : {res_ridge['best_val_mse']:.6e} (Chosen alpha: {res_ridge['best_alpha']:g})")


# ---------------------------------------------------------------------------
# Main Execution
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("STAGE-1 CALIBRATED DIAGNOSTICS")
    print("=" * 70)

    data = load_data()

    print("Training calibrated model for Seed 42 (epochs=100, patience=10)...")
    res42 = train_return_predictor(data, seed=42, epochs=100, patience=10, verbose=False)

    # Check 1
    splits_data, train_mean = check_1_splits_mse(data, res42)

    # Check 2
    check_2_per_epoch_curve(data, seed=42, max_epochs=40, patience=10)

    # Check 3
    check_3_prediction_scale(splits_data)

    # Check 4
    check_4_output_bias(splits_data)

    # Check 5
    check_5_shrinkage_test(splits_data)

    # Check 6
    check_6_alignment_sanity(data, res42)

    # Check 7
    check_7_regime_shift(splits_data)

    # Check 8
    check_8_seed_variation(data)

    # Extra predictors
    check_extra_predictors(data, res42)


if __name__ == "__main__":
    main()
