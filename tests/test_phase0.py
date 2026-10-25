"""
Phase 0 regression tests.  Run from the repo root:   pytest -q
"""

import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import (FinancialDataset, spo_sharpe_loss, split_sample_ranges,
                    turnover_from_weights)
from prepro import build_features_targets, fit_scaler_train_only, split_points

TICKERS = ["AAA", "BBB", "CCC"]
SEQ_LEN = 5


def make_close(n_days=150, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n_days)
    data = {}
    for t in TICKERS + ["SPY"]:
        data[t] = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, n_days)))
    return pd.DataFrame(data, index=idx)


def test_target_is_next_day_return_after_window():
    """Sample i's target must be the return on the day right after the window's last day."""
    close = make_close()
    X, y, spy_next, target_dates = build_features_targets(close)

    Xt = torch.tensor(X.values, dtype=torch.float32)
    yt = torch.tensor(y.values, dtype=torch.float32)
    ds = FinancialDataset(Xt, yt, num_assets=len(TICKERS), seq_len=SEQ_LEN)

    for i in [0, 1, 10, len(ds) - 1]:
        t = ds.target_row(i)                        # last row of the window
        d = X.index[t]
        pos = close.index.get_loc(d)
        expected = (close[TICKERS].iloc[pos + 1] / close[TICKERS].iloc[pos] - 1.0).values

        _, y_next = ds[i]
        np.testing.assert_allclose(y_next.numpy(), expected, rtol=1e-5, atol=1e-7)

        # the stored target date is exactly the next trading day
        assert pd.Timestamp(target_dates[t]) == close.index[pos + 1]

        # features of the last window row end at day d (no future info): ret_lag1 = return of day d
        expected_lag1 = np.log(close["AAA"].iloc[pos] / close["AAA"].iloc[pos - 1])
        np.testing.assert_allclose(X["AAA_ret_lag1"].iloc[t], expected_lag1, rtol=1e-9)


def test_dataset_length_and_last_sample():
    close = make_close()
    X, y, _, _ = build_features_targets(close)
    ds = FinancialDataset(torch.tensor(X.values, dtype=torch.float32),
                          torch.tensor(y.values, dtype=torch.float32), len(TICKERS), SEQ_LEN)
    assert len(ds) == len(X) - SEQ_LEN + 1
    ds[len(ds) - 1]                                  # must not raise IndexError


def test_scaler_uses_training_rows_only():
    close = make_close()
    X, _, _, _ = build_features_targets(close)
    train_end, _ = split_points(len(X))

    mean, scale = fit_scaler_train_only(X, train_end)
    np.testing.assert_allclose(mean, X.iloc[:train_end].values.mean(axis=0))
    assert not np.allclose(mean, X.values.mean(axis=0))          # differs from full-data stats

    # changing val/test rows must not change the scaler
    X2 = X.copy()
    X2.iloc[train_end:] = X2.iloc[train_end:] * 100.0
    mean2, scale2 = fit_scaler_train_only(X2, train_end)
    np.testing.assert_allclose(mean, mean2)
    np.testing.assert_allclose(scale, scale2)


def test_split_targets_do_not_cross_boundaries():
    n_rows, train_end, val_end = 200, 140, 160
    r = split_sample_ranges(n_rows, SEQ_LEN, train_end, val_end)
    t = lambda i: i + SEQ_LEN - 1                    # window-end row == target row index
    assert t(r["train"][-1]) == train_end - 1
    assert t(r["val"][0]) == train_end and t(r["val"][-1]) == val_end - 1
    assert t(r["test"][0]) == val_end and t(r["test"][-1]) == n_rows - 1
    assert len(r["train"]) + len(r["val"]) + len(r["test"]) == n_rows - SEQ_LEN + 1


def test_turnover_is_continuous_across_batch_boundary():
    torch.manual_seed(0)
    w = torch.softmax(torch.randn(12, 4), dim=1)
    w0 = torch.full((4,), 0.25)

    full = turnover_from_weights(w, w0)

    # same sequence split into batches of 5, carrying the last weight forward
    chunks, prev = [], w0
    for s in range(0, 12, 5):
        b = w[s:s + 5]
        chunks.append(turnover_from_weights(b, prev))
        prev = b[-1].detach()
    torch.testing.assert_close(torch.cat(chunks), full)

    # hand-checked value: row 0 vs initial weights
    expected_first = (w[0] - w0).abs().sum()
    torch.testing.assert_close(full[0], expected_first)


def test_loss_cost_value_and_gradient():
    # constant returns of 0 -> net return is exactly -cost * turnover
    w = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], requires_grad=True)
    r = torch.zeros(3, 2)
    prev = torch.tensor([1.0, 0.0])
    # turnovers: |w0-prev|=0, |w1-w0|=2, |w2-w1|=0
    gross = torch.sum(w * r, dim=1)
    net = gross - 0.001 * turnover_from_weights(w, prev)
    np.testing.assert_allclose(net.detach().numpy(), [0.0, -0.002, 0.0], atol=1e-9)

    loss = spo_sharpe_loss(w, torch.tensor([[0.01, 0.0], [0.0, 0.02], [0.0, 0.01]]), prev, 0.001)
    loss.backward()
    assert torch.isfinite(loss) and w.grad is not None


def test_first_batch_without_prev_has_zero_first_cost():
    w = torch.softmax(torch.randn(6, 3), dim=1)
    t = turnover_from_weights(w, None)
    assert float(t[0]) == 0.0
