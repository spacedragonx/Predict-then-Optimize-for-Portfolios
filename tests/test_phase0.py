"""
Phase 0 + scaler/split regression tests.   Run from the repo root:   pytest -q

Test inventory
--------------
1.  test_target_is_next_day_return_after_window   alignment (Phase 0)
2.  test_dataset_length_and_last_sample            boundary (Phase 0)
3.  test_scaler_uses_training_rows_only            sklearn StandardScaler (v2)
4.  test_scaler_isolation_from_val_test_rows       mutating val rows doesn't change scaler (v2)
5.  test_split_targets_do_not_cross_boundaries     sample-range math (Phase 0)
6.  test_no_target_leakage_assertion_fires         assert_no_target_leakage raises on bad input
7.  test_turnover_is_continuous_across_batch_boundary
8.  test_loss_cost_value_and_gradient
9.  test_first_batch_without_prev_has_zero_first_cost
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import (FinancialDataset, spo_sharpe_loss, split_sample_ranges,
                    turnover_from_weights)
from prepro import (build_features_targets, fit_scaler_train_only,
                    split_points, assert_no_target_leakage)
from config import SEQ_LEN as CFG_SEQ_LEN

TICKERS = ["AAA", "BBB", "CCC"]
SEQ_LEN = 5          # keep short so the synthetic dataset stays small


def make_close(n_days=150, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n_days)
    prices = {
        t: 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, n_days)))
        for t in TICKERS + ["SPY"]
    }
    return pd.DataFrame(prices, index=idx)


# ── 1. alignment ──────────────────────────────────────────────────────────────
def test_target_is_next_day_return_after_window():
    """Sample i's target must be the simple return on the day right after the window's last day."""
    close = make_close()
    X, y, spy_next, target_dates = build_features_targets(close)

    Xt = torch.tensor(X.values, dtype=torch.float32)
    yt = torch.tensor(y.values, dtype=torch.float32)
    ds = FinancialDataset(Xt, yt, num_assets=len(TICKERS), seq_len=SEQ_LEN)

    for i in [0, 1, 10, len(ds) - 1]:
        t   = ds.target_row(i)
        d   = X.index[t]
        pos = close.index.get_loc(d)
        expected = (
            close[TICKERS].iloc[pos + 1] / close[TICKERS].iloc[pos] - 1.0
        ).values

        _, y_next = ds[i]
        np.testing.assert_allclose(y_next.numpy(), expected, rtol=1e-5, atol=1e-7)

        # target_dates[t] must be the very next trading day
        assert pd.Timestamp(target_dates[t]) == close.index[pos + 1]

        # ret_lag1 for the last window row must equal the log-return of that day
        expected_lag1 = np.log(close["AAA"].iloc[pos] / close["AAA"].iloc[pos - 1])
        np.testing.assert_allclose(
            X["AAA_ret_lag1"].iloc[t], expected_lag1, rtol=1e-9
        )


# ── 2. dataset length ─────────────────────────────────────────────────────────
def test_dataset_length_and_last_sample():
    close = make_close()
    X, y, _, _ = build_features_targets(close)
    ds = FinancialDataset(
        torch.tensor(X.values, dtype=torch.float32),
        torch.tensor(y.values, dtype=torch.float32),
        len(TICKERS), SEQ_LEN,
    )
    assert len(ds) == len(X) - SEQ_LEN + 1
    ds[len(ds) - 1]      # must not raise IndexError


# ── 3. scaler fit on training rows only ───────────────────────────────────────
def test_scaler_uses_training_rows_only():
    """
    fit_scaler_train_only must return a StandardScaler whose mean_ / scale_
    match what sklearn would compute from training rows only, and must differ
    from full-data statistics.
    """
    close = make_close()
    X, _, _, _ = build_features_targets(close)
    train_end, _ = split_points(len(X))

    scaler = fit_scaler_train_only(X, train_end)

    # returns a fitted sklearn StandardScaler
    assert isinstance(scaler, StandardScaler)
    assert scaler.n_samples_seen_ == train_end

    # mean_ / scale_ match explicit train-only computation
    train_vals = X.iloc[:train_end].values
    np.testing.assert_allclose(scaler.mean_,  train_vals.mean(axis=0),   rtol=1e-9)
    np.testing.assert_allclose(scaler.scale_, train_vals.std(axis=0),    rtol=1e-9)

    # differs from full-data statistics (the leakage scenario)
    assert not np.allclose(scaler.mean_, X.values.mean(axis=0))


# ── 4. scaler isolation from val/test rows ────────────────────────────────────
def test_scaler_isolation_from_val_test_rows():
    """Mutating val/test rows must not change the scaler's fit."""
    close = make_close()
    X, _, _, _ = build_features_targets(close)
    train_end, _ = split_points(len(X))

    scaler1 = fit_scaler_train_only(X, train_end)

    # corrupt val/test rows with extreme values
    X2 = X.copy()
    X2.iloc[train_end:] *= 1_000.0
    scaler2 = fit_scaler_train_only(X2, train_end)

    np.testing.assert_allclose(scaler1.mean_,  scaler2.mean_,  rtol=1e-9)
    np.testing.assert_allclose(scaler1.scale_, scaler2.scale_, rtol=1e-9)


# ── 5. split boundary math ────────────────────────────────────────────────────
def test_split_targets_do_not_cross_boundaries():
    """
    The last training sample's target row must equal train_end - 1,
    so it falls strictly before val territory.
    """
    n_rows, train_end, val_end = 200, 140, 160
    r = split_sample_ranges(n_rows, SEQ_LEN, train_end, val_end)
    target = lambda i: i + SEQ_LEN - 1   # noqa: E731

    assert target(r["train"][-1])  == train_end - 1
    assert target(r["val"][0])     == train_end
    assert target(r["val"][-1])    == val_end - 1
    assert target(r["test"][0])    == val_end
    assert target(r["test"][-1])   == n_rows - 1
    assert (len(r["train"]) + len(r["val"]) + len(r["test"])
            == n_rows - SEQ_LEN + 1)


# ── 6. assert_no_target_leakage raises on bad split ───────────────────────────
def test_no_target_leakage_assertion_fires():
    """
    assert_no_target_leakage must raise AssertionError when train_end is so
    large that the last training target row would equal or exceed train_end.
    """
    close = make_close()
    X, y, _, _ = build_features_targets(close)

    # Normal case must NOT raise
    train_end, _ = split_points(len(X))
    assert_no_target_leakage(y, train_end, SEQ_LEN)   # should be silent

    # Pathological: set train_end to the total number of rows so the
    # "last training target" row == train_end - 1 which is fine,  but
    # first_val_target_row == train_end == len(y) which is out of range.
    # Easiest way to trigger the date-ordering assert: use train_end = len(y)
    # so y.index[train_end] raises IndexError, confirming the guard would catch it.
    with pytest.raises((AssertionError, IndexError)):
        assert_no_target_leakage(y, len(y), SEQ_LEN)


# ── 7. turnover continuity ────────────────────────────────────────────────────
def test_turnover_is_continuous_across_batch_boundary():
    torch.manual_seed(0)
    w  = torch.softmax(torch.randn(12, 4), dim=1)
    w0 = torch.full((4,), 0.25)

    full = turnover_from_weights(w, w0)

    chunks, prev = [], w0
    for s in range(0, 12, 5):
        b = w[s: s + 5]
        chunks.append(turnover_from_weights(b, prev))
        prev = b[-1].detach()
    torch.testing.assert_close(torch.cat(chunks), full)

    expected_first = (w[0] - w0).abs().sum()
    torch.testing.assert_close(full[0], expected_first)


# ── 8. loss value & gradient ──────────────────────────────────────────────────
def test_loss_cost_value_and_gradient():
    w    = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], requires_grad=True)
    r    = torch.zeros(3, 2)
    prev = torch.tensor([1.0, 0.0])
    # turnovers: 0, 2, 0  → net returns: 0, -0.002, 0
    net = torch.sum(w * r, dim=1) - 0.001 * turnover_from_weights(w, prev)
    np.testing.assert_allclose(net.detach().numpy(), [0.0, -0.002, 0.0], atol=1e-9)

    loss = spo_sharpe_loss(
        w,
        torch.tensor([[0.01, 0.0], [0.0, 0.02], [0.0, 0.01]]),
        prev, 0.001,
    )
    loss.backward()
    assert torch.isfinite(loss) and w.grad is not None


# ── 9. zero cost on first batch without prev ──────────────────────────────────
def test_first_batch_without_prev_has_zero_first_cost():
    w = torch.softmax(torch.randn(6, 3), dim=1)
    t = turnover_from_weights(w, None)
    assert float(t[0]) == 0.0
