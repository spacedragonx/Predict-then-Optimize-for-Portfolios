"""
Statistics helpers for the dashboard (numpy only).

All inputs are daily SIMPLE returns. Annualisation uses 252 trading days.
"""

import numpy as np

TRADING_DAYS = 252


def sharpe_ratio(returns):
    r = np.asarray(returns, dtype=np.float64)
    if len(r) < 2:
        return float("nan")
    sd = r.std(ddof=1)
    if sd <= 0:
        return float("nan")
    return float(r.mean() / sd * np.sqrt(TRADING_DAYS))


def max_drawdown(returns):
    r = np.asarray(returns, dtype=np.float64)
    curve = np.concatenate([[1.0], np.cumprod(1.0 + r)])
    peak = np.maximum.accumulate(curve)
    return float(np.min(curve / peak - 1.0))


def summarize(net, turnover=None, initial_capital=10_000.0):
    """Annualised statistics for a daily net-return series."""
    r = np.asarray(net, dtype=np.float64)
    n = len(r)
    if n == 0:
        raise ValueError("empty return series")

    total = float(np.prod(1.0 + r))
    ann_return = total ** (TRADING_DAYS / n) - 1.0 if total > 0 else -1.0
    ann_vol = float(r.std(ddof=1) * np.sqrt(TRADING_DAYS)) if n > 1 else float("nan")

    downside = np.minimum(r, 0.0)
    dd_dev = float(np.sqrt(np.mean(downside ** 2)))
    sortino = float(r.mean() / dd_dev * np.sqrt(TRADING_DAYS)) if dd_dev > 0 else float("nan")

    out = {
        "ann_return": float(ann_return),
        "ann_vol": ann_vol,
        "sharpe": sharpe_ratio(r),
        "sortino": sortino,
        "max_drawdown": max_drawdown(r),
        "total_return": total - 1.0,
        "final_value": float(initial_capital * total),
        "n_days": n,
    }
    if turnover is not None:
        out["annual_turnover"] = float(np.mean(np.asarray(turnover, dtype=np.float64)) * TRADING_DAYS)
    return out


def cumulative_fees(net, turnover, fee_bps, initial_capital):
    """Currency paid in fees: fee rate x turnover x portfolio value at the start of each day."""
    net = np.asarray(net, dtype=np.float64)
    to = np.asarray(turnover, dtype=np.float64)
    values = initial_capital * np.cumprod(1.0 + net)
    prev = np.concatenate([[initial_capital], values[:-1]])
    return float(np.sum(prev * (fee_bps / 10_000.0) * to))


def _sharpe_rows(X):
    sd = X.std(axis=1, ddof=1)
    m = X.mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(sd > 0, m / sd * np.sqrt(TRADING_DAYS), np.nan)
    return out


def block_bootstrap_sharpe_diff(x, y, block=10, n_boot=2000, seed=42, ci=90):
    """
    Paired moving-block bootstrap of Sharpe(x) - Sharpe(y).

    The SAME resampled day indices are used for both series, which preserves
    their cross-correlation; blocks preserve short-range autocorrelation.
    Returns point estimate, bootstrap mean and the central `ci`% interval.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError("x and y must have the same length")
    n = len(x)
    nan = float("nan")
    if n < 20:
        return {"point": nan, "mean": nan, "lo": nan, "hi": nan,
                "n_boot": n_boot, "block": block, "ci": ci, "n": n}

    block = int(min(block, n))
    n_blocks = int(np.ceil(n / block))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n]

    diffs = _sharpe_rows(x[idx]) - _sharpe_rows(y[idx])
    alpha = (100.0 - ci) / 2.0
    lo, hi = np.nanpercentile(diffs, [alpha, 100.0 - alpha])
    return {
        "point": sharpe_ratio(x) - sharpe_ratio(y),
        "mean": float(np.nanmean(diffs)),
        "lo": float(lo),
        "hi": float(hi),
        "n_boot": n_boot,
        "block": block,
        "ci": ci,
        "n": n,
    }
