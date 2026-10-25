"""Performance metrics for daily return series (simple returns)."""

import numpy as np

TRADING_DAYS = 252


def equity_curve(returns):
    return np.cumprod(1.0 + np.asarray(returns, dtype=np.float64))


def max_drawdown(returns):
    curve = equity_curve(returns)
    peak = np.maximum.accumulate(curve)
    return float(np.min(curve / peak - 1.0))


def summarize(returns, turnover=None):
    """Annualised stats for a daily simple-return series. turnover: daily L1 turnover (optional)."""
    r = np.asarray(returns, dtype=np.float64)
    n = len(r)
    total = equity_curve(r)[-1]
    ann_ret = total ** (TRADING_DAYS / n) - 1.0
    ann_vol = r.std(ddof=1) * np.sqrt(TRADING_DAYS)
    sharpe = r.mean() / (r.std(ddof=1) + 1e-12) * np.sqrt(TRADING_DAYS)

    downside = np.minimum(r, 0.0)
    downside_dev = np.sqrt(np.mean(downside ** 2)) + 1e-12
    sortino = r.mean() / downside_dev * np.sqrt(TRADING_DAYS)

    out = {
        "ann_return": float(ann_ret),
        "ann_vol": float(ann_vol),
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "max_drawdown": max_drawdown(r),
        "total_return": float(total - 1.0),
    }
    if turnover is not None:
        out["annual_turnover"] = float(np.mean(turnover) * TRADING_DAYS)
    return out


def format_row(name, s):
    to = f"{s['annual_turnover']:8.1f}x" if "annual_turnover" in s else "       - "
    return (f"{name:<34}{s['ann_return'] * 100:8.1f}%{s['sharpe']:8.2f}{s['sortino']:8.2f}"
            f"{s['max_drawdown'] * 100:9.1f}%{to}")


HEADER = f"{'Strategy':<34}{'AnnRet':>9}{'Sharpe':>8}{'Sortino':>8}{'MaxDD':>10}{'AnnTurnover':>12}"
