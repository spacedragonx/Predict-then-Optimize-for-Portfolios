"""
Data layer for the dashboard. Pure functions over the artifacts/ folder
(pandas + numpy only; no torch, no sklearn, no raw prices).

Every strategy is re-costed from its stored weights at ONE evaluation fee with
app_data.recost (drift-aware turnover), so comparisons are always like-for-like.
"""

import re
from functools import lru_cache

import numpy as np
import pandas as pd

from app_data import load_artifacts, recost
from . import claims, stats

FEE_GRID_DISPLAY = tuple(range(0, 51, 5))

NAME_LABELS = {
    "equal_weight": "Equal weight (daily rebalanced)",
    "spy": "SPY buy & hold",
    "invvol": "Inverse volatility",
    "minvar": "Minimum variance",
    "twostage_naive": "Two-stage naive (LSTM forecast → Markowitz)",
    "twostage_tuned": "Two-stage tuned (LSTM forecast → Markowitz)",
    "twostage_trainmean": "Markowitz on historical-mean forecast",
}
ORDER_NAMED = ["invvol", "minvar", "twostage_naive", "twostage_tuned", "twostage_trainmean"]


# --------------------------------------------------------------------------
# Loading / discovery
# --------------------------------------------------------------------------
@lru_cache(maxsize=4)
def get_artifacts(path):
    return load_artifacts(path)


def _all_keys(d):
    return d.all_keys() if hasattr(d, "all_keys") else d.keys()


def trained_fees(art):
    """Fee grid (bps) of the SPO models that have stored weights."""
    return sorted(f for f in art["meta"].get("fee_grid_bps", []) if f in art["weights"])


def nearest_trained_fee(fee, fees):
    """Trained fee closest to `fee`; ties go to the lower fee."""
    return min(fees, key=lambda f: (abs(f - fee), f))


def degenerate_equal_weight_ids(art, tol=1e-9):
    """Named strategies whose stored weights are exactly 1/N on every day.

    Such a strategy is literally the equal-weight portfolio, so listing it would
    double-count the benchmark and inflate the number of strategies compared.
    """
    out = []
    for k in _all_keys(art["weights"]):
        if not isinstance(k, str) or re.fullmatch(r"fee\d+", k):
            continue
        w = art["weights"][k].to_numpy(dtype=float)
        if w.size and np.allclose(w, 1.0 / w.shape[1], rtol=0.0, atol=tol):
            out.append(k)
    return sorted(out)


def discover_strategies(art):
    """List of strategy ids found in the artifacts folder (nothing is hard-coded by name)."""
    fees = trained_fees(art)
    degenerate = set(degenerate_equal_weight_ids(art))
    ids = []
    if fees:
        ids.append("spo_matched")
        ids += [f"spo_fee{f}" for f in fees]
    ids.append("equal_weight")
    named = [k for k in _all_keys(art["weights"])
             if isinstance(k, str) and not re.fullmatch(r"fee\d+", k) and k not in degenerate]
    named.sort(key=lambda k: (ORDER_NAMED.index(k) if k in ORDER_NAMED else 99, k))
    ids += named
    if "spy" in art["benchmarks"].columns:
        ids.append("spy")
    return ids


def resolve(art, sid, fee):
    """Map 'spo_matched' to the concrete trained model for this evaluation fee."""
    if sid == "spo_matched":
        return f"spo_fee{nearest_trained_fee(fee, trained_fees(art))}"
    return sid


def label(art, sid, fee=None):
    if sid == "spo_matched":
        if fee is None:
            return "SPO LSTM (matched to each fee)"
        return f"SPO LSTM (trained @ {nearest_trained_fee(fee, trained_fees(art))} bps, matched)"
    m = re.fullmatch(r"spo_fee(\d+)", sid)
    if m:
        return f"SPO LSTM (trained @ {int(m.group(1))} bps)"
    return NAME_LABELS.get(sid, sid.replace("_", " ").title())


# --------------------------------------------------------------------------
# Weights and returns
# --------------------------------------------------------------------------
@lru_cache(maxsize=4)
def _equal_weights(path):
    ar = get_artifacts(path)["asset_returns"]
    return pd.DataFrame(1.0 / ar.shape[1], index=ar.index, columns=ar.columns)


def _weights_for(path, concrete):
    art = get_artifacts(path)
    if concrete == "equal_weight":
        return _equal_weights(path)
    m = re.fullmatch(r"spo_fee(\d+)", concrete)
    if m:
        return art["weights"][int(m.group(1))]
    return art["weights"][concrete]


@lru_cache(maxsize=512)
def _returns_cached(path, concrete, fee):
    art = get_artifacts(path)
    if concrete == "spy":
        spy = art["benchmarks"]["spy"].astype(float)
        return pd.DataFrame({"gross": spy, "net": spy, "turnover": 0.0}, index=spy.index)
    return recost(_weights_for(path, concrete), art["asset_returns"], fee)


def _slice(df, start, end):
    if start is None and end is None:
        return df
    mask = np.ones(len(df), dtype=bool)
    if start is not None:
        mask &= np.asarray(df.index >= start)
    if end is not None:
        mask &= np.asarray(df.index <= end)
    return df[mask]


def get_returns(path, sid, fee, start=None, end=None):
    """gross / net / turnover for a strategy, re-costed at `fee` bps over [start, end]."""
    art = get_artifacts(path)
    concrete = resolve(art, sid, fee)
    return _slice(_returns_cached(path, concrete, float(fee)), start, end)


def get_weights(path, sid, fee, start=None, end=None):
    art = get_artifacts(path)
    concrete = resolve(art, sid, fee)
    if concrete == "spy":
        return None
    return _slice(_weights_for(path, concrete), start, end)


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------
@lru_cache(maxsize=2048)
def _bootstrap_cached(path, concrete, fee, start, end):
    x = _slice(_returns_cached(path, concrete, fee), start, end)["net"].to_numpy()
    y = _slice(_returns_cached(path, "equal_weight", fee), start, end)["net"].to_numpy()
    return stats.block_bootstrap_sharpe_diff(x, y, block=10, n_boot=2000, seed=42, ci=90)


def sharpe_diff_vs_ew(path, sid, fee, start=None, end=None):
    art = get_artifacts(path)
    return _bootstrap_cached(path, resolve(art, sid, fee), float(fee), start, end)


def sharpe_at_fee(path, sid, fee, start=None, end=None):
    r = get_returns(path, sid, fee, start, end)
    return stats.sharpe_ratio(r["net"].to_numpy())


def strategy_table(path, ids, fee, start, end, capital):
    """One row per strategy: metrics at `fee` plus bootstrap vs equal weight."""
    art = get_artifacts(path)
    rows = []
    for sid in ids:
        r = get_returns(path, sid, fee, start, end)
        m = stats.summarize(r["net"].to_numpy(), r["turnover"].to_numpy(), capital)
        b = sharpe_diff_vs_ew(path, sid, fee, start, end)
        concrete = resolve(art, sid, fee)
        status = "benchmark" if concrete == "equal_weight" else claims.interval_status(b["lo"], b["hi"])
        rows.append({
            "id": sid,
            "label": label(art, sid, fee),
            **m,
            "diff": b["point"], "lo": b["lo"], "hi": b["hi"],
            "status": status,
        })
    return pd.DataFrame(rows)


def build_summary(path, fee, start, end):
    """Everything claims.summary_text needs, using ALL strategies (not just the selected ones)."""
    art = get_artifacts(path)
    fees = trained_fees(art)
    ew = get_returns(path, "equal_weight", fee, start, end)
    ew_sharpe = stats.sharpe_ratio(ew["net"].to_numpy())

    concrete_ids = [s for s in discover_strategies(art) if s not in ("spo_matched", "equal_weight")]
    below, above = [], []
    for sid in concrete_ids:
        b = sharpe_diff_vs_ew(path, sid, fee, start, end)
        status = claims.interval_status(b["lo"], b["hi"])
        if status == "below":
            below.append(label(art, sid))
        elif status == "above":
            above.append(label(art, sid))

    matched = None
    if fees:
        b = sharpe_diff_vs_ew(path, "spo_matched", fee, start, end)
        matched = {
            "label": label(art, "spo_matched", fee),
            "sharpe": sharpe_at_fee(path, "spo_matched", fee, start, end),
            "ew_sharpe": ew_sharpe,
            "point": b["point"], "lo": b["lo"], "hi": b["hi"],
            "status": claims.interval_status(b["lo"], b["hi"]),
        }
    return {
        "matched": matched, "below": below, "above": above,
        "n_compared": len(concrete_ids), "n_days": len(ew),
    }


def spo_sharpe_matrix(path, eval_fees, start=None, end=None):
    """Rows: fee used for training; columns: evaluation fee. Values: net Sharpe."""
    art = get_artifacts(path)
    fees = trained_fees(art)
    data = {f"spo_fee{tf}": [sharpe_at_fee(path, f"spo_fee{tf}", ef, start, end) for ef in eval_fees]
            for tf in fees}
    return pd.DataFrame(data, index=list(eval_fees)).T.rename(
        index={f"spo_fee{tf}": tf for tf in fees})


def annual_turnover(path, sid, start=None, end=None):
    r = get_returns(path, sid, 0.0, start, end)
    return float(r["turnover"].mean() * stats.TRADING_DAYS)
