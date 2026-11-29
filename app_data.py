"""
app_data.py  –  Artifact loader and re-costing engine for the Streamlit dashboard.

Dependencies: pandas and numpy only (NO torch/PyTorch).
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Union
import numpy as np
import pandas as pd


def recost(
    weights_df: pd.DataFrame,
    asset_returns_df: pd.DataFrame,
    fee_bps: float,
    init_weights: Optional[Union[np.ndarray, pd.Series, List[float]]] = None,
    drift_aware: bool = True,
) -> pd.DataFrame:
    """
    Re-cost a given strategy's daily weights against realized asset returns.

    Parameters
    ----------
    weights_df : pd.DataFrame
        (T, A) weights dataframe indexed by date, columns = tickers.
    asset_returns_df : pd.DataFrame
        (T, A) simple returns dataframe indexed by date, columns = tickers.
    fee_bps : float
        Transaction fee in basis points (e.g. 5.0 for 5 bps).
    init_weights : array-like, optional
        Weight vector before day 0. If None, defaults to equal weights (1/A).
    drift_aware : bool, default True
        If True, held weights at start of day t reflect market drift from the previous day's
        position: w_held[t] = w[t-1] * (1 + r[t-1]) / (1 + sum(w[t-1] * r[t-1])).
        Turnover at day t is sum |w[t] - w_held[t]|. Day 0 turnover is sum |w[0] - init_weights|.
        If False, uses nominal target differences: sum |w[t] - w[t-1]|.

    Returns
    -------
    pd.DataFrame
        Index: matching weights_df index (date).
        Columns: ['gross', 'net', 'turnover'].
    """
    # Align dates and tickers
    common_idx = weights_df.index.intersection(asset_returns_df.index)
    if len(common_idx) != len(weights_df):
        raise ValueError("Dates in weights_df and asset_returns_df do not match exactly.")

    w = weights_df.loc[common_idx].to_numpy(dtype=np.float64)
    r = asset_returns_df.loc[common_idx, weights_df.columns].to_numpy(dtype=np.float64)

    num_assets = w.shape[1]
    T = len(w)
    if init_weights is None:
        w0 = np.full((1, num_assets), 1.0 / num_assets, dtype=np.float64)
    else:
        w0 = np.asarray(init_weights, dtype=np.float64).reshape(1, -1)

    if not drift_aware:
        # w_prev: row 0 is init_weights, row t is w[t-1]
        w_prev = np.vstack([w0, w[:-1]])
        turnover = np.sum(np.abs(w - w_prev), axis=1)
    else:
        turnover = np.empty(T, dtype=np.float64)
        turnover[0] = np.sum(np.abs(w[0] - w0[0]))
        if T > 1:
            prev_w = w[:-1]
            prev_r = r[:-1]
            port_ret = np.sum(prev_w * prev_r, axis=1, keepdims=True)
            w_held = (prev_w * (1.0 + prev_r)) / (1.0 + port_ret)
            turnover[1:] = np.sum(np.abs(w[1:] - w_held), axis=1)

    gross = np.sum(w * r, axis=1)
    cost_rate = float(fee_bps) / 10_000.0
    net = gross - cost_rate * turnover

    return pd.DataFrame(
        {"gross": gross, "net": net, "turnover": turnover},
        index=weights_df.index,
    )


class StrategyDict(dict):
    """
    Dictionary of strategies/weights that supports both numeric fee lookups (Phase 1)
    and named strategy lookups (Phase 2 Part D).
    Iterating over .items(), .keys(), or the dict directly returns the numeric fee keys
    for backwards compatibility with Phase 1 tests.
    Named strategies (e.g. 'twostage_naive', 'twostage_tuned', 'minvar', 'invvol')
    are accessible directly via indexing, .get(), or 'in'.
    """
    def __iter__(self):
        return iter([k for k in super().__iter__() if isinstance(k, (int, float))])

    def items(self):
        return [(k, self[k]) for k in self]

    def keys(self):
        return [k for k in super().keys() if isinstance(k, (int, float))]

    def values(self):
        return [self[k] for k in self]

    def all_items(self):
        return super().items()

    def all_keys(self):
        return super().keys()


def load_artifacts(artifacts_dir: Union[str, Path] = "artifacts") -> Dict:
    """
    Load all precomputed artifacts from artifacts_dir without importing torch.

    Returns
    -------
    dict
        meta: dict from meta.json
        metrics: dict from metrics.json
        benchmarks: pd.DataFrame from benchmarks.csv
        asset_returns: pd.DataFrame from asset_returns.csv
        weights: dict of {fee_bps: pd.DataFrame} from weights_fee{bps}.csv
        strategies: dict of {fee_bps: pd.DataFrame} from strategy_fee{bps}.csv
    """
    path = Path(artifacts_dir)
    if not path.is_dir():
        raise FileNotFoundError(f"Artifacts directory not found: {artifacts_dir}")

    with open(path / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    with open(path / "metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)

    benchmarks = pd.read_csv(path / "benchmarks.csv", index_col=0, parse_dates=True)
    benchmarks.index = benchmarks.index.strftime("%Y-%m-%d")

    asset_returns = pd.read_csv(path / "asset_returns.csv", index_col=0, parse_dates=True)
    asset_returns.index = asset_returns.index.strftime("%Y-%m-%d")

    fee_grid = meta.get("fee_grid_bps", [])
    weights = StrategyDict()
    strategies = StrategyDict()

    # 1. Load standard fee grid keys (int/float) so Phase 1 tests/callers receive {fee: df}
    for fee in fee_grid:
        w_path = path / f"weights_fee{fee}.csv"
        s_path = path / f"strategy_fee{fee}.csv"
        if w_path.exists():
            w_df = pd.read_csv(w_path, index_col=0, parse_dates=True)
            w_df.index = w_df.index.strftime("%Y-%m-%d")
            weights[fee] = w_df
        if s_path.exists():
            s_df = pd.read_csv(s_path, index_col=0, parse_dates=True)
            s_df.index = s_df.index.strftime("%Y-%m-%d")
            strategies[fee] = s_df

    # 2. Discover any additional weights_*.csv and strategy_*.csv in artifacts_dir
    # Exposing strategies and weights by name (string)
    import glob
    import re

    w_files = sorted(glob.glob(str(path / "weights_*.csv")))
    for wf in w_files:
        base = Path(wf).name
        m = re.match(r"^weights_(.+)\.csv$", base)
        if m:
            raw_key = m.group(1)
            # Store by string name (e.g. 'twostage_naive', 'minvar', 'invvol', or 'fee5')
            if raw_key not in weights and not (raw_key.startswith("fee") and raw_key[3:].isdigit()):
                w_df = pd.read_csv(wf, index_col=0, parse_dates=True)
                w_df.index = w_df.index.strftime("%Y-%m-%d")
                weights[raw_key] = w_df

    s_files = sorted(glob.glob(str(path / "strategy_*.csv")))
    for sf in s_files:
        base = Path(sf).name
        m = re.match(r"^strategy_(.+)\.csv$", base)
        if m:
            raw_key = m.group(1)
            if raw_key not in strategies and not (raw_key.startswith("fee") and raw_key[3:].isdigit()):
                s_df = pd.read_csv(sf, index_col=0, parse_dates=True)
                s_df.index = s_df.index.strftime("%Y-%m-%d")
                strategies[raw_key] = s_df

    return {
        "meta": meta,
        "metrics": metrics,
        "benchmarks": benchmarks,
        "asset_returns": asset_returns,
        "weights": weights,
        "strategies": strategies,
    }
