"""
Preprocessing pipeline (replaces prepro.ipynb).

Raw daily OHLCV CSV  ->  engineered features + next-day targets
                     ->  train-only StandardScaler
                     ->  data_save/spo_data_v1.pt

Phase 0 changes vs. the notebook
--------------------------------
1. Targets are SIMPLE next-day returns (log returns do not aggregate across
   assets, but the loss and the backtest assume sum(w * r) and cumprod(1 + r)).
2. The scaler is fit on TRAINING rows only (previously fit on all data).
3. A train / validation / test split (70 / 10 / 20 by time) is defined here,
   once, and saved with the data, together with scaler statistics and the
   date of the day each target return belongs to.

Run:  python prepro.py
"""

import numpy as np
import pandas as pd
import torch

CSV_PATH = "data_csv/25yr_daily_data_with_spy.csv"
OUT_PATH = "data_save/spo_data_v1.pt"
TRAIN_FRAC = 0.70
VAL_FRAC = 0.10          # test = remaining 20%
BENCH = "SPY"


def load_close(csv_path=CSV_PATH):
    df = pd.read_csv(csv_path, index_col=["symbol", "timestamp"], parse_dates=["timestamp"])
    close = df["close"].unstack(level=0)
    close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
    return close.sort_index()


def build_features_targets(close_data, bench=BENCH):
    """
    Returns
    -------
    X           : DataFrame (rows, assets*6) UNSCALED features known at close of row t
    y           : DataFrame (rows, assets)   SIMPLE return from close t to close t+1
    spy_next    : Series (rows,)             SPY simple return, same alignment as y
    target_dates: DatetimeIndex (rows,)      calendar date of the return in y[t] (= date of t+1)
    """
    log_ret = np.log(close_data / close_data.shift(1)).dropna()
    simple_ret = close_data.pct_change().dropna()

    spy_log = log_ret[bench]
    assets_log = log_ret.drop(columns=[bench])
    assets_simple = simple_ret.drop(columns=[bench])

    feature_list = []
    for ticker in assets_log.columns:
        t = pd.DataFrame(index=assets_log.index)
        t[f"{ticker}_ret_lag1"] = assets_log[ticker]
        t[f"{ticker}_ret_lag2"] = assets_log[ticker].shift(1)
        t[f"{ticker}_ret_lag3"] = assets_log[ticker].shift(2)
        t[f"{ticker}_vol_21"] = assets_log[ticker].rolling(window=21).std()
        t[f"{ticker}_corr_spy"] = assets_log[ticker].rolling(window=21).corr(spy_log)
        t[f"{ticker}_rel_spy"] = assets_log[ticker] - spy_log
        feature_list.append(t)

    all_features = pd.concat(feature_list, axis=1).dropna()

    # Target for row t = simple return from close t to close t+1
    targets = assets_simple.shift(-1).loc[all_features.index]
    spy_next_all = simple_ret[bench].shift(-1).loc[all_features.index]

    valid = targets.dropna().index
    X = all_features.loc[valid]
    y = targets.loc[valid]
    spy_next = spy_next_all.loc[valid]

    # date of the day each target return belongs to (the trading day after row t)
    full_idx = simple_ret.index
    pos = full_idx.get_indexer(valid)
    target_dates = full_idx[pos + 1]

    return X, y, spy_next, target_dates


def split_points(n_rows, train_frac=TRAIN_FRAC, val_frac=VAL_FRAC):
    """Row indices: window-end rows t < train_end are train, < val_end are val, rest test."""
    train_end = int(train_frac * n_rows)
    val_end = int((train_frac + val_frac) * n_rows)
    return train_end, val_end


def fit_scaler_train_only(X, train_end):
    """Mean / std computed from training rows ONLY. Returns (mean, scale) as float64 arrays."""
    train_rows = X.iloc[:train_end].values
    mean = train_rows.mean(axis=0)
    scale = train_rows.std(axis=0, ddof=0)
    scale = np.where(scale == 0.0, 1.0, scale)
    return mean, scale


def main():
    close = load_close()
    X, y, spy_next, target_dates = build_features_targets(close)
    print(f"Features: {X.shape} | Targets: {y.shape}")

    train_end, val_end = split_points(len(X))
    mean, scale = fit_scaler_train_only(X, train_end)
    X_scaled = (X.values - mean) / scale

    print(f"Rows: {len(X)} | train_end={train_end} ({X.index[train_end - 1].date()}) | "
          f"val_end={val_end} ({X.index[val_end - 1].date()}) | last={X.index[-1].date()}")

    package = {
        "X": torch.tensor(X_scaled, dtype=torch.float32),
        "y": torch.tensor(y.values, dtype=torch.float32),
        "spy_y": torch.tensor(spy_next.values, dtype=torch.float32),
        "dates": X.index.astype(str).tolist(),                 # date features were observed
        "target_dates": target_dates.astype(str).tolist(),     # date the target return occurs
        "tickers": y.columns.tolist(),
        "feature_names": X.columns.tolist(),
        "scaler_mean": torch.tensor(mean, dtype=torch.float64),
        "scaler_scale": torch.tensor(scale, dtype=torch.float64),
        "train_end": int(train_end),
        "val_end": int(val_end),
    }
    torch.save(package, OUT_PATH)
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
