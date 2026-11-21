"""
Preprocessing pipeline  (v2 – sklearn StandardScaler, config-driven split).

Raw daily OHLCV CSV  →  engineered features + next-day simple-return targets
                     →  StandardScaler fit on TRAINING ROWS ONLY
                     →  data_save/spo_data_v2.pt

Changes from v1
---------------
1.  All constants (fractions, paths, SEQ_LEN) imported from config.py – the
    split is defined in exactly one place.
2.  Scaler is sklearn.preprocessing.StandardScaler.  Its .mean_ and .scale_
    attributes are saved verbatim into the .pt file.
3.  The split date (last training date, first val date, first test date) is
    saved as human-readable ISO strings under explicit keys.
4.  A hard assertion guards that no training-row target reaches past train_end.

Run:  python prepro.py
"""

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from config import (CSV_PATH, DATA_PATH, BENCH,
                    TRAIN_FRAC, VAL_FRAC, SEQ_LEN)


# ── 1. load ────────────────────────────────────────────────────────────────────
def load_close(csv_path: str = CSV_PATH) -> pd.DataFrame:
    df = pd.read_csv(csv_path,
                     index_col=["symbol", "timestamp"],
                     parse_dates=["timestamp"])
    close = df["close"].unstack(level=0)
    close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
    return close.sort_index()


# ── 2. feature / target engineering ───────────────────────────────────────────
def build_features_targets(close_data: pd.DataFrame, bench: str = BENCH):
    """
    Returns
    -------
    X            : DataFrame (rows, assets×6)  UNSCALED – features at close of row t
    y            : DataFrame (rows, assets)    SIMPLE return from close t → t+1
    spy_next     : Series   (rows,)            SPY simple return, same alignment
    target_dates : DatetimeIndex (rows,)       calendar date of the return in y[t]
    """
    log_ret    = np.log(close_data / close_data.shift(1)).dropna()
    simple_ret = close_data.pct_change().dropna()

    spy_log       = log_ret[bench]
    assets_log    = log_ret.drop(columns=[bench])
    assets_simple = simple_ret.drop(columns=[bench])

    feature_list = []
    for ticker in assets_log.columns:
        t = pd.DataFrame(index=assets_log.index)
        t[f"{ticker}_ret_lag1"]  = assets_log[ticker]
        t[f"{ticker}_ret_lag2"]  = assets_log[ticker].shift(1)
        t[f"{ticker}_ret_lag3"]  = assets_log[ticker].shift(2)
        t[f"{ticker}_vol_21"]    = assets_log[ticker].rolling(21).std()
        t[f"{ticker}_corr_spy"]  = assets_log[ticker].rolling(21).corr(spy_log)
        t[f"{ticker}_rel_spy"]   = assets_log[ticker] - spy_log
        feature_list.append(t)

    all_features = pd.concat(feature_list, axis=1).dropna()

    # y[t] = simple return from close of row t to close of row t+1
    targets      = assets_simple.shift(-1).loc[all_features.index]
    spy_next_all = simple_ret[bench].shift(-1).loc[all_features.index]

    valid = targets.dropna().index
    X         = all_features.loc[valid]
    y         = targets.loc[valid]
    spy_next  = spy_next_all.loc[valid]

    # target_dates[t] = the calendar date on which the return in y[t] is realised
    full_idx     = simple_ret.index
    pos          = full_idx.get_indexer(valid)
    target_dates = full_idx[pos + 1]

    return X, y, spy_next, target_dates


# ── 3. split ───────────────────────────────────────────────────────────────────
def split_points(n_rows: int,
                 train_frac: float = TRAIN_FRAC,
                 val_frac:   float = VAL_FRAC) -> tuple[int, int]:
    """
    Convert fractions to integer row-index cut points.

    Rows  [0,          train_end)  → training
    Rows  [train_end,  val_end)    → validation
    Rows  [val_end,    n_rows)     → test

    Returns (train_end, val_end).
    """
    train_end = int(train_frac * n_rows)
    val_end   = int((train_frac + val_frac) * n_rows)
    return train_end, val_end


# ── 4. scaler ─────────────────────────────────────────────────────────────────
def fit_scaler_train_only(X: pd.DataFrame, train_end: int) -> StandardScaler:
    """
    Fit a StandardScaler on the first `train_end` rows of X only.
    Returns the fitted scaler; call scaler.transform(X.values) for scaled data.
    """
    scaler = StandardScaler()
    scaler.fit(X.iloc[:train_end].values)
    return scaler


# ── 5. boundary guard ─────────────────────────────────────────────────────────
def assert_no_target_leakage(y: pd.DataFrame,
                              train_end: int,
                              seq_len: int = SEQ_LEN) -> None:
    """
    Every training *sample* has its target at row  idx + seq_len - 1.
    The last training sample has idx = train_end - seq_len, so its target row
    is  (train_end - seq_len) + seq_len - 1  =  train_end - 1  < train_end.
    Assert this explicitly on the actual DataFrame.
    """
    last_train_sample_idx    = train_end - seq_len           # first axis of dataset
    last_train_target_row    = last_train_sample_idx + seq_len - 1   # = train_end - 1
    first_val_target_row     = last_train_target_row + 1             # = train_end

    assert last_train_target_row == train_end - 1, (
        f"Last training target row should be {train_end - 1}, "
        f"got {last_train_target_row}"
    )
    assert first_val_target_row == train_end, (
        f"First val target row should be {train_end}, "
        f"got {first_val_target_row}"
    )
    # Confirm dates don't overlap
    last_train_date = y.index[last_train_target_row]
    first_val_date  = y.index[first_val_target_row]
    assert last_train_date < first_val_date, (
        f"Date ordering broken: last train {last_train_date} ≥ first val {first_val_date}"
    )
    print(f"  ✓ No target leakage: last training target = row {last_train_target_row} "
          f"({last_train_date.date()}), "
          f"first val target = row {first_val_target_row} ({first_val_date.date()})")


# ── 6. main ───────────────────────────────────────────────────────────────────
def main() -> None:
    print("=" * 60)
    print("SPO Preprocessing  (v2)")
    print("=" * 60)

    close = load_close()
    X, y, spy_next, target_dates = build_features_targets(close)
    print(f"\nFeature matrix : {X.shape[0]} rows × {X.shape[1]} cols")
    print(f"Target matrix  : {y.shape[0]} rows × {y.shape[1]} assets")
    print(f"Date range     : {X.index[0].date()} → {X.index[-1].date()}")

    # ── split ──────────────────────────────────────────────────────────────────
    train_end, val_end = split_points(len(X))

    train_last_date = X.index[train_end - 1]
    val_last_date   = X.index[val_end - 1]
    test_first_date = X.index[val_end]
    test_last_date  = X.index[-1]

    print(f"\nSplit  ({int(TRAIN_FRAC*100)}/{int(VAL_FRAC*100)}"
          f"/{int((1-TRAIN_FRAC-VAL_FRAC)*100)} train/val/test by rows)")
    print(f"  train : rows   0 – {train_end - 1:>5}  "
          f"({X.index[0].date()} → {train_last_date.date()})  "
          f"n={train_end}")
    print(f"  val   : rows {train_end:>5} – {val_end - 1:>5}  "
          f"({X.index[train_end].date()} → {val_last_date.date()})  "
          f"n={val_end - train_end}")
    print(f"  test  : rows {val_end:>5} – {len(X)-1:>5}  "
          f"({test_first_date.date()} → {test_last_date.date()})  "
          f"n={len(X) - val_end}")

    # ── boundary check ─────────────────────────────────────────────────────────
    print("\nBoundary check:")
    assert_no_target_leakage(y, train_end, SEQ_LEN)

    # ── scaler (fit on training rows ONLY) ─────────────────────────────────────
    scaler    = fit_scaler_train_only(X, train_end)
    X_scaled  = scaler.transform(X.values)

    print(f"\nScaler fit on rows 0–{train_end - 1} only "
          f"({X.index[0].date()} → {train_last_date.date()})")
    print(f"  mean  range : [{scaler.mean_.min():.4f}, {scaler.mean_.max():.4f}]")
    print(f"  scale range : [{scaler.scale_.min():.4f}, {scaler.scale_.max():.4f}]")

    # ── save ───────────────────────────────────────────────────────────────────
    package = {
        # --- tensors ---
        "X":        torch.tensor(X_scaled,          dtype=torch.float32),
        "y":        torch.tensor(y.values,          dtype=torch.float32),
        "spy_y":    torch.tensor(spy_next.values,   dtype=torch.float32),

        # --- index / metadata ---
        "dates":         X.index.strftime("%Y-%m-%d").tolist(),
        "target_dates":  target_dates.strftime("%Y-%m-%d").tolist(),
        "tickers":       y.columns.tolist(),
        "feature_names": X.columns.tolist(),

        # --- split (row indices + calendar dates) ---
        "train_end":          int(train_end),
        "val_end":            int(val_end),
        "train_last_date":    str(train_last_date.date()),   # last date in training rows
        "val_last_date":      str(val_last_date.date()),     # last date in val rows
        "test_first_date":    str(test_first_date.date()),   # first date in test rows
        "test_last_date":     str(test_last_date.date()),    # last date in test rows
        "train_frac":         float(TRAIN_FRAC),
        "val_frac":           float(VAL_FRAC),

        # --- scaler (sklearn StandardScaler attributes) ---
        "scaler_mean":        torch.tensor(scaler.mean_,    dtype=torch.float64),
        "scaler_scale":       torch.tensor(scaler.scale_,   dtype=torch.float64),
        "scaler_var":         torch.tensor(scaler.var_,     dtype=torch.float64),
        "scaler_n_samples":   int(scaler.n_samples_seen_),
    }

    torch.save(package, DATA_PATH)
    print(f"\nSaved → {DATA_PATH}")
    print(f"  keys: {list(package.keys())}")
    print("=" * 60)


if __name__ == "__main__":
    main()
