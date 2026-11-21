"""
prove_alignment_bug.py
======================
Self-contained proof that the legacy FinancialDataset.__getitem__ targets the
return TWO trading days ahead of the window's last day, not one.

Methodology
-----------
1.  Reconstruct the target tensor exactly as the legacy notebook does
    (log-return shifted by -1, so y[t] = log-return on calendar day t+1).
2.  Instantiate the BUGGY dataset (y[idx + seq_len]  --  line 29 of models_v0.py).
3.  Instantiate the FIXED  dataset (y[idx + seq_len - 1]).
4.  For several sample indices, compare each dataset's y_next against:
      • the actual next-day simple return  after the window's last day  → "day+1"
      • the return one day further ahead                                → "day+2"
5.  Assert:
      buggy  matches day+2  (bug confirmed)
      fixed  matches day+1  (fix confirmed)
6.  Print a human-readable table showing every comparison.

Run:  python tests/prove_alignment_bug.py
      (no pytest needed -- plain Python assertions with printed evidence)
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

# ── paths ──────────────────────────────────────────────────────────────────────
CSV_PATH  = "data_csv/25yr_daily_data_with_spy.csv"
DATA_PATH = "data_save/25_spo_data.pt"
SEQ_LEN   = 20
BENCH     = "SPY"
TICKER    = "AAPL"       # the asset we spot-check (any in the universe works)
SAMPLE_IDXS = [0, 1, 10, 50, 100]   # sample indices to verify

# ── 1. rebuild close prices (same as notebook) ─────────────────────────────────
print("=" * 70)
print("STEP 1 – Load raw close prices")
print("=" * 70)
df = pd.read_csv(CSV_PATH, index_col=["symbol", "timestamp"], parse_dates=["timestamp"])
close = df["close"].unstack(level=0)
close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
close = close.sort_index()
print(f"Close price matrix: {close.shape}  "
      f"({close.index[0].date()} → {close.index[-1].date()})")

# ── 2. replicate the notebook's target series ──────────────────────────────────
print("\n" + "=" * 70)
print("STEP 2 – Reconstruct the legacy target series  y[t]")
print("=" * 70)
log_ret  = np.log(close / close.shift(1)).dropna()
assets   = log_ret.drop(columns=[BENCH])          # 15 assets, same order as notebook
spy_ret  = log_ret[BENCH]

# Features (need their index to align y correctly)
feature_list = []
for ticker in assets.columns:
    t = pd.DataFrame(index=assets.index)
    t[f"{ticker}_ret_lag1"] = assets[ticker]
    t[f"{ticker}_ret_lag2"] = assets[ticker].shift(1)
    t[f"{ticker}_ret_lag3"] = assets[ticker].shift(2)
    t[f"{ticker}_vol_21"]   = assets[ticker].rolling(21).std()
    t[f"{ticker}_corr_spy"] = assets[ticker].rolling(21).corr(spy_ret)
    t[f"{ticker}_rel_spy"]  = assets[ticker] - spy_ret
    feature_list.append(t)
all_features = pd.concat(feature_list, axis=1).dropna()

# y[t] = log-return on the trading day AFTER row t  (shift(-1))
targets = assets.shift(-1).loc[all_features.index]
valid   = targets.dropna().index
X_df    = all_features.loc[valid]
y_df    = targets.loc[valid]

print(f"X index: {X_df.index[0].date()} → {X_df.index[-1].date()},  rows={len(X_df)}")
print(f"y[t] is the log-return whose calendar date is X.index[t+1]")
print(f"  e.g. y[0] date = {X_df.index[1].date()}  "
      f"  (return from {X_df.index[0].date()} close → {X_df.index[1].date()} close)")

# ── 3. load the saved .pt and build both dataset variants ──────────────────────
print("\n" + "=" * 70)
print("STEP 3 – Build BUGGY and FIXED datasets")
print("=" * 70)

data = torch.load(DATA_PATH, weights_only=True)
X_t, y_t = data["X"], data["y"]
num_assets = y_t.shape[1]
print(f"Loaded {DATA_PATH}: X={tuple(X_t.shape)}, y={tuple(y_t.shape)}")
assert len(X_t) == len(X_df), (
    f"Row count mismatch: .pt has {len(X_t)} rows, reconstructed has {len(X_df)}"
)

# Reconstruct the index array used by the saved data
# (the notebook saved X.index as 'dates')
dates = pd.to_datetime(data["dates"])     # index of feature rows

# BUGGY dataset: y[idx + seq_len]  (models_v0.py line 29)
class BuggyDataset(Dataset):
    def __init__(self, X, y, num_assets, seq_len=20):
        self.seq_len   = seq_len
        self.feats_per = X.shape[1] // num_assets
        self.X = X.reshape(-1, num_assets, self.feats_per)
        self.y = y
    def __len__(self):
        return len(self.X) - self.seq_len          # original: misses last valid sample
    def __getitem__(self, idx):
        return self.X[idx: idx + self.seq_len], self.y[idx + self.seq_len]   # BUG

# FIXED dataset: y[idx + seq_len - 1]
class FixedDataset(Dataset):
    def __init__(self, X, y, num_assets, seq_len=20):
        self.seq_len   = seq_len
        self.feats_per = X.shape[1] // num_assets
        self.X = X.reshape(-1, num_assets, self.feats_per)
        self.y = y
    def __len__(self):
        return len(self.X) - self.seq_len + 1      # fixed: includes last sample
    def __getitem__(self, idx):
        return self.X[idx: idx + self.seq_len], self.y[idx + self.seq_len - 1]  # FIXED

buggy = BuggyDataset(X_t, y_t, num_assets, SEQ_LEN)
fixed = FixedDataset(X_t, y_t, num_assets, SEQ_LEN)

print(f"BuggyDataset length : {len(buggy)}  (n - seq_len     = {len(X_t)} - {SEQ_LEN})")
print(f"FixedDataset length : {len(fixed)}  (n - seq_len + 1 = {len(X_t)} - {SEQ_LEN} + 1)")

# ── 4. spot-check each sample idx ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 4 – Per-sample comparison  (ticker = AAPL)")
print("=" * 70)

ticker_col = list(X_df.columns[:num_assets])   # first asset is AAPL in this universe
aapl_idx   = list(y_df.columns).index(TICKER)  # column position of AAPL in y

# We need simple returns for the actual returns at t+1 and t+2
# The saved y is log-returns; convert to simple for a fair comparison
# (Actually the notebook saves log-returns, so we compare log-returns vs log-returns)
# ground-truth log-return for AAPL on calendar day d:
#   = log(close_d / close_{d-1})

print(f"{'idx':>5}  {'window last day':>16}  "
      f"{'day+1 date':>12}  {'day+2 date':>12}  "
      f"{'buggy y_next':>14}  {'actual day+1':>14}  {'actual day+2':>14}  "
      f"{'buggy==day+2':>14}  {'fixed==day+1':>14}")
print("-" * 140)

bug_confirmed_all  = True
fix_confirmed_all  = True

for idx in SAMPLE_IDXS:
    # last row of the window
    last_row  = idx + SEQ_LEN - 1
    day_last  = dates[last_row]              # calendar date of window's last feature row

    # find position of day_last in the full close index
    pos       = close.index.get_loc(day_last)
    day_plus1 = close.index[pos + 1]
    day_plus2 = close.index[pos + 2]

    # actual log-returns (what y[last_row] and y[last_row+1] should equal)
    actual_d1 = float(np.log(close[TICKER].iloc[pos + 1] / close[TICKER].iloc[pos]))
    actual_d2 = float(np.log(close[TICKER].iloc[pos + 2] / close[TICKER].iloc[pos + 1]))

    # what each dataset returns
    _, y_buggy = buggy[idx]
    _, y_fixed = fixed[idx]
    bug_val = float(y_buggy[aapl_idx])
    fix_val = float(y_fixed[aapl_idx])

    bug_matches_d2 = np.isclose(bug_val, actual_d2, rtol=1e-5, atol=1e-7)
    fix_matches_d1 = np.isclose(fix_val, actual_d1, rtol=1e-5, atol=1e-7)
    bug_confirmed_all  &= bug_matches_d2
    fix_confirmed_all  &= fix_matches_d1

    print(f"{idx:>5}  {str(day_last.date()):>16}  "
          f"{str(day_plus1.date()):>12}  {str(day_plus2.date()):>12}  "
          f"{bug_val:>+14.6f}  {actual_d1:>+14.6f}  {actual_d2:>+14.6f}  "
          f"{'✓ YES' if bug_matches_d2 else '✗ NO':>14}  "
          f"{'✓ YES' if fix_matches_d1 else '✗ NO':>14}")

# ── 5. final assertions ────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("STEP 5 – Assertions")
print("=" * 70)

assert bug_confirmed_all, (
    "UNEXPECTED: buggy dataset did NOT consistently match the day+2 return. "
    "Review the index alignment in the notebook."
)
print("✓  BUGGY dataset's y_next matches the return TWO days ahead (day+2) for all checked samples.")
print("   The model was trained to predict — and scored against — a return it cannot see at trade time.")

assert fix_confirmed_all, (
    "UNEXPECTED: fixed dataset did NOT consistently match the day+1 return."
)
print("✓  FIXED dataset's y_next matches the return ONE day ahead (day+1) for all checked samples.")
print("   The fix is correct: y[idx + seq_len - 1] picks up the immediate next-day return.")

print("\n" + "=" * 70)
print("CONCLUSION: alignment bug CONFIRMED and FIX VERIFIED.")
print("=" * 70)
print("""
  Legacy code                        Fixed code
  ─────────────────────────────────  ──────────────────────────────────
  __len__  = n - seq_len             __len__  = n - seq_len + 1
  y_next   = y[idx + seq_len]        y_next   = y[idx + seq_len - 1]
  targets  day+2 return              targets  day+1 return  ✓
""")
