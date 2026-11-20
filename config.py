"""
config.py  –  single source of truth for all pipeline constants.

Both prepro.py and main.py import from here.  Edit this file to change
the split, the window length, or any training hyper-parameter; every other
script picks up the change automatically.

Split design (by row index, not by date, so the fractions are exact):
  train : rows  0  ..  train_end - 1          (TRAIN_FRAC of all rows)
  val   : rows  train_end  ..  val_end - 1    (VAL_FRAC   of all rows)
  test  : rows  val_end   ..  end             (remaining  of all rows)

The window look-back period (SEQ_LEN rows) always uses only past rows, so
samples whose window *starts* before train_end but whose *target* falls at or
after train_end are assigned to val — there is no leakage.
"""

# ── data ───────────────────────────────────────────────────────────────────────
CSV_PATH = "data_csv/25yr_daily_data_with_spy.csv"
DATA_PATH = "data_save/spo_data_v2.pt"   # v2: sklearn scaler + split date fields
BENCH     = "SPY"

# ── split fractions (time-ordered, no shuffling) ───────────────────────────────
TRAIN_FRAC = 0.80   # 80 % of rows → training
VAL_FRAC   = 0.10   # 10 % of rows → validation  (used for early stopping)
# TEST_FRAC  = 1 - TRAIN_FRAC - VAL_FRAC  → 10 % (implicit)

# ── model / training ───────────────────────────────────────────────────────────
SEQ_LEN     = 20     # look-back window in trading days
HIDDEN_SIZE = 64
BATCH_SIZE  = 64
LR          = 1e-3
EPOCHS      = 25
COST_BPS    = 5.0    # default transaction cost in basis points
