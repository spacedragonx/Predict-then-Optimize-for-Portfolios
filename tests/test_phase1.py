"""
Phase 1 regression and schema tests.   Run from repo root:   pytest -q

Test inventory
--------------
1. test_artifacts_schema: all expected files exist, strictly increasing matching dates, no NaNs.
2. test_weights_validity: every weights row >= 0 and sums to 1.0 within 1e-5.
3. test_strategy_cost_formula: net == gross - fee/10000 * turnover for every strategy file.
4. test_recost_reproduces_stored_net: app_data.recost reproduces strategy net returns to within 1e-9.
5. test_benchmarks_equal_weight_mean: equal_weight matches row mean of asset_returns.csv.
6. test_artifacts_size: total size of artifacts/ folder < 3 MB.
7. test_determinism: building the same fee/seed twice produces identical weights.
"""

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app_data
from build_artifacts import recompute_strategy_from_weights
from main import train_and_evaluate
from config import DATA_PATH, HIDDEN_SIZE, LR, BATCH_SIZE

ARTIFACTS_DIR = Path("artifacts")
REQUIRED_FILES = [
    "asset_returns.csv",
    "benchmarks.csv",
    "metrics.json",
    "meta.json",
]


@pytest.fixture(scope="session")
def ensure_artifacts():
    """
    Ensure artifacts/ directory exists and has been built.
    If not already present, build a synthetic or fast build.
    """
    if not ARTIFACTS_DIR.exists() or not (ARTIFACTS_DIR / "meta.json").exists():
        import torch
        data = torch.load(DATA_PATH, weights_only=True)
        # Fast build with 2 epochs for test suite if artifacts/ is missing
        from build_artifacts import main as build_main
        sys_argv_bak = sys.argv
        sys.argv = [
            "build_artifacts.py",
            "--fees", "0,5,10,25,50",
            "--seeds", "42",
            "--epochs", "2",
            "--out", str(ARTIFACTS_DIR),
        ]
        try:
            build_main()
        finally:
            sys.argv = sys_argv_bak

    return ARTIFACTS_DIR


# ── 1. Schema & Integrity ──────────────────────────────────────────────────────
def test_artifacts_schema(ensure_artifacts):
    out_dir = ensure_artifacts
    with open(out_dir / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    fee_grid = meta["fee_grid_bps"]

    for fname in REQUIRED_FILES:
        assert (out_dir / fname).exists(), f"Missing required file: {fname}"

    for fee in fee_grid:
        assert (out_dir / f"weights_fee{fee}.csv").exists(), f"Missing weights_fee{fee}.csv"
        assert (out_dir / f"strategy_fee{fee}.csv").exists(), f"Missing strategy_fee{fee}.csv"

    # Check dates and NaN across all CSVs
    loaded = app_data.load_artifacts(out_dir)
    ref_dates = loaded["asset_returns"].index

    # Check dates strictly increasing
    date_dt = pd.to_datetime(ref_dates)
    assert date_dt.is_monotonic_increasing, "asset_returns dates must be strictly increasing"
    assert len(ref_dates) == len(date_dt.unique()), "Dates must have no duplicates"

    assert not loaded["asset_returns"].isna().any().any(), "asset_returns has NaN"
    assert not loaded["benchmarks"].isna().any().any(), "benchmarks has NaN"
    np.testing.assert_array_equal(loaded["benchmarks"].index, ref_dates)

    for fee in fee_grid:
        w_df = loaded["weights"][fee]
        s_df = loaded["strategies"][fee]

        assert not w_df.isna().any().any(), f"weights_fee{fee} has NaN"
        assert not s_df.isna().any().any(), f"strategy_fee{fee} has NaN"

        np.testing.assert_array_equal(w_df.index, ref_dates,
                                      err_msg=f"weights_fee{fee} dates do not match asset_returns")
        np.testing.assert_array_equal(s_df.index, ref_dates,
                                      err_msg=f"strategy_fee{fee} dates do not match asset_returns")


# ── 2. Weights Validity ────────────────────────────────────────────────────────
def test_weights_validity(ensure_artifacts):
    out_dir = ensure_artifacts
    loaded = app_data.load_artifacts(out_dir)

    for fee, w_df in loaded["weights"].items():
        w = w_df.values
        # Long-only check: every weight >= 0
        assert (w >= -1e-7).all(), f"Negative weights detected in fee {fee}"

        # Sum to 1.0 check (tol 1e-5)
        row_sums = np.sum(w, axis=1)
        np.testing.assert_allclose(
            row_sums, 1.0, atol=1e-5,
            err_msg=f"Weights in fee {fee} do not sum to 1.0"
        )


# ── 3. Strategy Cost Formula ───────────────────────────────────────────────────
def test_strategy_cost_formula(ensure_artifacts):
    out_dir = ensure_artifacts
    loaded = app_data.load_artifacts(out_dir)

    for fee, s_df in loaded["strategies"].items():
        gross = s_df["gross"].values
        net = s_df["net"].values
        turnover = s_df["turnover"].values
        expected_net = gross - (float(fee) / 10_000.0) * turnover

        np.testing.assert_allclose(
            net, expected_net, atol=1e-9,
            err_msg=f"net != gross - fee/10000 * turnover for fee {fee}"
        )


# ── 4. Recost Reproducibility ──────────────────────────────────────────────────
def test_recost_reproduces_stored_net(ensure_artifacts):
    out_dir = ensure_artifacts
    loaded = app_data.load_artifacts(out_dir)
    r_df = loaded["asset_returns"]

    for fee, w_df in loaded["weights"].items():
        s_df = loaded["strategies"][fee]
        rec = app_data.recost(w_df, r_df, fee_bps=float(fee))

        np.testing.assert_allclose(
            rec["net"].values,
            s_df["net"].values,
            atol=1e-9,
            err_msg=f"app_data.recost does not match stored net returns for fee {fee}"
        )


# ── 5. Benchmarks Equal Weight Mean ────────────────────────────────────────────
def test_benchmarks_equal_weight_mean(ensure_artifacts):
    out_dir = ensure_artifacts
    loaded = app_data.load_artifacts(out_dir)

    ew_bench = loaded["benchmarks"]["equal_weight"].values
    expected_ew = loaded["asset_returns"].mean(axis=1).values

    np.testing.assert_allclose(
        ew_bench, expected_ew, atol=1e-9,
        err_msg="benchmarks.csv equal_weight does not match row mean of asset_returns.csv"
    )


# ── 6. Artifacts Folder Size ───────────────────────────────────────────────────
def test_artifacts_size(ensure_artifacts):
    out_dir = ensure_artifacts
    total_bytes = sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file())
    total_mb = total_bytes / (1024 * 1024)
    assert total_mb < 3.0, f"Artifacts folder size ({total_mb:.2f} MB) exceeds 3 MB limit"


# ── 7. Determinism ─────────────────────────────────────────────────────────────
def test_determinism():
    """Building the same fee and seed twice produces identical weights."""
    import torch
    data = torch.load(DATA_PATH, weights_only=True)

    res1 = train_and_evaluate(
        cost_bps=5.0,
        seed=123,
        epochs=1,
        data=data,
        hidden_size=HIDDEN_SIZE,
        lr=LR,
        batch_size=BATCH_SIZE,
    )

    res2 = train_and_evaluate(
        cost_bps=5.0,
        seed=123,
        epochs=1,
        data=data,
        hidden_size=HIDDEN_SIZE,
        lr=LR,
        batch_size=BATCH_SIZE,
    )

    np.testing.assert_array_equal(
        res1["weights"],
        res2["weights"],
        err_msg="Training with same seed/epochs failed to produce deterministic weights",
    )
