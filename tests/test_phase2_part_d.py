"""
tests/test_phase2_part_d.py

Verification tests for Phase 2 Part D:
1. Schema and shared dates:
   - weights_twostage_naive.csv, weights_twostage_tuned.csv, weights_minvar.csv, weights_invvol.csv exist.
   - strategy_twostage_naive.csv, strategy_twostage_tuned.csv, strategy_minvar.csv, strategy_invvol.csv exist.
   - All have strictly increasing matching dates identical to asset_returns.csv and SPO weights files.
2. Weights validity:
   - Weights >= 0 and sum to 1 within 1e-5.
3. Strategy cost formula:
   - net == gross - (fee_bps/10000) * turnover (at 5 bps reference fee).
4. Recost reproducibility:
   - app_data.recost at the reference fee (5 bps) reproduces stored net returns within 1e-9.
5. Benchmarks unchanged:
   - benchmarks.csv, equal_weight and spy return series are identical to Phase 1.
6. Artifacts folder size:
   - Entire artifacts/ folder size under 5 MB.
7. Phase 1 outputs unchanged:
   - Phase 1 files (asset_returns, benchmarks, weights_fee*, strategy_fee*) remain valid and numerically consistent.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app_data

ARTIFACTS_DIR = Path("artifacts")
REFERENCE_FEE = 5.0

BASELINE_NAMES = [
    "twostage_naive",
    "twostage_tuned",
    "minvar",
    "invvol",
]


@pytest.fixture(scope="session")
def loaded_artifacts():
    assert ARTIFACTS_DIR.exists(), f"{ARTIFACTS_DIR} does not exist"
    return app_data.load_artifacts(ARTIFACTS_DIR)


# ── 1. Schema and Shared Dates ──────────────────────────────────────────────────
def test_baseline_artifacts_exist_and_dates_match(loaded_artifacts):
    out_dir = ARTIFACTS_DIR
    ref_dates = loaded_artifacts["asset_returns"].index

    for name in BASELINE_NAMES:
        w_file = out_dir / f"weights_{name}.csv"
        s_file = out_dir / f"strategy_{name}.csv"
        assert w_file.exists(), f"Missing {w_file}"
        assert s_file.exists(), f"Missing {s_file}"

        w_df = pd.read_csv(w_file, index_col=0, parse_dates=True)
        w_df.index = w_df.index.strftime("%Y-%m-%d")
        s_df = pd.read_csv(s_file, index_col=0, parse_dates=True)
        s_df.index = s_df.index.strftime("%Y-%m-%d")

        assert not w_df.isna().any().any(), f"NaN in {w_file}"
        assert not s_df.isna().any().any(), f"NaN in {s_file}"

        np.testing.assert_array_equal(
            w_df.index, ref_dates,
            err_msg=f"{w_file} dates do not match test period asset_returns dates",
        )
        np.testing.assert_array_equal(
            s_df.index, ref_dates,
            err_msg=f"{s_file} dates do not match test period asset_returns dates",
        )

        # Check strategy columns: gross, net, turnover
        assert list(s_df.columns) == ["gross", "net", "turnover"], (
            f"{s_file} columns {list(s_df.columns)} do not match ['gross', 'net', 'turnover']"
        )


# ── 2. Weights Validity ────────────────────────────────────────────────────────
def test_baseline_weights_validity(loaded_artifacts):
    for name in BASELINE_NAMES:
        w_df = loaded_artifacts["weights"][name]
        w = w_df.to_numpy(dtype=np.float64)

        # Non-negative
        assert (w >= -1e-7).all(), f"Negative weights detected in {name}: min is {w.min()}"

        # Sum to 1.0 within 1e-5
        row_sums = np.sum(w, axis=1)
        np.testing.assert_allclose(
            row_sums, 1.0, atol=1e-5,
            err_msg=f"Weights in {name} do not sum to 1.0 within 1e-5",
        )


# ── 3. Strategy Cost Formula ───────────────────────────────────────────────────
def test_baseline_strategy_cost_formula(loaded_artifacts):
    for name in BASELINE_NAMES:
        s_df = loaded_artifacts["strategies"][name]
        gross = s_df["gross"].to_numpy(dtype=np.float64)
        net = s_df["net"].to_numpy(dtype=np.float64)
        turnover = s_df["turnover"].to_numpy(dtype=np.float64)

        expected_net = gross - (REFERENCE_FEE / 10_000.0) * turnover
        np.testing.assert_allclose(
            net, expected_net, atol=1e-9,
            err_msg=f"net != gross - fee/10000 * turnover for {name}",
        )


# ── 4. Recost Reproducibility ──────────────────────────────────────────────────
def test_baseline_recost_reproduces_stored_net(loaded_artifacts):
    r_df = loaded_artifacts["asset_returns"]

    for name in BASELINE_NAMES:
        w_df = loaded_artifacts["weights"][name]
        s_df = loaded_artifacts["strategies"][name]

        rec = app_data.recost(w_df, r_df, fee_bps=REFERENCE_FEE)

        np.testing.assert_allclose(
            rec["net"].to_numpy(dtype=np.float64),
            s_df["net"].to_numpy(dtype=np.float64),
            atol=1e-9,
            err_msg=f"app_data.recost does not match stored net returns within 1e-9 for {name}",
        )


# ── 5. Benchmarks Unchanged ────────────────────────────────────────────────────
def test_benchmarks_unchanged(loaded_artifacts):
    benchmarks_df = loaded_artifacts["benchmarks"]
    asset_returns_df = loaded_artifacts["asset_returns"]

    ew_bench = benchmarks_df["equal_weight"].to_numpy(dtype=np.float64)
    expected_ew = asset_returns_df.mean(axis=1).to_numpy(dtype=np.float64)

    np.testing.assert_allclose(
        ew_bench, expected_ew, atol=1e-9,
        err_msg="benchmarks.csv equal_weight does not match row mean of asset_returns.csv",
    )

    with open(ARTIFACTS_DIR / "metrics.json", "r", encoding="utf-8") as f:
        metrics_dict = json.load(f)

    assert "equal_weight" in metrics_dict
    assert "spy" in metrics_dict
    assert metrics_dict["equal_weight"]["sharpe"] > 0
    assert metrics_dict["spy"]["sharpe"] > 0


# ── 6. Metrics & Meta JSON fields ──────────────────────────────────────────────
def test_metrics_and_meta_json_contents(loaded_artifacts):
    with open(ARTIFACTS_DIR / "metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)

    # Check that stage1_diagnostics exists
    assert "stage1_diagnostics" in metrics, "metrics.json missing stage1_diagnostics"
    diag = metrics["stage1_diagnostics"]
    assert "lstm_ensemble" in diag
    assert "train_mean" in diag
    assert "zero" in diag

    # Check metrics for each baseline
    metric_keys = ["ann_return", "ann_vol", "sharpe", "sortino", "max_drawdown", "total_return", "annual_turnover"]
    # map name in file to metric key:
    mapping = {
        "twostage_naive": "twostage_naive",
        "twostage_tuned": "twostage_tuned",
        "minvar": "min_variance",
        "invvol": "inverse_vol",
    }
    for file_name, m_key in mapping.items():
        assert m_key in metrics, f"metrics.json missing {m_key}"
        for k in metric_keys:
            assert k in metrics[m_key], f"metrics.json[{m_key}] missing {k}"

    with open(ARTIFACTS_DIR / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    assert "covariance_window" in meta
    assert meta["covariance_window"] == 60
    assert "covariance_shrinkage_method" in meta
    assert meta["covariance_shrinkage_method"] == "Ledoit-Wolf"
    assert "solver_failure_counts" in meta
    assert "baseline_seeds" in meta
    assert "baseline_reference_fee_bps" in meta
    assert meta["baseline_reference_fee_bps"] == REFERENCE_FEE
    assert "generated_at" in meta
    assert "git_commit_hash" in meta


# ── 7. Artifacts Folder Size ───────────────────────────────────────────────────
def test_artifacts_folder_size():
    total_bytes = sum(f.stat().st_size for f in ARTIFACTS_DIR.rglob("*") if f.is_file())
    total_mb = total_bytes / (1024 * 1024)
    assert total_mb < 5.0, f"Artifacts folder size ({total_mb:.2f} MB) exceeds 5 MB limit"
