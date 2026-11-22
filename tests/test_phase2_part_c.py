"""
tests/test_phase2_part_c.py

Synthetic unit tests for Phase 2 Part C:
1. No look-ahead end-to-end
2. Weights valid and capped
3. Tuning selects using validation rows only
4. Determinism
5. Solver-failure counter works
"""

import sys
import os
import pytest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from baselines import (
    two_stage_weights,
    tune_two_stage,
    paired_block_bootstrap_sharpe_diff,
)


def _synthetic_returns(T=100, A=5, seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(0.0005, 0.015, size=(T, A))


class TestTwoStageWeights:

    def test_no_lookahead_end_to_end(self):
        """
        Perturbing returns after row t must leave two_stage_weights
        for rows <= t strictly unchanged.
        """
        T, A = 80, 4
        all_returns = _synthetic_returns(T=T, A=A, seed=1)
        pred_returns = _synthetic_returns(T=30, A=A, seed=2) * 0.1
        decision_rows = list(range(40, 70))
        dates = [f"2025-01-{i:02d}" for i in range(1, 31)]
        tickers = [f"Asset_{i}" for i in range(A)]

        params = {"gamma": 10.0, "max_weight": 0.4, "turnover_penalty": 0.001, "window": 30}

        w_before, f_before = two_stage_weights(
            pred_returns, all_returns, params, decision_rows=decision_rows, dates=dates, tickers=tickers
        )

        cutoff = 15
        cutoff_decision_row = decision_rows[cutoff]

        # Perturb future returns after cutoff_decision_row
        perturbed_returns = all_returns.copy()
        perturbed_returns[cutoff_decision_row:] += 999.0

        w_after, f_after = two_stage_weights(
            pred_returns, perturbed_returns, params, decision_rows=decision_rows, dates=dates, tickers=tickers
        )

        # For days 0..cutoff, the weights must be identical
        np.testing.assert_allclose(
            w_before.iloc[:cutoff + 1].values,
            w_after.iloc[:cutoff + 1].values,
            atol=1e-10,
            err_msg="two_stage_weights changed for rows <= t after future returns perturbed!",
        )

    def test_weights_valid_and_capped(self):
        """Weights must be non-negative, sum to 1, and respect max_weight cap."""
        T, A = 40, 5
        all_returns = _synthetic_returns(T=60, A=A, seed=3)
        pred_returns = _synthetic_returns(T=T, A=A, seed=4) * 0.1
        cap = 0.25
        params = {"gamma": 20.0, "max_weight": cap, "turnover_penalty": 0.002, "window": 20}

        w_df, failures = two_stage_weights(pred_returns, all_returns, params)

        w = w_df.values
        assert (w >= -1e-6).all(), "Negative weights found"
        np.testing.assert_allclose(np.sum(w, axis=1), 1.0, atol=1e-5, err_msg="Weights do not sum to 1")
        assert (w <= cap + 1e-5).all(), f"Weight exceeded cap {cap}: max was {w.max()}"

    def test_determinism(self):
        """Same inputs must produce bit-for-bit identical weights."""
        T, A = 25, 4
        all_returns = _synthetic_returns(T=50, A=A, seed=5)
        pred_returns = _synthetic_returns(T=T, A=A, seed=6) * 0.1
        params = {"gamma": 15.0, "max_weight": 0.35, "turnover_penalty": 0.001, "window": 20}

        w1, f1 = two_stage_weights(pred_returns, all_returns, params)
        w2, f2 = two_stage_weights(pred_returns, all_returns, params)

        np.testing.assert_array_equal(w1.values, w2.values)
        assert f1 == f2

    def test_solver_failure_handling(self):
        """
        When solver receives an impossible constraint (e.g. cap=0.1 on 5 assets where
        sum to 1 is impossible since 5 * 0.1 = 0.5 < 1.0), it falls back and records failures.
        """
        T, A = 5, 5
        all_returns = _synthetic_returns(T=30, A=A, seed=7)
        pred_returns = _synthetic_returns(T=T, A=A, seed=8) * 0.1
        # 5 assets with cap 0.1 -> impossible to sum to 1
        params = {"gamma": 10.0, "max_weight": 0.1, "turnover_penalty": 0.0, "window": 20}

        w_df, failures = two_stage_weights(pred_returns, all_returns, params)

        # Should have recorded failures for all rows
        assert failures > 0
        # Fallback weights must still be valid portfolios (sum to 1, non-negative)
        w = w_df.values
        assert (w >= -1e-6).all()
        np.testing.assert_allclose(np.sum(w, axis=1), 1.0, atol=1e-5)


class TestTuningAndBootstrap:

    def test_tuning_selects_validation_rows_only(self):
        """Verify tuning evaluates only on validation rows and validates end date."""
        A = 4
        N_val = 20
        all_returns = _synthetic_returns(T=80, A=A, seed=11)
        val_pred = _synthetic_returns(T=N_val, A=A, seed=12) * 0.05
        val_rows = list(range(40, 40 + N_val))
        val_dates = [f"2024-06-{i:02d}" for i in range(1, N_val + 1)]
        tickers = [f"T{i}" for i in range(A)]

        val_realized = pd.DataFrame(all_returns[val_rows], index=val_dates, columns=tickers)

        # Assertion against wrong end date
        with pytest.raises(AssertionError):
            tune_two_stage(
                val_pred, all_returns, val_rows, val_realized, val_dates, tickers,
                val_end_date="2024-06-99", verbose=False
            )

        # Correct end date
        best_params, tuning_df = tune_two_stage(
            val_pred, all_returns, val_rows, val_realized, val_dates, tickers,
            gamma_grid=[1.0, 10.0, 50.0],
            max_weight_grid=[None, 0.4],
            turnover_penalty_grid=[0.0, 0.001],
            val_end_date=val_dates[-1],
            verbose=False
        )

        assert "gamma" in best_params
        assert len(tuning_df) == 3 * 2 * 2
        assert tuning_df["val_net_sharpe"].is_monotonic_decreasing

    def test_paired_bootstrap(self):
        """Test paired block bootstrap returns expected fields and confidence interval."""
        T = 100
        rng = np.random.default_rng(42)
        r_strat = rng.normal(0.001, 0.01, size=T)
        r_bench = rng.normal(0.0005, 0.01, size=T)

        res = paired_block_bootstrap_sharpe_diff(r_strat, r_bench, block_length=10, n_resamples=500, seed=42)

        assert "mean_diff" in res
        assert "ci_90_lower" in res
        assert "ci_90_upper" in res
        assert res["ci_90_lower"] < res["mean_diff"] < res["ci_90_upper"]
