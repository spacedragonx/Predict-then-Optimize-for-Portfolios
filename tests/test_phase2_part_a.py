"""
tests/test_phase2_part_a.py

Tests for baselines.py (Phase 2 Part A).

Alignment rule (matches prepro.py and baselines.py):
    y[t] is the return of day t+1.
    At decision row t, we know returns y[0]..y[t-1].
    Window: returns[max(0, t-window):t]

Test categories
---------------
A) No look-ahead: perturbing returns *after* row t must not change weights for
   rows <= t.
B) Weights validity: w >= 0, sum(w) ≈ 1, max(w) <= max_weight.
C) Toy cases:
   C1. Identity Σ, equal mu  → equal weights.
   C2. 2-asset problem        → closed-form KKT solution.
   C3. min_variance on diagonal Σ → weights ∝ 1/variance.
D) Inverse-vol: known σ → verify 1/σ normalisation.
E) Turnover penalty: large penalty → weights stay near prev_w.
"""

import sys
import os

import numpy as np
import pytest

# Make sure the repo root is importable when running from tests/ or repo root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from baselines import (
    rolling_covariance,
    mean_variance_weights,
    min_variance_weights,
    inverse_vol_weights,
    reset_failure_count,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
RNG = np.random.default_rng(42)
TOL = 1e-5   # tolerance for weight sum / non-negativity checks


def _random_returns(T: int, A: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 0.01, (T, A))


def _random_pd_cov(A: int, seed: int = 1) -> np.ndarray:
    """Small positive-definite covariance matrix."""
    rng = np.random.default_rng(seed)
    L = rng.normal(0, 0.01, (A, A))
    return L @ L.T + np.eye(A) * 1e-4


# ---------------------------------------------------------------------------
# A) No look-ahead
# ---------------------------------------------------------------------------

class TestNoLookahead:
    """
    Perturbing returns at indices >= t must leave rolling_covariance and
    inverse_vol_weights for rows <= t unchanged.
    """

    def test_rolling_cov_no_lookahead(self):
        T, A, t, window = 100, 5, 60, 30
        returns = _random_returns(T, A, seed=10)
        Sigma_before = rolling_covariance(returns, t, window)

        # Perturb future rows (>= t) dramatically
        returns_perturbed = returns.copy()
        returns_perturbed[t:] += 999.0
        Sigma_after = rolling_covariance(returns_perturbed, t, window)

        np.testing.assert_array_equal(
            Sigma_before, Sigma_after,
            err_msg="rolling_covariance changed after perturbing returns[t:]",
        )

    def test_inverse_vol_no_lookahead(self):
        T, A, t, window = 100, 5, 60, 30
        returns = _random_returns(T, A, seed=11)
        w_before = inverse_vol_weights(returns, t, window)

        returns_perturbed = returns.copy()
        returns_perturbed[t:] *= -99.0
        w_after = inverse_vol_weights(returns_perturbed, t, window)

        np.testing.assert_array_almost_equal(
            w_before, w_after, decimal=12,
            err_msg="inverse_vol_weights changed after perturbing returns[t:]",
        )

    def test_mean_variance_no_lookahead_via_cov(self):
        """
        Weights computed from Sigma(t) must not change when future returns change.
        (We test indirectly: same Sigma + mu → same weights.)
        """
        T, A, t, window = 120, 4, 70, 40
        returns = _random_returns(T, A, seed=12)
        Sigma = rolling_covariance(returns, t, window)
        mu = np.full(A, 0.001)
        w1, s1 = mean_variance_weights(mu, Sigma, gamma=10.0)

        # Perturb future returns, recompute Sigma (should be identical to above)
        returns2 = returns.copy()
        returns2[t:] += 100.0
        Sigma2 = rolling_covariance(returns2, t, window)
        w2, s2 = mean_variance_weights(mu, Sigma2, gamma=10.0)

        np.testing.assert_array_almost_equal(w1, w2, decimal=8)


# ---------------------------------------------------------------------------
# B) Weights validity
# ---------------------------------------------------------------------------

class TestWeightsValidity:

    def _check_valid(self, w: np.ndarray, max_weight: float | None = None):
        assert w.ndim == 1
        assert np.all(w >= -TOL), f"Negative weight: {w.min()}"
        assert abs(w.sum() - 1.0) < TOL, f"Weights don't sum to 1: {w.sum()}"
        if max_weight is not None:
            assert np.all(w <= max_weight + TOL), (
                f"max_weight={max_weight} violated: {w.max()}"
            )

    def test_mean_variance_no_cap(self):
        A = 6
        Sigma = _random_pd_cov(A, seed=20)
        mu = RNG.normal(0.001, 0.0005, A)
        w, success = mean_variance_weights(mu, Sigma, gamma=50.0)
        assert success
        self._check_valid(w)

    def test_mean_variance_with_cap(self):
        A = 6
        Sigma = _random_pd_cov(A, seed=21)
        mu = RNG.normal(0.001, 0.0005, A)
        cap = 0.3
        w, success = mean_variance_weights(mu, Sigma, gamma=50.0, max_weight=cap)
        assert success
        self._check_valid(w, max_weight=cap)

    def test_min_variance_no_cap(self):
        A = 5
        Sigma = _random_pd_cov(A, seed=22)
        w, success = min_variance_weights(Sigma)
        assert success
        self._check_valid(w)

    def test_min_variance_with_cap(self):
        A = 5
        Sigma = _random_pd_cov(A, seed=23)
        cap = 0.4
        w, success = min_variance_weights(Sigma, max_weight=cap)
        assert success
        self._check_valid(w, max_weight=cap)

    def test_inverse_vol_sums_to_one(self):
        T, A = 100, 7
        returns = _random_returns(T, A, seed=24)
        for t in [5, 30, 60, 99]:
            w = inverse_vol_weights(returns, t, window=30)
            assert w.ndim == 1
            assert abs(w.sum() - 1.0) < TOL, f"t={t}: sum={w.sum()}"
            assert np.all(w >= 0), f"t={t}: negative weights"

    def test_mean_variance_with_turnover(self):
        A = 5
        Sigma = _random_pd_cov(A, seed=25)
        mu = np.full(A, 0.001)
        prev_w = np.array([0.1, 0.3, 0.2, 0.25, 0.15])
        w, success = mean_variance_weights(
            mu, Sigma, gamma=20.0, prev_w=prev_w, turnover_penalty=0.001
        )
        assert success
        self._check_valid(w)


# ---------------------------------------------------------------------------
# C) Toy cases
# ---------------------------------------------------------------------------

class TestToyCases:

    def test_identity_cov_equal_mu_gives_equal_weights(self):
        """
        Σ = I, mu = c*1 (all equal) → mean-variance solution is equal weights
        regardless of gamma and c (by symmetry).
        """
        A = 8
        Sigma = np.eye(A)
        mu = np.full(A, 0.001)
        w, success = mean_variance_weights(mu, Sigma, gamma=10.0)
        assert success
        expected = np.full(A, 1.0 / A)
        np.testing.assert_array_almost_equal(w, expected, decimal=5)

    def test_2asset_closed_form(self):
        """
        2-asset unconstrained MV (no max-weight, no turnover).

        Closed-form via KKT for  max mu'w - (g/2) w'Σw,  s.t. sum(w)=1:
            Lagrangian: L = mu'w - (g/2) w'Σw - lambda(1'w - 1)
            FOC: mu - g*Σw - lambda*1 = 0  =>  w = (1/g) Σ^{-1}(mu - lambda*1)
            Summing: 1'w = 1  =>  lambda = (1'Σ^{-1}mu - g) / (1'Σ^{-1}1)
            w* = (1/g) Σ^{-1}(mu - lambda*1)

        We pick parameters so both w* components are in (0,1) to avoid the
        long-only constraint binding.
        """
        s1, s2 = 0.01, 0.02   # daily vols
        rho = 0.3
        Sigma = np.array([
            [s1**2,          rho * s1 * s2],
            [rho * s1 * s2,  s2**2        ],
        ])
        mu = np.array([0.0012, 0.0008])
        gamma = 20.0

        # Closed-form
        Sigma_inv = np.linalg.inv(Sigma)
        ones = np.ones(2)
        # lambda from sum constraint
        lam = (ones @ Sigma_inv @ mu - gamma) / (ones @ Sigma_inv @ ones)
        w_cf = (1.0 / gamma) * Sigma_inv @ (mu - lam * ones)

        # Both weights must be positive for the unconstrained optimum to be valid
        assert np.all(w_cf > 0), (
            "Test parameters give a corner solution; adjust them."
        )
        assert abs(w_cf.sum() - 1.0) < 1e-10

        w_opt, success = mean_variance_weights(mu, Sigma, gamma=gamma)
        assert success
        np.testing.assert_array_almost_equal(w_opt, w_cf, decimal=4,
            err_msg=f"Optimizer {w_opt} vs closed-form {w_cf}")

    def test_min_variance_diagonal_cov(self):
        """
        On a diagonal Σ = diag(v1, v2, v3, v4) with no correlations:
            w* ∝ 1/v_i  (inverse variance, not inverse vol)
        because  min_w  sum_i v_i * w_i^2  s.t. sum=1, w>=0.
        The KKT active constraint is sum=1 with no box constraint binding,
        so  2*v_i*w_i = lambda  =>  w_i ∝ 1/v_i.
        """
        variances = np.array([4e-4, 1e-4, 9e-4, 2.25e-4])  # vols: 2%, 1%, 3%, 1.5%
        A = len(variances)
        Sigma = np.diag(variances)

        w, success = min_variance_weights(Sigma)
        assert success

        inv_var = 1.0 / variances
        w_expected = inv_var / inv_var.sum()

        np.testing.assert_array_almost_equal(w, w_expected, decimal=4,
            err_msg=f"min_variance got {w}, expected {w_expected}")

    def test_min_variance_cap_binds(self):
        """With a tight cap, min-variance must still be valid."""
        variances = np.array([4e-4, 1e-4, 9e-4, 2.25e-4])
        Sigma = np.diag(variances)
        cap = 0.3
        w, success = min_variance_weights(Sigma, max_weight=cap)
        assert success
        assert np.all(w >= -TOL)
        assert abs(w.sum() - 1.0) < TOL
        assert np.all(w <= cap + TOL)


# ---------------------------------------------------------------------------
# D) Inverse-volatility
# ---------------------------------------------------------------------------

class TestInverseVol:

    def test_known_sigma(self):
        """
        Build a return series with analytically known std for each asset,
        then verify that inverse_vol_weights matches 1/sigma normalised.
        """
        A = 4
        window = 60
        t = window  # so the full window is used
        # Desired per-asset daily vols (std)
        target_sigma = np.array([0.01, 0.02, 0.005, 0.015])

        rng = np.random.default_rng(99)
        # Build series with *exact* std via Z-score scaling
        raw = rng.standard_normal((t, A))
        # De-mean and scale so std matches target exactly
        raw = raw - raw.mean(axis=0)
        raw = raw / raw.std(axis=0, ddof=1) * target_sigma
        # Place in a larger array; only rows [0:t] are used for decision row t
        returns = np.vstack([raw, np.zeros((10, A))])

        w = inverse_vol_weights(returns, t, window)

        inv_s = 1.0 / target_sigma
        w_expected = inv_s / inv_s.sum()
        np.testing.assert_array_almost_equal(w, w_expected, decimal=5,
            err_msg=f"inv-vol got {w}, expected {w_expected}")

    def test_equal_vol_gives_equal_weights(self):
        """If all assets have the same vol, inv-vol = equal weight.

        We build a T×A array where the *window slice* [0:window] has equal
        per-column std.  The function only sees that slice, so the computed
        sigmas are equal and weights should be 1/A.
        """
        T, A, window = 100, 5, 40
        rng = np.random.default_rng(55)
        raw = rng.standard_normal((T, A))
        # Standardise using only the window rows that the function will see,
        # so that std of raw[0:window] is exactly 0.01 for every column.
        window_slice = raw[:window]
        window_slice = window_slice / window_slice.std(axis=0, ddof=1) * 0.01
        raw[:window] = window_slice
        t = window   # decision row t → slice = raw[0:window]
        w = inverse_vol_weights(raw, t, window)
        expected = np.full(A, 1.0 / A)
        np.testing.assert_array_almost_equal(w, expected, decimal=5)

    def test_early_rows_fallback(self):
        """With fewer than 2 rows in window, return equal weights."""
        A = 4
        returns = _random_returns(10, A, seed=77)
        # t=1 → window slice = returns[0:1], only 1 row
        w = inverse_vol_weights(returns, t=1, window=60)
        expected = np.full(A, 1.0 / A)
        np.testing.assert_array_almost_equal(w, expected, decimal=10)


# ---------------------------------------------------------------------------
# E) Turnover penalty
# ---------------------------------------------------------------------------

class TestTurnoverPenalty:

    def test_large_penalty_stays_near_prev_w(self):
        """
        With a very large turnover_penalty the optimiser should barely move
        from prev_w. We accept |w - prev_w|_1 < 0.05 (< 5% aggregate shift).
        """
        A = 6
        Sigma = _random_pd_cov(A, seed=30)
        mu = RNG.normal(0.001, 0.001, A)
        prev_w = np.array([0.10, 0.20, 0.15, 0.25, 0.20, 0.10])

        # Very large penalty → almost no turnover
        w_large, success_large = mean_variance_weights(
            mu, Sigma, gamma=20.0, prev_w=prev_w, turnover_penalty=10.0
        )
        assert success_large
        l1_large = np.abs(w_large - prev_w).sum()
        assert l1_large < 0.05, (
            f"Large penalty: L1 turnover={l1_large:.4f}, expected < 0.05"
        )

    def test_zero_penalty_allows_larger_turnover(self):
        """
        Without a turnover penalty the solution is free to deviate from prev_w.
        (We only verify that it *can* differ; we don't assert a minimum distance.)
        """
        A = 6
        Sigma = _random_pd_cov(A, seed=31)
        # Strongly skewed mu to push weights away from equal
        mu = np.array([0.003, 0.0001, 0.0001, 0.0001, 0.0001, 0.0001])
        prev_w = np.full(A, 1.0 / A)

        w_free, success_free = mean_variance_weights(
            mu, Sigma, gamma=5.0, prev_w=prev_w, turnover_penalty=0.0
        )
        assert success_free
        # With high mu on asset 0 and low gamma the solver will concentrate there
        assert w_free[0] > 1.0 / A, (
            "Expected asset 0 to get more than equal weight"
        )

    def test_penalty_monotone_in_lambda(self):
        """
        As turnover_penalty increases, L1 turnover from prev_w should decrease
        (or at worst stay the same).
        """
        A = 5
        Sigma = _random_pd_cov(A, seed=32)
        mu = RNG.normal(0.001, 0.001, A)
        prev_w = np.full(A, 1.0 / A)

        lambdas = [0.0, 0.01, 0.1, 1.0, 10.0]
        turnovers = []
        for lam in lambdas:
            w, _ = mean_variance_weights(
                mu, Sigma, gamma=20.0, prev_w=prev_w, turnover_penalty=lam
            )
            turnovers.append(np.abs(w - prev_w).sum())

        # Each turnover should be <= previous (allow tiny numerical slack)
        for i in range(1, len(turnovers)):
            assert turnovers[i] <= turnovers[i - 1] + 1e-4, (
                f"Turnover increased from lambda={lambdas[i-1]} to "
                f"lambda={lambdas[i]}: {turnovers[i-1]:.6f} → {turnovers[i]:.6f}"
            )


# ---------------------------------------------------------------------------
# F) rolling_covariance edge cases
# ---------------------------------------------------------------------------

class TestRollingCovEdgeCases:

    def test_shape(self):
        A = 7
        returns = _random_returns(100, A, seed=50)
        Sigma = rolling_covariance(returns, t=80, window=30)
        assert Sigma.shape == (A, A)

    def test_positive_semidefinite(self):
        A = 5
        returns = _random_returns(200, A, seed=51)
        Sigma = rolling_covariance(returns, t=150, window=60)
        eigvals = np.linalg.eigvalsh(Sigma)
        assert np.all(eigvals >= -1e-10), f"Non-PSD: min eigenvalue {eigvals.min()}"

    def test_fewer_than_2_rows_gives_identity(self):
        A = 4
        returns = _random_returns(50, A, seed=52)
        # t=1 → slice returns[0:1], 1 row → fallback to identity
        Sigma = rolling_covariance(returns, t=1, window=60)
        np.testing.assert_array_equal(Sigma, np.eye(A))

    def test_window_does_not_exceed_available_data(self):
        """With t < window, should use all rows from 0 to t-1 (no error)."""
        A = 3
        returns = _random_returns(100, A, seed=53)
        # t=10, window=60 → uses returns[0:10] (10 rows, fine)
        Sigma = rolling_covariance(returns, t=10, window=60)
        assert Sigma.shape == (A, A)
