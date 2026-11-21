"""
baselines.py – Phase 2 Part A: Pure-optimisation building blocks (no neural nets).

Alignment rule (matches prepro.py):
    y[t] is the return of day t+1.
    At decision row t the last *known* return is y[t-1].
    Therefore the lookback window for row t is  returns[max(0, t-window) : t]
    (Python half-open slice, so it covers indices t-window … t-1).

All functions are deterministic given their inputs; no global state except the
solver-failure counter below.
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

# ---------------------------------------------------------------------------
# Solver-failure tracking
# ---------------------------------------------------------------------------
_solver_failures: int = 0  # module-level counter; reset with reset_failure_count()


def reset_failure_count() -> None:
    global _solver_failures
    _solver_failures = 0


def get_failure_count() -> int:
    return _solver_failures


# ---------------------------------------------------------------------------
# 1. Rolling covariance (Ledoit-Wolf)
# ---------------------------------------------------------------------------

def rolling_covariance(
    returns: np.ndarray,  # (T, A) full returns array
    t: int,               # decision row (0-indexed)
    window: int = 60,
) -> np.ndarray:
    """
    Ledoit-Wolf shrinkage covariance matrix using the last `window` rows of
    returns *known at the close of row t*.

    At decision row t we know returns y[0]..y[t-1], so we slice:
        returns[max(0, t - window) : t]       shape (<=window, A)

    Falls back to the identity matrix when fewer than 2 rows are available
    (can't estimate a covariance).

    Returns
    -------
    Sigma : ndarray, shape (A, A)
    """
    A = returns.shape[1]
    start = max(0, t - window)
    window_data = returns[start:t]  # rows known at close of row t-1

    if window_data.shape[0] < 2:
        # Not enough data – use identity so the caller can still optimise
        return np.eye(A)

    lw = LedoitWolf(assume_centered=False)
    lw.fit(window_data)
    return lw.covariance_


# ---------------------------------------------------------------------------
# 2. Mean-variance optimiser
# ---------------------------------------------------------------------------

def mean_variance_weights(
    mu: np.ndarray,                    # (A,) expected returns
    Sigma: np.ndarray,                 # (A, A) covariance matrix
    gamma: float,                      # risk-aversion coefficient
    max_weight: Optional[float] = None,
    prev_w: Optional[np.ndarray] = None,
    turnover_penalty: float = 0.0,
) -> tuple[np.ndarray, bool]:
    """
    Solve:
        max_w  mu'w - (gamma/2) w'Σw - turnover_penalty * |w - prev_w|_1
        s.t.   w >= 0,  sum(w) = 1,  [optional] w_i <= max_weight

    L1 turnover term via u/v split
    ------------------------------
    Introduce auxiliary variables u, v >= 0 such that:
        w - prev_w = u - v   (element-wise)
    Then  |w - prev_w|_1 = sum(u + v)  (because u,v >= 0 and at the optimum
    exactly one of u_i, v_i is non-zero for each i).

    Decision vector when turnover_penalty > 0:  x = [w (A), u (A), v (A)]
    Decision vector when turnover_penalty == 0: x = [w (A)]

    Returns
    -------
    weights : ndarray (A,)
    success  : bool   (False → fell back to equal or prev weights)
    """
    global _solver_failures
    A = mu.shape[0]
    _equal_w = np.full(A, 1.0 / A)

    # Build fallback early so we can return it on any failure
    fallback = prev_w.copy() if prev_w is not None else _equal_w

    use_turnover = (turnover_penalty > 0.0) and (prev_w is not None)

    if use_turnover:
        # Decision vector x = [w(A), u(A), v(A)]
        n = 3 * A

        def objective(x: np.ndarray) -> float:
            w = x[:A]
            u = x[A : 2 * A]
            v = x[2 * A :]
            return (
                -mu @ w
                + (gamma / 2.0) * w @ Sigma @ w
                + turnover_penalty * (u.sum() + v.sum())
            )

        def jac(x: np.ndarray) -> np.ndarray:
            w = x[:A]
            u = x[A : 2 * A]
            v = x[2 * A :]
            dw = -mu + gamma * (Sigma @ w)
            du = np.full(A, turnover_penalty)
            dv = np.full(A, turnover_penalty)
            return np.concatenate([dw, du, dv])

        # Bounds
        w_max = max_weight if max_weight is not None else 1.0
        bounds = [(0.0, w_max)] * A + [(0.0, None)] * (2 * A)

        # Equality constraints
        # 1) sum(w) = 1
        # 2) w - prev_w - u + v = 0  (element-wise, A constraints)
        def con_sum(x):
            return x[:A].sum() - 1.0

        def con_turnover(x):
            w = x[:A]
            u = x[A : 2 * A]
            v = x[2 * A :]
            return w - prev_w - u + v  # shape (A,)

        constraints = [
            {"type": "eq", "fun": con_sum},
            {"type": "eq", "fun": con_turnover},
        ]

        # Warm start: w = prev_w, u = v = 0
        x0 = np.concatenate([prev_w.copy(), np.zeros(A), np.zeros(A)])

    else:
        # Decision vector x = [w(A)]
        n = A

        def objective(x: np.ndarray) -> float:  # type: ignore[misc]
            return -mu @ x + (gamma / 2.0) * x @ Sigma @ x

        def jac(x: np.ndarray) -> np.ndarray:  # type: ignore[misc]
            return -mu + gamma * (Sigma @ x)

        w_max = max_weight if max_weight is not None else 1.0
        bounds = [(0.0, w_max)] * A

        def con_sum(x):  # type: ignore[misc]
            return x.sum() - 1.0

        constraints = [{"type": "eq", "fun": con_sum}]
        x0 = fallback.copy()

    # Run SLSQP
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = minimize(
            objective,
            x0,
            jac=jac,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-10, "maxiter": 1000},
        )

    if not result.success:
        _solver_failures += 1
        warnings.warn(
            f"mean_variance_weights: SLSQP failed ({result.message}). "
            f"Falling back. Total failures so far: {_solver_failures}",
            RuntimeWarning,
            stacklevel=2,
        )
        return fallback, False

    w = result.x[:A]

    # Clip numerical noise and renormalise
    w = np.clip(w, 0.0, None)
    w_sum = w.sum()
    if w_sum < 1e-12:
        return fallback, False
    w = w / w_sum

    return w, True


# ---------------------------------------------------------------------------
# 3. Minimum-variance portfolio
# ---------------------------------------------------------------------------

def min_variance_weights(
    Sigma: np.ndarray,
    max_weight: Optional[float] = None,
) -> tuple[np.ndarray, bool]:
    """
    Minimise w'Σw  s.t.  w >= 0, sum(w) = 1, [optional] w_i <= max_weight.

    Special case of mean_variance_weights with mu = 0 and gamma = 1
    (the gamma * w'Σw term is then identical to w'Σw up to a factor of 2
    which does not affect the argmin).

    Returns
    -------
    weights : ndarray (A,)
    success  : bool
    """
    A = Sigma.shape[0]
    mu_zero = np.zeros(A)
    return mean_variance_weights(
        mu=mu_zero,
        Sigma=Sigma,
        gamma=1.0,       # irrelevant when mu=0; objective is (1/2) w'Σw
        max_weight=max_weight,
        prev_w=None,
        turnover_penalty=0.0,
    )


# ---------------------------------------------------------------------------
# 4. Inverse-volatility portfolio
# ---------------------------------------------------------------------------

def inverse_vol_weights(
    returns: np.ndarray,  # (T, A) full returns array
    t: int,               # decision row (0-indexed)
    window: int = 60,
) -> np.ndarray:
    """
    Weights proportional to 1 / sigma_i, where sigma_i is the sample
    standard deviation of asset i computed over the same lookback window
    as rolling_covariance.

    Window: returns[max(0, t - window) : t]  (rows known at close of row t-1)

    If any sigma_i == 0 (constant return series), that asset receives equal
    weight (1/A) instead, and the whole vector is re-normalised.

    Returns
    -------
    weights : ndarray (A,)   sums to 1
    """
    A = returns.shape[1]
    _equal_w = np.full(A, 1.0 / A)

    start = max(0, t - window)
    window_data = returns[start:t]

    if window_data.shape[0] < 2:
        return _equal_w.copy()

    sigma = window_data.std(axis=0, ddof=1)   # (A,)

    if np.all(sigma == 0):
        return _equal_w.copy()

    # Inverse-vol; handle zero-sigma assets
    inv_sigma = np.where(sigma > 0, 1.0 / sigma, 0.0)

    # Replace zero-sigma assets with the average inv_sigma of non-zero assets
    # so they still participate (conservative: give them equal weight share)
    if np.any(sigma == 0):
        # Temporarily zero out those slots; renormalise rest; then set those
        # slots to 1/A and renormalise globally.
        inv_sigma_sum = inv_sigma.sum()
        if inv_sigma_sum < 1e-12:
            return _equal_w.copy()
        w_nonzero = inv_sigma / inv_sigma_sum
        # Slots with sigma==0 get 1/A weight, then renormalise
        n_zero = (sigma == 0).sum()
        w = w_nonzero.copy()
        w[sigma == 0] = 1.0 / A
        w = w / w.sum()
        return w

    w = inv_sigma / inv_sigma.sum()
    return w
