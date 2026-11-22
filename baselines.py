"""
baselines.py – Phase 2 optimisation + return-prediction building blocks.

═══════════════════════════════════════════════════════════════════════════
Part A  (optimisation, no neural nets)
═══════════════════════════════════════════════════════════════════════════
Alignment rule (matches prepro.py):
    y[t] is the return of day t+1.
    At decision row t the last *known* return is y[t-1].
    Therefore the lookback window for row t is  returns[max(0, t-window) : t]
    (Python half-open slice, so it covers indices t-window … t-1).

All optimisation functions are deterministic given their inputs; no global
state except the solver-failure counter below.

═══════════════════════════════════════════════════════════════════════════
Part B  (LSTM return predictor)
═══════════════════════════════════════════════════════════════════════════
ReturnPredictor  – LSTM + linear head, same architecture spine as PortfolioNet
                   but outputs raw (unbounded) return forecasts, trained with MSE.

train_return_predictor(data, seed, epochs)
    – Mirrors train_and_evaluate in main.py exactly:
        • same FinancialDataset / split_sample_ranges / SEQ_LEN
        • same optimiser (Adam, LR=1e-3), batch size, epoch count
        • best-on-validation-MSE model selection (lower is better)
    – Returns predictions for BOTH val AND test rows, aligned to the same
      sample indices / dates as SPO's samples.

ensemble_predictions(pred_list)
    – Average predicted returns across multiple seeds.
      Shape: (n_seeds, T, A) → (T, A).  Call once per split (val, test).
      The average of unbiased predictors is itself unbiased and has lower
      variance, so ensembling is worth at least a small diagnostic check.

stage1_diagnostics(pred, realized)
    – Computes MSE, mean daily cross-sectional Spearman rank IC, and
      directional accuracy for the TEST period on:
        • the LSTM predictor
        • a zero predictor  (always predict 0)
        • a train-mean predictor  (predict the per-asset mean of train returns)
      Returns a dict of dicts.
"""

from __future__ import annotations

import random
import warnings
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Ridge
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

from config import SEQ_LEN, HIDDEN_SIZE, BATCH_SIZE, LR, EPOCHS
from models import FinancialDataset, split_sample_ranges
from metrics import summarize
import app_data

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



# ===========================================================================
# Part B – LSTM Return Predictor
# ===========================================================================

def _set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ReturnPredictor(nn.Module):
    """
    LSTM + dropout + linear head predicting next-day simple returns for A assets.

    Architecture mirrors PortfolioNet deliberately:
        input_size  = num_assets * num_features   (same flattened feature vec)
        hidden_size = hidden_size                 (same default: 64)
        output      = linear head → (Batch, A)   (unbounded, trained with MSE)

    Calibration enhancements (Phase 2 Part B fix):
        1. Output head initialized with small weights (normal 0, 1e-3) and zero bias
        2. Configurable dropout before the linear head (default 0.2)
    """

    def __init__(self, num_assets: int, num_features: int,
                 hidden_size: int = HIDDEN_SIZE,
                 dropout: float = 0.2):
        super().__init__()
        self.num_assets = num_assets
        self.num_features = num_features
        self.hidden_size = hidden_size
        self.dropout_rate = dropout

        self.lstm = nn.LSTM(
            input_size=num_assets * num_features,
            hidden_size=hidden_size,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(hidden_size, num_assets)

        # Output head initialized with small weights and zero bias
        nn.init.normal_(self.fc.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (Batch, Time, Assets, Features)
        B, T, A, F = x.shape
        x = x.reshape(B, T, A * F)
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])
        return self.fc(out)   # (Batch, A)  — no activation


@torch.no_grad()
def _predict_sequence(
    model: nn.Module,
    dataset: FinancialDataset,
    sample_range: range,
    device: torch.device,
    batch_size: int = 256,
    target_mean: np.ndarray | None = None,
    target_std: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Run model over a contiguous range of samples.

    If target_mean and target_std are provided, predictions are de-standardized
    back into raw return units: y = y_std * target_std + target_mean.
    Realized returns are always returned in raw units.

    Returns
    -------
    pred     : (T, A) float64 numpy array of predicted returns
    realized : (T, A) float64 numpy array of realized returns  (y targets)
    """
    model.eval()
    idxs = list(sample_range)
    pred_list, real_list = [], []
    for start in range(0, len(idxs), batch_size):
        chunk = idxs[start: start + batch_size]
        xb = torch.stack([dataset[i][0] for i in chunk]).to(device)
        yb = torch.stack([dataset[i][1] for i in chunk])
        pred_list.append(model(xb).cpu())
        real_list.append(yb)
    pred = torch.cat(pred_list).numpy().astype(np.float64)
    real = torch.cat(real_list).numpy().astype(np.float64)

    if target_mean is not None and target_std is not None:
        pred = pred * target_std + target_mean

    return pred, real


def train_return_predictor(
    data: dict,
    seed: int = 42,
    epochs: int = 100,
    hidden_size: int = HIDDEN_SIZE,
    lr: float = LR,
    batch_size: int = BATCH_SIZE,
    dropout: float = 0.2,
    weight_decay: float = 1e-4,
    patience: int = 10,
    device: torch.device | None = None,
    verbose: bool = True,
) -> dict:
    """
    Train a ReturnPredictor with MSE loss and return predictions for val and
    test rows.

    Calibration features:
        • Targets standardized using TRAIN-only mean/std; predictions converted back
        • Small output head initialization (std=1e-3, bias=0)
        • Adam weight decay (1e-4) and dropout (0.2)
        • Up to `epochs` (default 100) with early stopping on validation MSE (patience 10)
        • Shrunk-LSTM option evaluated on validation set (k in [0, 1])

    Returns
    -------
    dict with predictions, target scales, model, metrics, and shrinkage factor.
    """
    _set_seed(seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X, y = data["X"], data["y"]
    tickers = data["tickers"]
    target_dates = data["target_dates"]
    train_end = data["train_end"]
    val_end = data["val_end"]

    num_assets = len(tickers)
    num_features = X.shape[1] // num_assets

    dataset = FinancialDataset(X, y, num_assets, seq_len=SEQ_LEN)
    ranges = split_sample_ranges(len(X), SEQ_LEN, train_end, val_end)

    # Standardize targets with TRAIN-only mean and std
    train_target_rows = [dataset.target_row(i) for i in ranges["train"]]
    y_train = y[train_target_rows]  # (N_train, A)
    target_mean_t = y_train.mean(dim=0, keepdim=True)  # (1, A)
    target_std_t = y_train.std(dim=0, keepdim=True)    # (1, A)
    target_std_t = torch.clamp(target_std_t, min=1e-8)

    target_mean_dev = target_mean_t.to(device)
    target_std_dev = target_std_t.to(device)
    target_mean_np = target_mean_t.squeeze(0).cpu().numpy().astype(np.float64)  # (A,)
    target_std_np = target_std_t.squeeze(0).cpu().numpy().astype(np.float64)    # (A,)

    train_ds = Subset(dataset, ranges["train"])
    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=False, drop_last=True)

    model = ReturnPredictor(num_assets, num_features,
                            hidden_size=hidden_size, dropout=dropout).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    mse_loss = nn.MSELoss()

    best_val_mse = np.inf
    best_state = None
    best_epoch = -1
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for X_seq, y_next in train_loader:
            X_seq = X_seq.to(device)
            y_next_std = (y_next.to(device) - target_mean_dev) / target_std_dev
            optimizer.zero_grad()
            pred_std = model(X_seq)
            loss = mse_loss(pred_std, y_next_std)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        # Validation MSE in raw return units
        val_pred, val_real = _predict_sequence(
            model, dataset, ranges["val"], device,
            target_mean=target_mean_np, target_std=target_std_np,
        )
        val_mse = float(np.mean((val_pred - val_real) ** 2))

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch
            best_state = {k: t.detach().cpu().clone()
                          for k, t in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch} (no improvement for {patience} epochs; best epoch {best_epoch}).")
                break

        if verbose and ((epoch % 5 == 0) or epoch == 1 or epoch == epochs):
            print(f"Epoch {epoch:>3}/{epochs} | "
                  f"train MSE (std): {epoch_loss / len(train_loader):.6f} | "
                  f"val MSE: {val_mse:.6e}")

    # Load best checkpoint
    model.load_state_dict(best_state)
    hit_epoch_limit = (best_epoch == epochs)
    if verbose:
        print(f"Selected epoch {best_epoch} (val MSE: {best_val_mse:.6e}, hit_limit: {hit_epoch_limit})")

    # Produce predictions for val and test at best epoch in raw return units
    val_pred, val_real = _predict_sequence(
        model, dataset, ranges["val"], device,
        target_mean=target_mean_np, target_std=target_std_np,
    )
    test_pred, test_real = _predict_sequence(
        model, dataset, ranges["test"], device,
        target_mean=target_mean_np, target_std=target_std_np,
    )

    val_dates = [target_dates[dataset.target_row(i)] for i in ranges["val"]]
    test_dates = [target_dates[dataset.target_row(i)] for i in ranges["test"]]

    # Shrunk-LSTM: select optimal k in [0, 1] on validation ONLY
    k_grid = np.linspace(0.0, 1.0, 21)
    best_k = 1.0
    best_val_mse_shrunk = np.inf
    for k in k_grid:
        k_val_mse = float(np.mean((k * val_pred - val_real) ** 2))
        if k_val_mse < best_val_mse_shrunk:
            best_val_mse_shrunk = k_val_mse
            best_k = float(k)

    val_pred_shrunk = best_k * val_pred
    test_pred_shrunk = best_k * test_pred

    return {
        "val_pred": val_pred,
        "val_realized": val_real,
        "val_dates": val_dates,
        "test_pred": test_pred,
        "test_realized": test_real,
        "test_dates": test_dates,
        "best_epoch": best_epoch,
        "best_val_mse": best_val_mse,
        "hit_epoch_limit": hit_epoch_limit,
        "total_epochs": epoch,
        "target_mean": target_mean_np,
        "target_std": target_std_np,
        "best_k": best_k,
        "val_pred_shrunk": val_pred_shrunk,
        "test_pred_shrunk": test_pred_shrunk,
        "best_val_mse_shrunk": best_val_mse_shrunk,
        "model": model,
        "ranges": ranges,
        "dataset": dataset,
        "seed": seed,
    }


class RidgePredictor:
    """
    Linear Ridge regression mapping flattened last-day features to next-day returns.
    """
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.model = Ridge(alpha=alpha, fit_intercept=True)

    def fit(self, X: np.ndarray, y: np.ndarray) -> RidgePredictor:
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)


def train_ridge_predictor(
    data: dict,
    alphas: list[float] | None = None,
    verbose: bool = True,
) -> dict:
    """
    Fit RidgePredictor on flattened last-day features of each sample window.
    Alpha is chosen on VALIDATION set MSE only.

    Parameters
    ----------
    data   : preprocessed data dict
    alphas : list of candidate regularisation strengths

    Returns
    -------
    dict with identical interface to train_return_predictor:
        val_pred, val_realized, val_dates, test_pred, test_realized, test_dates,
        best_alpha, best_val_mse, model, ranges, dataset
    """
    if alphas is None:
        alphas = [1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0, 1000.0, 1e4, 1e5]

    X, y = data["X"], data["y"]
    tickers = data["tickers"]
    target_dates = data["target_dates"]
    train_end = data["train_end"]
    val_end = data["val_end"]

    num_assets = len(tickers)
    dataset = FinancialDataset(X, y, num_assets, seq_len=SEQ_LEN)
    ranges = split_sample_ranges(len(X), SEQ_LEN, train_end, val_end)

    # Flattened last-day feature vector: X[target_row(i)] for sample i
    def extract_xy(sample_range):
        rows = [dataset.target_row(i) for i in sample_range]
        X_mat = X[rows].numpy().astype(np.float64)   # (N, A*F)
        y_mat = y[rows].numpy().astype(np.float64)   # (N, A)
        return X_mat, y_mat

    X_train, y_train = extract_xy(ranges["train"])
    X_val, y_val = extract_xy(ranges["val"])
    X_test, y_test = extract_xy(ranges["test"])

    best_alpha = alphas[0]
    best_val_mse = np.inf

    for a in alphas:
        r = RidgePredictor(alpha=a).fit(X_train, y_train)
        pred_val = r.predict(X_val)
        val_mse = float(np.mean((pred_val - y_val) ** 2))
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_alpha = a

    # Final model using best_alpha chosen on validation
    best_model = RidgePredictor(alpha=best_alpha).fit(X_train, y_train)
    val_pred = best_model.predict(X_val)
    test_pred = best_model.predict(X_test)

    val_dates = [target_dates[dataset.target_row(i)] for i in ranges["val"]]
    test_dates = [target_dates[dataset.target_row(i)] for i in ranges["test"]]

    if verbose:
        print(f"Ridge selected alpha: {best_alpha:g} (val MSE: {best_val_mse:.6e})")

    return {
        "val_pred": val_pred,
        "val_realized": y_val,
        "val_dates": val_dates,
        "test_pred": test_pred,
        "test_realized": y_test,
        "test_dates": test_dates,
        "best_alpha": best_alpha,
        "best_val_mse": best_val_mse,
        "model": best_model,
        "ranges": ranges,
        "dataset": dataset,
    }


def train_shrunk_lstm(data: dict, **kwargs) -> dict:
    """
    Train ReturnPredictor and return the shrunk-LSTM predictions (k in [0, 1] chosen on validation).
    Returns dict matching train_return_predictor interface with test_pred/val_pred set to shrunk predictions.
    """
    res = train_return_predictor(data, **kwargs)
    res_shrunk = dict(res)
    res_shrunk["val_pred_raw"] = res["val_pred"]
    res_shrunk["test_pred_raw"] = res["test_pred"]
    res_shrunk["val_pred"] = res["val_pred_shrunk"]
    res_shrunk["test_pred"] = res["test_pred_shrunk"]
    res_shrunk["best_val_mse"] = res["best_val_mse_shrunk"]
    return res_shrunk


def ensemble_predictions(pred_list: list[np.ndarray]) -> np.ndarray:
    """
    Average predicted returns across multiple seeds.

    Parameters
    ----------
    pred_list : list of (T, A) float64 ndarrays
        One array per seed, all with the same shape.

    Returns
    -------
    (T, A) float64 ndarray  — element-wise mean across seeds.

    Rationale
    ---------
    If each predictor has zero bias and independent noise, the ensemble mean
    has the same bias and variance reduced by 1/n_seeds.  In practice, the
    models share architecture and training data, so the gains are smaller but
    still real: different random initialisations explore different local minima
    and averaging them smooths out seed-specific artefacts.

    Usage
    -----
        results = [train_return_predictor(data, seed=s) for s in [42, 7, 13]]
        test_pred_ens = ensemble_predictions([r["test_pred"] for r in results])
        val_pred_ens  = ensemble_predictions([r["val_pred"]  for r in results])
    """
    stacked = np.stack(pred_list, axis=0)   # (n_seeds, T, A)
    return stacked.mean(axis=0)              # (T, A)


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def _diag_one(pred: np.ndarray, realized: np.ndarray) -> dict:
    """
    Compute MSE, mean cross-sectional Spearman IC, and directional accuracy
    for one predictor on the TEST period.

    Parameters
    ----------
    pred      : (T, A) predicted returns
    realized  : (T, A) realized returns

    Returns
    -------
    dict with keys: "mse", "mean_ic", "dir_accuracy"

    Notes
    -----
    Spearman IC (Information Coefficient):
        Each day t, rank the A assets by predicted return and by realized
        return; compute Spearman correlation between the two rank vectors.
        The mean over all T days is the standard "IC" reported in the factor
        literature.  An IC > 0 means the predictor has monotone directional
        skill; IC > 0.05 is considered useful in practice.

    Directional accuracy:
        Fraction of (t, asset) pairs where sign(pred) == sign(realized).
        A random predictor scores ~0.5; better is higher.
    """
    T, A = pred.shape

    mse = float(np.mean((pred - realized) ** 2))

    # Cross-sectional Spearman IC per day
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ic_per_day = np.array([
            spearmanr(pred[t], realized[t]).statistic
            for t in range(T)
        ])
    # spearmanr returns nan when variance is 0 (e.g. all-zero predictor on a
    # day where all realized returns happen to be equal). Drop those nans.
    valid = ~np.isnan(ic_per_day)
    mean_ic = float(np.mean(ic_per_day[valid])) if valid.any() else float("nan")

    dir_acc = float(np.mean(np.sign(pred) == np.sign(realized)))

    return {"mse": mse, "mean_ic": mean_ic, "dir_accuracy": dir_acc}


def stage1_diagnostics(
    pred: np.ndarray | dict[str, np.ndarray],
    realized: np.ndarray,
    train_realized: np.ndarray | None = None,
    extra_preds: dict[str, np.ndarray] | None = None,
) -> dict:
    """
    Evaluate return predictors and naive baselines on the TEST period.

    Parameters
    ----------
    pred           : (T, A) predicted returns (named 'lstm'), or dict of named predictions
    realized       : (T, A) realized returns for the test period
    train_realized : (N_train, A) realized returns for the TRAIN period
                     (used to compute the train-mean baseline).
    extra_preds    : optional dict of additional {name: (T, A) prediction}

    Returns
    -------
    dict of {predictor_name: {"mse", "mean_ic", "dir_accuracy"}}, always including
    'zero' and 'train_mean'.
    """
    T, A = realized.shape
    result: dict = {}

    if isinstance(pred, dict):
        for name, p_arr in pred.items():
            result[name] = _diag_one(np.asarray(p_arr, dtype=np.float64), realized)
    else:
        result["lstm"] = _diag_one(np.asarray(pred, dtype=np.float64), realized)

    if extra_preds is not None:
        for name, p_arr in extra_preds.items():
            result[name] = _diag_one(np.asarray(p_arr, dtype=np.float64), realized)

    zero_pred = np.zeros_like(realized)
    result["zero"] = _diag_one(zero_pred, realized)

    if train_realized is not None:
        train_mean = train_realized.mean(axis=0)         # (A,)
    else:
        # If train_realized is not provided, fallback to realized.mean(axis=0)
        train_mean = realized.mean(axis=0)
    mean_pred = np.broadcast_to(train_mean, (T, A))  # (T, A)
    result["train_mean"] = _diag_one(mean_pred, realized)

    return result


def print_diagnostics(diag: dict, title: str = "Stage-1 Diagnostics") -> None:
    """Pretty-print the diagnostics table returned by stage1_diagnostics."""
    print(f"\n{'=' * 68}")
    print(f"  {title}")
    print(f"{'=' * 68}")
    header = f"  {'Predictor':<24} {'MSE':>14} {'Mean IC':>10} {'Dir Acc':>10}"
    print(header)
    print(f"  {'-'*64}")
    labels = {
        "lstm":        "LSTM (raw)",
        "shrunk_lstm": "Shrunk LSTM (val k)",
        "ridge":       "Ridge (val alpha)",
        "zero":        "Zero predictor",
        "train_mean":  "Train-mean predictor",
    }
    order = ["lstm", "shrunk_lstm", "ridge", "zero", "train_mean"]
    for key in order:
        if key in diag:
            d = diag[key]
            lbl = labels.get(key, key)
            if key == "zero":
                ic_str = "       n/a"
                acc_str = "       n/a"
            else:
                ic_str = f"{d['mean_ic']:10.4f}" if not np.isnan(d["mean_ic"]) else "       n/a"
                acc_str = f"{d['dir_accuracy']:10.4f}"
            print(f"  {lbl:<24} {d['mse']:14.6e} {ic_str} {acc_str}")
    for key, d in diag.items():
        if key not in order:
            ic_str = f"{d['mean_ic']:10.4f}" if not np.isnan(d["mean_ic"]) else "       n/a"
            acc_str = f"{d['dir_accuracy']:10.4f}"
            print(f"  {key:<24} {d['mse']:14.6e} {ic_str} {acc_str}")
    print(f"{'=' * 68}\n")



# ===========================================================================
# Part C – Two-Stage Mean-Variance & Validation Tuning
# ===========================================================================

def two_stage_weights(
    pred_returns: pd.DataFrame | np.ndarray,
    asset_returns: pd.DataFrame | np.ndarray,
    params: dict,
    decision_rows: list[int] | None = None,
    dates: list[str] | pd.Index | None = None,
    tickers: list[str] | None = None,
) -> tuple[pd.DataFrame, int]:
    """
    Compute two-stage portfolio weights for a sequence of decision days.

    At each decision row t:
      1. Estimates Sigma using rolling_covariance on past returns strictly up to day t-1.
      2. Uses pred_returns[k] as expected returns mu.
      3. Solves mean_variance_weights(mu, Sigma, gamma, max_weight, prev_w, turnover_penalty).
      4. Carries prev_w sequentially across steps.

    Parameters
    ----------
    pred_returns : pd.DataFrame or np.ndarray of shape (T, A)
        Expected next-day returns predicted at the close of each decision day.
    asset_returns : pd.DataFrame or np.ndarray of shape (N_total, A) or (T, A)
        Historical realized asset returns. Lookback covariance is calculated
        using only returns known strictly before or at decision row t.
    params : dict
        - 'gamma': float, risk aversion coefficient
        - 'max_weight': float or None, maximum per-asset weight cap
        - 'turnover_penalty': float, L1 turnover penalty parameter
        - 'window': int, covariance lookback window (default 60)
        - 'init_weight': np.ndarray or None, weights prior to step 0
    decision_rows : list[int] or None
        Row indices t in asset_returns corresponding to each decision day.
        If None and len(asset_returns) == len(pred_returns), t = k is assumed.
    dates : list[str] or pd.Index or None
        Dates for the output DataFrame index.
    tickers : list[str] or None
        Asset column names for output DataFrame.

    Returns
    -------
    weights_df : pd.DataFrame of shape (T, A)
    solver_failures : int
    """
    if isinstance(pred_returns, pd.DataFrame):
        if tickers is None:
            tickers = pred_returns.columns.tolist()
        if dates is None:
            dates = pred_returns.index
        pred_mat = pred_returns.to_numpy(dtype=np.float64)
    else:
        pred_mat = np.asarray(pred_returns, dtype=np.float64)

    if isinstance(asset_returns, pd.DataFrame):
        if tickers is None:
            tickers = asset_returns.columns.tolist()
        asset_mat = asset_returns.to_numpy(dtype=np.float64)
    else:
        asset_mat = np.asarray(asset_returns, dtype=np.float64)

    T, A = pred_mat.shape
    if tickers is None:
        tickers = [f"A{i}" for i in range(A)]
    if dates is None:
        dates = pd.Index(range(T))

    window = int(params.get("window", 60))
    gamma = float(params["gamma"])
    max_weight = params.get("max_weight", None)
    if max_weight is not None and max_weight < 0:
        max_weight = None
    turnover_penalty = float(params.get("turnover_penalty", 0.0))

    init_weight = params.get("init_weight")
    if init_weight is None:
        prev_w = np.full(A, 1.0 / A, dtype=np.float64)
    else:
        prev_w = np.asarray(init_weight, dtype=np.float64).copy()

    weights_list = []
    solver_failures = 0

    for k in range(T):
        if decision_rows is not None:
            t = decision_rows[k]
        else:
            t = k

        Sigma = rolling_covariance(asset_mat, t, window=window)
        mu = pred_mat[k]

        w, success = mean_variance_weights(
            mu=mu,
            Sigma=Sigma,
            gamma=gamma,
            max_weight=max_weight,
            prev_w=prev_w,
            turnover_penalty=turnover_penalty,
        )

        if not success:
            solver_failures += 1

        weights_list.append(w)
        prev_w = w

    weights_df = pd.DataFrame(weights_list, index=dates, columns=tickers)
    return weights_df, solver_failures


def paired_block_bootstrap_sharpe_diff(
    ret_strategy: np.ndarray | pd.Series,
    ret_benchmark: np.ndarray | pd.Series,
    block_length: int = 10,
    n_resamples: int = 2000,
    seed: int = 42,
    alpha: float = 0.10,
) -> dict:
    """
    Paired moving block-bootstrap of the net Sharpe DIFFERENCE vs benchmark.

    Parameters
    ----------
    ret_strategy : (T,) array of daily net returns
    ret_benchmark : (T,) array of daily net returns (e.g. Equal Weight)
    block_length : length of each bootstrap block (default 10)
    n_resamples : number of bootstrap iterations (default 2000)
    seed : random seed
    alpha : significance level (0.10 for 90% confidence interval)

    Returns
    -------
    dict:
        "mean_diff": float
        "ci_90_lower": float
        "ci_90_upper": float
        "prob_positive": float
    """
    rs = np.asarray(ret_strategy, dtype=np.float64)
    rb = np.asarray(ret_benchmark, dtype=np.float64)
    assert len(rs) == len(rb), "Return series must have equal length"
    T = len(rs)

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(T / block_length))

    diffs = np.empty(n_resamples, dtype=np.float64)

    for b in range(n_resamples):
        starts = rng.integers(0, T - block_length + 1, size=n_blocks)
        indices = np.concatenate([np.arange(s, s + block_length) for s in starts])[:T]

        rs_b = rs[indices]
        rb_b = rb[indices]

        s_s = (rs_b.mean() / (rs_b.std(ddof=1) + 1e-12)) * np.sqrt(252)
        s_b = (rb_b.mean() / (rb_b.std(ddof=1) + 1e-12)) * np.sqrt(252)
        diffs[b] = s_s - s_b

    mean_diff = float(np.mean(diffs))
    ci_lower = float(np.percentile(diffs, 100 * (alpha / 2)))
    ci_upper = float(np.percentile(diffs, 100 * (1 - alpha / 2)))
    prob_pos = float(np.mean(diffs > 0))

    return {
        "mean_diff": mean_diff,
        "ci_90_lower": ci_lower,
        "ci_90_upper": ci_upper,
        "prob_positive": prob_pos,
    }


def tune_two_stage(
    val_pred: pd.DataFrame | np.ndarray,
    all_returns: pd.DataFrame | np.ndarray,
    val_decision_rows: list[int],
    val_realized_returns: pd.DataFrame,
    val_dates: list[str] | pd.Index,
    tickers: list[str],
    gamma_grid: list[float] | None = None,
    max_weight_grid: list[float | None] | None = None,
    turnover_penalty_grid: list[float] | None = None,
    fee_bps: float = 5.0,
    val_end_date: str | None = None,
    verbose: bool = True,
) -> tuple[dict, pd.DataFrame]:
    """
    Grid search for two-stage parameters scoring ONLY on validation rows by net Sharpe.

    Parameters
    ----------
    val_pred : (N_val, A) predicted returns on validation split
    all_returns : full realized return matrix (N_total, A)
    val_decision_rows : list of row indices t in all_returns for validation days
    val_realized_returns : (N_val, A) realized returns DataFrame indexed by date
    val_dates : list of date strings for validation split
    tickers : list of asset ticker names
    gamma_grid : list of risk aversion values (default 10 log-spaced values from 0.1 to 1000)
    max_weight_grid : [None, 0.25]
    turnover_penalty_grid : [0.0, 0.0005, 0.002, 0.005]
    fee_bps : transaction fee for scoring (default 5.0 bps)
    val_end_date : expected last validation date (strict assertion against leakage)

    Returns
    -------
    best_params : dict
    tuning_df : pd.DataFrame of all evaluated configs sorted by val_net_sharpe descending
    """
    if val_end_date is not None:
        assert str(val_dates[-1]) == str(val_end_date), (
            f"Tuning dates must strictly end at validation end date {val_end_date}, but got {val_dates[-1]}"
        )

    if gamma_grid is None:
        gamma_grid = np.logspace(np.log10(0.1), np.log10(1000.0), 10).tolist()
    if max_weight_grid is None:
        max_weight_grid = [None, 0.25]
    if turnover_penalty_grid is None:
        turnover_penalty_grid = [0.0, 0.0005, 0.002, 0.005]

    def run_eval(gammas):
        records = []
        for g in gammas:
            for mw in max_weight_grid:
                for tp in turnover_penalty_grid:
                    params = {
                        "gamma": float(g),
                        "max_weight": mw,
                        "turnover_penalty": float(tp),
                        "window": 60,
                    }
                    w_df, failures = two_stage_weights(
                        pred_returns=val_pred,
                        asset_returns=all_returns,
                        params=params,
                        decision_rows=val_decision_rows,
                        dates=val_dates,
                        tickers=tickers,
                    )
                    rec = app_data.recost(w_df, val_realized_returns, fee_bps=fee_bps)
                    s = summarize(rec["net"], turnover=rec["turnover"])

                    records.append({
                        "gamma": float(g),
                        "max_weight": mw if mw is not None else -1.0,
                        "turnover_penalty": float(tp),
                        "val_net_sharpe": s["sharpe"],
                        "val_ann_return": s["ann_return"],
                        "val_ann_vol": s["ann_vol"],
                        "val_turnover": s.get("annual_turnover", 0.0),
                        "val_max_drawdown": s["max_drawdown"],
                        "val_total_return": s["total_return"],
                        "solver_failures": failures,
                    })
        return records

    if verbose:
        print(f"Running grid search over {len(gamma_grid)} gammas x {len(max_weight_grid)} caps x {len(turnover_penalty_grid)} penalties = {len(gamma_grid)*len(max_weight_grid)*len(turnover_penalty_grid)} configurations...")

    records = run_eval(gamma_grid)
    tuning_df = pd.DataFrame(records).sort_values("val_net_sharpe", ascending=False).reset_index(drop=True)

    # Check if best gamma sits at either edge of gamma_grid
    best_gamma = tuning_df.iloc[0]["gamma"]
    min_gamma = min(gamma_grid)
    max_gamma = max(gamma_grid)

    extended_gammas = []
    if np.isclose(best_gamma, min_gamma):
        # Extend downwards
        extended_gammas = [min_gamma / 10.0, min_gamma / 3.0]
        if verbose:
            print(f"Best gamma {best_gamma} hit lower edge. Extending grid with: {extended_gammas}")
    elif np.isclose(best_gamma, max_gamma):
        # Extend upwards
        extended_gammas = [max_gamma * 3.0, max_gamma * 10.0]
        if verbose:
            print(f"Best gamma {best_gamma} hit upper edge. Extending grid with: {extended_gammas}")

    if extended_gammas:
        extra_records = run_eval(extended_gammas)
        tuning_df = pd.concat([tuning_df, pd.DataFrame(extra_records)], ignore_index=True)
        tuning_df = tuning_df.sort_values("val_net_sharpe", ascending=False).reset_index(drop=True)

    best_row = tuning_df.iloc[0]
    best_mw = best_row["max_weight"] if best_row["max_weight"] > 0 else None
    best_params = {
        "gamma": float(best_row["gamma"]),
        "max_weight": best_mw,
        "turnover_penalty": float(best_row["turnover_penalty"]),
        "window": 60,
    }

    if verbose:
        print(f"Optimal validation config: gamma={best_params['gamma']}, max_weight={best_params['max_weight']}, turnover_penalty={best_params['turnover_penalty']}")
        print(f"Validation net Sharpe: {best_row['val_net_sharpe']:.4f}")

    return best_params, tuning_df
