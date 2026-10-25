"""
Core library for the SPO portfolio project.

Contents
--------
FinancialDataset   : rolling-window dataset (alignment fixed in Phase 0)
PortfolioNet       : LSTM policy network (features -> long-only weights)
spo_sharpe_loss    : differentiable negative Sharpe with turnover costs,
                     correct across mini-batch boundaries (Phase 0)
split_sample_ranges: chronological train/val/test sample ranges
evaluate_sequence  : run a model over a contiguous slice, return gross/net returns
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset


# ==========================================
# 1. DATASET
# ==========================================
class FinancialDataset(Dataset):
    """
    X: Tensor (time, features_total)   -- features known at the close of row t
    y: Tensor (time, num_assets)       -- y[t] = simple return from close t to close t+1

    Sample i uses rows i .. i+seq_len-1 as the input window. The window's last
    row is t = i + seq_len - 1, so the matching target is y[t]:
    the NEXT-day return after the last observed row.

    (Phase 0 fix: the original code used y[i + seq_len], i.e. the return one
    day LATER than the day after the window, skipping a day.)
    """

    def __init__(self, X, y, num_assets, seq_len=20):
        self.seq_len = seq_len
        self.num_assets = num_assets
        self.feats_per_asset = X.shape[1] // num_assets

        # (time, features_total) -> (time, assets, features)
        self.X = X.reshape(-1, num_assets, self.feats_per_asset)
        self.y = y

    def __len__(self):
        return len(self.X) - self.seq_len + 1

    def __getitem__(self, idx):
        X_seq = self.X[idx: idx + self.seq_len]      # (T, A, F)
        y_next = self.y[idx + self.seq_len - 1]      # (A,)  next-day return
        return X_seq, y_next

    def target_row(self, idx):
        """Row index t of the feature window's last day for sample idx."""
        return idx + self.seq_len - 1


def split_sample_ranges(n_rows, seq_len, train_end, val_end):
    """
    Convert row-based split points into sample-index ranges.

    train_end / val_end are row indices: a sample whose window ends at row t
    belongs to train if t < train_end, val if train_end <= t < val_end,
    test if t >= val_end. Windows may look back into earlier splits' rows
    (that is only past information), but targets never cross a boundary.
    """
    n_samples = n_rows - seq_len + 1
    a = train_end - seq_len + 1
    b = val_end - seq_len + 1
    return {
        "train": range(0, a),
        "val": range(a, b),
        "test": range(b, n_samples),
    }


# ==========================================
# 2. THE MODEL (The Policy Network)
# ==========================================
class PortfolioNet(nn.Module):
    def __init__(self, num_assets, num_features, hidden_size=64):
        super().__init__()

        self.num_assets = num_assets
        self.num_features = num_features
        self.hidden_size = hidden_size

        self.lstm = nn.LSTM(
            input_size=num_assets * num_features,
            hidden_size=hidden_size,
            batch_first=True,
        )

        self.fc = nn.Linear(hidden_size, num_assets)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        # x: (Batch, Time, Assets, Features)
        B, T, A, F = x.shape
        x = x.reshape(B, T, A * F)

        out, _ = self.lstm(x)
        out = out[:, -1, :]            # last timestep -> (Batch, Hidden)

        scores = self.fc(out)          # (Batch, Assets)
        return self.softmax(scores)


# ==========================================
# 3. LOSS (The "SPO" core)
# ==========================================
def turnover_from_weights(weights, prev_weight=None):
    """
    Per-step L1 turnover for a CONTIGUOUS sequence of weights (T, A).

    Row t is compared with row t-1 *inside the sequence*. Row 0 is compared
    with `prev_weight` (A,) -- the last weight of the previous batch -- or has
    zero turnover if `prev_weight` is None.
    """
    if prev_weight is None:
        first_prev = weights[:1]
    else:
        first_prev = prev_weight.reshape(1, -1)
    w_prev = torch.cat([first_prev, weights[:-1]], dim=0)
    return torch.sum(torch.abs(weights - w_prev), dim=1)


def spo_sharpe_loss(weights, future_returns, prev_weight=None, cost_rate=0.0005):
    """
    Differentiable negative Sharpe ratio with transaction costs.

    weights        : (T, A) weights for T CONSECUTIVE days
    future_returns : (T, A) realised next-day simple returns
    prev_weight    : (A,) detached last weight of the previous batch (optional)
    cost_rate      : cost per unit of L1 turnover (0.0005 = 5 bps of traded notional)

    Phase 0 fix: turnover is computed between consecutive rows within the
    batch, and the first row is linked to the previous batch's last weight,
    so there are no artificial discontinuities at batch boundaries.
    """
    port_ret = torch.sum(weights * future_returns, dim=1)
    turnover = turnover_from_weights(weights, prev_weight)
    net_ret = port_ret - cost_rate * turnover

    expected_ret = torch.mean(net_ret)
    volatility = torch.std(net_ret)
    sharpe = expected_ret / (volatility + 1e-6)

    return -sharpe


# ==========================================
# 4. EVALUATION HELPER
# ==========================================
@torch.no_grad()
def evaluate_sequence(model, dataset, sample_range, device, cost_rate=0.0005,
                      init_weight=None, batch_size=256):
    """
    Run the model over a contiguous range of samples and return numpy arrays:
    weights (T, A), asset returns (T, A), gross returns (T,), net returns (T,),
    turnover (T,). Turnover is computed over the FULL sequence (no batch seams).
    """
    model.eval()
    idxs = list(sample_range)
    w_list, r_list = [], []
    for start in range(0, len(idxs), batch_size):
        chunk = idxs[start: start + batch_size]
        xb = torch.stack([dataset[i][0] for i in chunk]).to(device)
        yb = torch.stack([dataset[i][1] for i in chunk])
        w_list.append(model(xb).cpu())
        r_list.append(yb)

    weights = torch.cat(w_list)
    asset_ret = torch.cat(r_list)
    if init_weight is None:
        init_weight = torch.full((weights.shape[1],), 1.0 / weights.shape[1])

    gross = torch.sum(weights * asset_ret, dim=1)
    turnover = turnover_from_weights(weights, init_weight)
    net = gross - cost_rate * turnover

    return {
        "weights": weights.numpy(),
        "asset_returns": asset_ret.numpy(),
        "gross_returns": gross.numpy(),
        "net_returns": net.numpy(),
        "turnover": turnover.numpy(),
    }
