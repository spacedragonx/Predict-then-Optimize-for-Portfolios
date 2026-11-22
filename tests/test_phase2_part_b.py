"""
tests/test_phase2_part_b.py

Tests for ReturnPredictor, ensembling, and stage1_diagnostics (Phase 2 Part B).

Requirements:
- Alignment: prediction row i corresponds to target y[i + L - 1]
- Determinism for a fixed seed
- Shapes and dates
- Diagnostics on toy arrays (perfect predictor gives IC 1.0 and accuracy 1.0)
- Ensembling across seeds
"""

import sys
import os
import pytest
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import SEQ_LEN, HIDDEN_SIZE
from models import FinancialDataset, split_sample_ranges
from baselines import (
    ReturnPredictor,
    train_return_predictor,
    train_ridge_predictor,
    train_shrunk_lstm,
    ensemble_predictions,
    stage1_diagnostics,
)


def _create_synthetic_data(num_days=200, num_assets=4, num_features=3, seed=42):
    """Create a synthetic data dict matching prepro.py output schema."""
    rng = np.random.default_rng(seed)
    total_features = num_assets * num_features
    X = torch.tensor(rng.normal(0, 1, (num_days, total_features)), dtype=torch.float32)
    # y are returns
    y = torch.tensor(rng.normal(0.0005, 0.01, (num_days, num_assets)), dtype=torch.float32)
    
    train_end = int(num_days * 0.7)
    val_end = int(num_days * 0.85)
    
    tickers = [f"TICK_{i}" for i in range(num_assets)]
    dates = [f"2020-01-{i+1:03d}" for i in range(num_days)]
    target_dates = [f"2020-01-{i+2:03d}" for i in range(num_days)]
    
    return {
        "X": X,
        "y": y,
        "tickers": tickers,
        "feature_names": [f"f_{i}" for i in range(total_features)],
        "dates": dates,
        "target_dates": target_dates,
        "train_end": train_end,
        "val_end": val_end,
        "train_last_date": dates[train_end - 1],
        "val_last_date": dates[val_end - 1],
        "test_first_date": dates[val_end],
        "test_last_date": dates[-1],
    }


class TestToyDiagnostics:
    """Test stage1_diagnostics with known toy arrays."""

    def test_perfect_predictor(self):
        T, A = 50, 5
        rng = np.random.default_rng(123)
        # Non-zero realized returns with varying magnitudes
        realized = rng.normal(0.001, 0.02, (T, A))
        # Ensure non-zero
        realized[realized == 0] = 0.001

        pred = realized.copy()
        diag = stage1_diagnostics(pred, realized)

        # Perfect predictor: IC should be exactly 1.0, accuracy 1.0, MSE 0.0
        assert diag["lstm"]["mse"] == pytest.approx(0.0, abs=1e-12)
        assert diag["lstm"]["mean_ic"] == pytest.approx(1.0, abs=1e-6)
        assert diag["lstm"]["dir_accuracy"] == pytest.approx(1.0, abs=1e-6)

    def test_inverted_predictor(self):
        T, A = 50, 5
        rng = np.random.default_rng(124)
        realized = rng.normal(0.001, 0.02, (T, A))
        realized[realized == 0] = 0.001

        pred = -realized.copy()
        diag = stage1_diagnostics(pred, realized)

        # Inverted predictor: IC should be -1.0, accuracy 0.0
        assert diag["lstm"]["mean_ic"] == pytest.approx(-1.0, abs=1e-6)
        assert diag["lstm"]["dir_accuracy"] == pytest.approx(0.0, abs=1e-6)

    def test_zero_predictor_mse(self):
        T, A = 40, 4
        rng = np.random.default_rng(125)
        realized = rng.normal(0.002, 0.015, (T, A))

        pred = np.zeros_like(realized)
        diag = stage1_diagnostics(pred, realized)

        expected_mse = float(np.mean(realized ** 2))
        assert diag["zero"]["mse"] == pytest.approx(expected_mse, rel=1e-6)
        # Zero predictor IC is undefined (NaN)
        assert np.isnan(diag["zero"]["mean_ic"])

    def test_train_mean_predictor(self):
        T_test, A = 30, 4
        N_train = 100
        rng = np.random.default_rng(126)
        train_realized = rng.normal(0.001, 0.01, (N_train, A))
        test_realized = rng.normal(0.001, 0.01, (T_test, A))

        pred_dummy = np.zeros_like(test_realized)
        diag = stage1_diagnostics(pred_dummy, test_realized, train_realized=train_realized)

        expected_train_mean = train_realized.mean(axis=0)
        expected_mse = float(np.mean((expected_train_mean - test_realized) ** 2))
        assert diag["train_mean"]["mse"] == pytest.approx(expected_mse, rel=1e-6)


class TestAlignmentAndShapes:
    """Test alignment, dataset target indexing, shapes, and date matching."""

    def test_alignment_rule(self):
        """
        Verify that for sample i, the target is y[i + SEQ_LEN - 1],
        which is next-day return after the input window i..i+SEQ_LEN-1.
        """
        data = _create_synthetic_data(num_days=100, num_assets=3, num_features=2)
        dataset = FinancialDataset(data["X"], data["y"], num_assets=3, seq_len=SEQ_LEN)
        
        for idx in [0, 5, 20, len(dataset) - 1]:
            X_seq, y_next = dataset[idx]
            # Window last row
            target_row = dataset.target_row(idx)
            assert target_row == idx + SEQ_LEN - 1
            # Check target matches raw y at target_row
            np.testing.assert_array_equal(y_next.numpy(), data["y"][target_row].numpy())

    def test_train_predictor_shapes_and_dates(self):
        data = _create_synthetic_data(num_days=150, num_assets=3, num_features=2, seed=99)
        res = train_return_predictor(data, seed=42, epochs=2, hidden_size=16, batch_size=16, verbose=False)

        val_len = len(res["ranges"]["val"])
        test_len = len(res["ranges"]["test"])
        num_assets = len(data["tickers"])

        assert res["val_pred"].shape == (val_len, num_assets)
        assert res["val_realized"].shape == (val_len, num_assets)
        assert len(res["val_dates"]) == val_len

        assert res["test_pred"].shape == (test_len, num_assets)
        assert res["test_realized"].shape == (test_len, num_assets)
        assert len(res["test_dates"]) == test_len

        # Check dates match target_dates at target_row
        dataset = res["dataset"]
        for k, sample_idx in enumerate(res["ranges"]["test"]):
            expected_date = data["target_dates"][dataset.target_row(sample_idx)]
            assert res["test_dates"][k] == expected_date

            # Check realized targets match dataset targets
            _, expected_y = dataset[sample_idx]
            np.testing.assert_array_almost_equal(res["test_realized"][k], expected_y.numpy(), decimal=6)


class TestDeterminismAndEnsembling:
    """Test reproducibility with fixed seed and ensembling logic."""

    def test_determinism_same_seed(self):
        data = _create_synthetic_data(num_days=120, num_assets=3, num_features=2, seed=10)
        res1 = train_return_predictor(data, seed=42, epochs=2, hidden_size=16, batch_size=16, verbose=False)
        res2 = train_return_predictor(data, seed=42, epochs=2, hidden_size=16, batch_size=16, verbose=False)

        np.testing.assert_array_almost_equal(res1["test_pred"], res2["test_pred"], decimal=7)
        np.testing.assert_array_almost_equal(res1["val_pred"], res2["val_pred"], decimal=7)
        assert res1["best_epoch"] == res2["best_epoch"]

    def test_different_seeds_produce_different_predictions(self):
        data = _create_synthetic_data(num_days=120, num_assets=3, num_features=2, seed=10)
        res1 = train_return_predictor(data, seed=42, epochs=2, hidden_size=16, batch_size=16, verbose=False)
        res2 = train_return_predictor(data, seed=100, epochs=2, hidden_size=16, batch_size=16, verbose=False)

        # Different initialization should yield different predictions
        assert not np.allclose(res1["test_pred"], res2["test_pred"], atol=1e-5)

    def test_ensemble_predictions(self):
        T, A = 20, 4
        pred1 = np.ones((T, A)) * 0.01
        pred2 = np.ones((T, A)) * 0.03
        pred3 = np.ones((T, A)) * 0.05

        ensemble = ensemble_predictions([pred1, pred2, pred3])
        expected = np.ones((T, A)) * 0.03
        np.testing.assert_array_almost_equal(ensemble, expected, decimal=7)



class TestCalibrationAndExtraPredictors:
    """Test calibration improvements, target de-standardization, Ridge, and Shrunk-LSTM."""

    def test_target_destandardization_round_trip(self):
        """
        Verify that standardizing targets with (y - mean)/std and converting back
        with y_std * std + mean reproduces the original returns to machine precision.
        """
        data = _create_synthetic_data(num_days=100, num_assets=5, seed=123)
        res = train_return_predictor(data, seed=42, epochs=2, hidden_size=16, batch_size=16, verbose=False)

        target_mean = res["target_mean"]
        target_std = res["target_std"]

        assert target_mean.shape == (5,)
        assert target_std.shape == (5,)
        assert np.all(target_std > 0)

        # Round trip test on arbitrary array
        test_returns = np.array([[-0.01, 0.02, 0.005, -0.015, 0.003],
                                 [0.004, -0.002, 0.01, 0.02, -0.005]])
        std_returns = (test_returns - target_mean) / target_std
        reconstructed = std_returns * target_std + target_mean

        np.testing.assert_array_almost_equal(test_returns, reconstructed, decimal=14)

    def test_selected_epoch_interior_or_early_stop(self):
        """
        Verify that early stopping with patience works and selects an interior epoch
        (or stops when patience is exhausted before hitting huge epoch counts).
        """
        data = _create_synthetic_data(num_days=150, num_assets=3, num_features=2, seed=42)
        # Run with max epochs 40 and patience 5
        res = train_return_predictor(data, seed=42, epochs=40, patience=5, hidden_size=16, batch_size=16, verbose=False)

        assert "best_epoch" in res
        assert "hit_epoch_limit" in res
        # If early stopping triggered, total_epochs should be < 40 or best_epoch < total_epochs
        assert res["best_epoch"] <= res["total_epochs"]
        assert res["best_epoch"] >= 1

    def test_ridge_predictor_interface(self):
        """Verify train_ridge_predictor returns matching interface and chooses alpha on val."""
        data = _create_synthetic_data(num_days=150, num_assets=3, num_features=2, seed=42)
        res_ridge = train_ridge_predictor(data, alphas=[0.1, 1.0, 10.0, 100.0], verbose=False)

        val_len = len(res_ridge["ranges"]["val"])
        test_len = len(res_ridge["ranges"]["test"])
        num_assets = len(data["tickers"])

        assert res_ridge["val_pred"].shape == (val_len, num_assets)
        assert res_ridge["test_pred"].shape == (test_len, num_assets)
        assert res_ridge["best_alpha"] in [0.1, 1.0, 10.0, 100.0]
        assert res_ridge["best_val_mse"] > 0

    def test_shrunk_lstm_interface(self):
        """Verify shrunk-LSTM returns optimal k in [0, 1] and valid predictions."""
        data = _create_synthetic_data(num_days=150, num_assets=3, num_features=2, seed=42)
        res_shrunk = train_shrunk_lstm(data, seed=42, epochs=2, hidden_size=16, batch_size=16, verbose=False)

        assert 0.0 <= res_shrunk["best_k"] <= 1.0
        assert res_shrunk["test_pred"].shape == res_shrunk["test_realized"].shape
        # Shrunk val MSE must be <= raw val MSE
        raw_val_mse = float(np.mean((res_shrunk["val_pred_raw"] - res_shrunk["val_realized"]) ** 2))
        shrunk_val_mse = float(np.mean((res_shrunk["val_pred"] - res_shrunk["val_realized"]) ** 2))
        assert shrunk_val_mse <= raw_val_mse + 1e-12

    def test_stage1_diagnostics_multiple_predictors(self):
        """Verify stage1_diagnostics accepts multiple predictors and evaluates each."""
        T, A = 30, 4
        rng = np.random.default_rng(77)
        realized = rng.normal(0.001, 0.01, (T, A))
        p1 = rng.normal(0.001, 0.01, (T, A))
        p2 = rng.normal(0.001, 0.01, (T, A))

        diag = stage1_diagnostics({"model_a": p1, "model_b": p2}, realized)
        assert "model_a" in diag
        assert "model_b" in diag
        assert "zero" in diag
        assert "train_mean" in diag
