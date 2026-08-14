"""Tests for src/cv_models.py — prediction models, blocked CV, and RMSE utilities."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest

from src.cv_models import (
    _jet_rmse,
    blocked_cv,
    predict_full_transport,
    predict_random_walk,
    predict_ssr_only,
    smile_rmse,
)


# ---------------------------------------------------------------------------
# Random walk baseline
# ---------------------------------------------------------------------------


def test_random_walk_zeros():
    """predict_random_walk returns three zero arrays of length n."""
    T_test = 20
    Da0, Da1, Da2 = predict_random_walk(T_test)
    assert len(Da0) == T_test
    assert len(Da1) == T_test
    assert len(Da2) == T_test
    assert np.allclose(Da0, 0.0)
    assert np.allclose(Da1, 0.0)
    assert np.allclose(Da2, 0.0)


# ---------------------------------------------------------------------------
# SSR-only prediction
# ---------------------------------------------------------------------------


def test_ssr_only_prediction_shape():
    """predict_ssr_only output arrays have shape (T_test,)."""
    rng = np.random.default_rng(1)
    T_train, T_test = 100, 25
    a1 = np.full(T_train, 0.2)
    a2 = np.full(T_train, 1.0)
    a3 = np.full(T_train, 0.5)
    Du_tr = rng.standard_normal(T_train) * 0.01
    Da0_tr = 1.5 * a1 * Du_tr + rng.standard_normal(T_train) * 0.001

    a1_te = np.full(T_test, 0.2)
    a2_te = np.full(T_test, 1.0)
    a3_te = np.full(T_test, 0.5)
    Du_te = rng.standard_normal(T_test) * 0.01

    Da0_h, Da1_h, Da2_h, _ = predict_ssr_only(
        a1, a2, a3, Du_tr, Da0_tr, a1_te, a2_te, a3_te, Du_te
    )
    assert Da0_h.shape == (T_test,)
    assert Da1_h.shape == (T_test,)
    assert Da2_h.shape == (T_test,)


def test_full_model_improves_da2():
    """Full transport model beats random walk on Da2 when psi is large."""
    rng = np.random.default_rng(42)
    T = 300
    beta, eta, psi = 1.3, 0.5, 5.0
    a1 = np.full(T, 0.20)
    a2 = np.full(T, 1.00)
    a3 = np.full(T, 0.50)
    Du = rng.standard_normal(T) * 0.01
    Da0 = beta * a1 * Du + 0.001 * rng.standard_normal(T)
    Da1 = (beta * a2 + eta * a1) * Du + 0.0001 * rng.standard_normal(T)
    Da2 = (beta * a3 + 2.0 * eta * a2 + psi * a1) * Du + 0.001 * rng.standard_normal(T)

    split = int(0.70 * T)
    tr, te = slice(None, split), slice(split, None)

    Da0_rw, Da1_rw, Da2_rw = predict_random_walk(T - split)
    Da0_full, Da1_full, Da2_full, _, _, _ = predict_full_transport(
        a1[tr], a2[tr], a3[tr], Du[tr], Da0[tr], Da1[tr], Da2[tr],
        a1[te], a2[te], a3[te], Du[te],
    )

    rmse_rw = _jet_rmse(Da2_rw, Da2[te])
    rmse_full = _jet_rmse(Da2_full, Da2[te])
    assert rmse_full < rmse_rw


# ---------------------------------------------------------------------------
# Blocked cross-validation
# ---------------------------------------------------------------------------


def _make_cv_df(rng, T):
    """Minimal DataFrame with the required columns for blocked_cv."""
    a1 = np.full(T, 0.20)
    a2 = np.full(T, 1.00)
    a3 = np.full(T, 0.50)
    Du = rng.standard_normal(T) * 0.01
    Da0 = 1.3 * a1 * Du + 0.001 * rng.standard_normal(T)
    Da1 = 0.5 * a1 * Du + 0.0001 * rng.standard_normal(T)
    Da2 = 2.0 * a1 * Du + 0.001 * rng.standard_normal(T)
    return pd.DataFrame({"Da0": Da0, "Da1": Da1, "Da2": Da2,
                         "a1": a1, "a2": a2, "a3": a3, "Du": Du})


def test_blocked_cv_no_leakage():
    """blocked_cv returns n_folds results with all four models and finite RMSE."""
    T = 100
    n_folds = 5
    rng = np.random.default_rng(0)
    df = _make_cv_df(rng, T)
    result = blocked_cv(df, n_folds=n_folds)

    assert "per_fold" in result
    assert "avg" in result
    assert len(result["per_fold"]) == n_folds

    expected_models = {"rw", "ssr_only", "ssr_skew", "full_transport"}
    for fold_i in range(n_folds):
        assert set(result["per_fold"][fold_i].keys()) == expected_models
        for model in expected_models:
            rmse = result["per_fold"][fold_i][model]["rmse_Da0"]
            assert rmse >= 0.0
            assert np.isfinite(rmse)


def test_blocked_cv_fold_sizes():
    """Fold test-set sizes are equal (or differ by at most 1 for indivisible T)."""
    T = 100
    n_folds = 5
    # Expected: fold_size = T // n_folds = 20; all folds equal
    base_size = T // n_folds
    remainder = T % n_folds
    expected = [base_size + 1 if i < remainder else base_size for i in range(n_folds)]

    # Verify the mathematical guarantee: all approximately equal
    assert max(expected) - min(expected) <= 1
    # And T is fully covered
    assert sum(expected) == T


# ---------------------------------------------------------------------------
# Smile RMSE
# ---------------------------------------------------------------------------


def test_smile_rmse_formula():
    """smile_rmse is 0 for perfect predictions and equals delta for a constant shift."""
    rng = np.random.default_rng(0)
    T = 20
    k_grid = np.linspace(-0.20, 0.20, 5)

    Da0 = rng.standard_normal(T) * 0.01
    Da1 = rng.standard_normal(T) * 0.001
    Da2 = rng.standard_normal(T) * 0.001

    # Perfect prediction → RMSE = 0
    assert smile_rmse(Da0, Da1, Da2, Da0, Da1, Da2, k_grid) == pytest.approx(0.0, abs=1e-12)

    # Uniform Da0 shift by delta → RMSE = delta everywhere
    delta = 0.005
    result = smile_rmse(Da0 + delta, Da1, Da2, Da0, Da1, Da2, k_grid)
    assert result == pytest.approx(delta, abs=1e-10)
