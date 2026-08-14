"""Tests for src/cubic_fit.py — jet conversions, polynomial fitting, and smile reconstruction."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from src.cubic_fit import (
    compute_r2,
    fit_atm_jet,
    fit_cubic,
    fit_local_jet,
    jet_to_raw,
    raw_to_jet,
    reconstruct_smile,
)

# 11-point log-moneyness grid used across multiple tests
MONEYNESS_GRID = np.linspace(-0.20, 0.20, 11)


def test_raw_to_jet_conversion():
    """raw_to_jet scales c[i] by i!, so [1,2,3,4] -> [1,2,6,24]."""
    c = [1, 2, 3, 4]
    a = raw_to_jet(c)
    assert len(a) == 4
    assert a[0] == pytest.approx(1.0)   # 1 * 0! = 1
    assert a[1] == pytest.approx(2.0)   # 2 * 1! = 2
    assert a[2] == pytest.approx(6.0)   # 3 * 2! = 6
    assert a[3] == pytest.approx(24.0)  # 4 * 3! = 24


def test_jet_to_raw_roundtrip():
    """jet_to_raw(raw_to_jet(c)) == c for arbitrary c."""
    rng = np.random.default_rng(42)
    c = rng.standard_normal(4)
    result = jet_to_raw(raw_to_jet(c))
    assert np.allclose(result, c, atol=1e-12)


def test_fit_cubic_known_polynomial():
    """fit_cubic recovers true coefficients from noiseless cubic data."""
    c_true = np.array([1.0, 2.0, 3.0, 4.0])
    x = np.linspace(-1.0, 1.0, 60)
    y = c_true[0] + c_true[1] * x + c_true[2] * x**2 + c_true[3] * x**3
    c_fit, _ = fit_cubic(x, y)
    assert np.allclose(c_fit, c_true, atol=1e-8)


def test_r2_perfect_fit():
    """R^2 returned by fit_cubic equals 1.0 on noiseless data."""
    x = np.linspace(-1.0, 1.0, 50)
    y = 1.0 + 2.0 * x + 3.0 * x**2 + 4.0 * x**3
    _, r2 = fit_cubic(x, y)
    assert r2 == pytest.approx(1.0, abs=1e-10)


def test_r2_zero_fit():
    """compute_r2 equals 0 when every prediction equals the sample mean."""
    rng = np.random.default_rng(7)
    y = rng.standard_normal(80)
    y_pred = np.full_like(y, y.mean())
    assert compute_r2(y, y_pred) == pytest.approx(0.0, abs=1e-12)


def test_fit_atm_jet_r2_filter():
    """fit_atm_jet returns (None, r2) with r2<0.95 when R^2 falls below the threshold."""
    rng = np.random.default_rng(42)
    k = np.linspace(-0.2, 0.2, 30)
    # Pure noise has no cubic structure; R^2 will be well below 0.95
    w = rng.standard_normal(len(k))
    jet, r2 = fit_atm_jet(k, w)
    assert jet is None
    assert r2 < 0.95


def test_reconstruct_smile_consistency():
    """Fitting a jet then reconstructing should reproduce the input w values."""
    k = MONEYNESS_GRID
    w_true = 0.04 + 0.01 * k + 0.50 * k**2 + 0.30 * k**3
    jet, r2 = fit_atm_jet(k, w_true)
    assert jet is not None, "fit_atm_jet should succeed on exact cubic data"
    assert r2 >= 0.95
    w_reconstructed = reconstruct_smile(jet, k)
    assert np.allclose(w_reconstructed, w_true, atol=1e-6)


def test_fit_local_jet_at_atm():
    """Local jet at k0=0 matches global cubic fit converted to jet form."""
    k = MONEYNESS_GRID
    # Exact parabola; no noise so global and local fits agree to machine precision
    w = 0.04 + 0.01 * k + 0.50 * k**2
    c_global, _ = fit_cubic(k, w)
    a_global = raw_to_jet(c_global)
    a_local, _ = fit_local_jet(k, w, k0=0.0)
    assert np.allclose(a_local, a_global, atol=1e-8)


def test_fit_cubic_single_point():
    """fit_cubic with only one data point raises a linear-algebra error."""
    x = np.array([0.0])
    y = np.array([1.0])
    with pytest.raises(np.linalg.LinAlgError):
        fit_cubic(x, y)


def test_moneyness_grid_coverage():
    """All 11 moneyness grid points yield finite, positive w values."""
    assert len(MONEYNESS_GRID) == 11
    c = [0.04, 0.005, 0.3, 0.0]
    jet = raw_to_jet(c)
    w = reconstruct_smile(jet, MONEYNESS_GRID)
    assert len(w) == 11
    assert np.all(w > 0)
    assert np.all(np.isfinite(w))
