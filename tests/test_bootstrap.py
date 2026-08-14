"""Tests for src/bootstrap.py — pairs bootstrap and moving-block bootstrap."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from src.bootstrap import moving_block_bootstrap_cov, pairs_bootstrap_transport


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_data(rng, T=200, beta=1.5, eta=0.3, psi=2.0,
               a1_val=0.20, a2_val=1.00, a3_val=0.50,
               sigma_Du=0.010, sigma0=0.001, sigma1=0.0001, sigma2=0.001):
    a1 = np.full(T, a1_val)
    a2 = np.full(T, a2_val)
    a3 = np.full(T, a3_val)
    Du = rng.standard_normal(T) * sigma_Du
    Da0 = beta * a1 * Du + rng.standard_normal(T) * sigma0
    Da1 = (beta * a2 + eta * a1) * Du + rng.standard_normal(T) * sigma1
    Da2 = (beta * a3 + 2.0 * eta * a2 + psi * a1) * Du + rng.standard_normal(T) * sigma2
    return Da0, Da1, Da2, a1, a2, a3, Du


# ---------------------------------------------------------------------------
# Pairs bootstrap
# ---------------------------------------------------------------------------


def test_pairs_bootstrap_shape():
    """beta_samples, eta_samples, psi_samples each have length B."""
    rng = np.random.default_rng(0)
    B = 200
    Da0, Da1, Da2, a1, a2, a3, Du = _make_data(rng, T=100)
    result = pairs_bootstrap_transport(Da0, Da1, Da2, a1, a2, a3, Du, B=B, seed=0)
    assert len(result["beta_samples"]) == B
    assert len(result["eta_samples"]) == B
    assert len(result["psi_samples"]) == B


def test_pairs_bootstrap_se_reasonable():
    """Bootstrap beta_se is within a factor of 3 of the OLS analytical SE."""
    rng = np.random.default_rng(42)
    T = 300
    sigma0 = 0.001
    Da0, Da1, Da2, a1, a2, a3, Du = _make_data(
        rng, T=T, sigma0=sigma0, sigma_Du=0.010
    )
    result = pairs_bootstrap_transport(Da0, Da1, Da2, a1, a2, a3, Du, B=500, seed=0)
    boot_se = result["beta_se"]

    # Analytical SE for no-intercept OLS with regressor x = a1 * Du
    x_reg = a1 * Du
    analytical_se = sigma0 / np.sqrt(np.sum(x_reg ** 2))

    assert boot_se < 3.0 * analytical_se
    assert boot_se > analytical_se / 3.0


# ---------------------------------------------------------------------------
# Moving-block bootstrap covariance
# ---------------------------------------------------------------------------


def test_moving_block_bootstrap_cov_shape():
    """Covariance matrix has shape (p, p)."""
    rng = np.random.default_rng(1)
    T, p = 100, 3
    X = rng.standard_normal((T, p))
    cov = moving_block_bootstrap_cov(X, block_length=10, B=200, seed=0)
    assert cov.shape == (p, p)


def test_moving_block_bootstrap_psd():
    """Bootstrap covariance matrix is positive semi-definite."""
    rng = np.random.default_rng(1)
    T, p = 100, 3
    X = rng.standard_normal((T, p))
    cov = moving_block_bootstrap_cov(X, block_length=10, B=200, seed=0)
    eigenvalues = np.linalg.eigvalsh(cov)
    assert np.all(eigenvalues >= -1e-10)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def test_bootstrap_reproducibility():
    """Same seed produces identical bootstrap beta_samples."""
    rng = np.random.default_rng(5)
    Da0, Da1, Da2, a1, a2, a3, Du = _make_data(rng, T=80)
    res_a = pairs_bootstrap_transport(Da0, Da1, Da2, a1, a2, a3, Du, B=100, seed=99)
    res_b = pairs_bootstrap_transport(Da0, Da1, Da2, a1, a2, a3, Du, B=100, seed=99)
    assert np.allclose(res_a["beta_samples"], res_b["beta_samples"])


def test_bootstrap_different_seeds():
    """Different seeds produce different bootstrap beta_samples."""
    rng = np.random.default_rng(5)
    Da0, Da1, Da2, a1, a2, a3, Du = _make_data(rng, T=80)
    res_a = pairs_bootstrap_transport(Da0, Da1, Da2, a1, a2, a3, Du, B=100, seed=1)
    res_b = pairs_bootstrap_transport(Da0, Da1, Da2, a1, a2, a3, Du, B=100, seed=2)
    assert not np.allclose(res_a["beta_samples"], res_b["beta_samples"])
