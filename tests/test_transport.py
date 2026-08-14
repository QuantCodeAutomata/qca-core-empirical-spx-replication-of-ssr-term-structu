"""Tests for src/transport.py — OLS estimation, transport hierarchy, and Wald tests."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from src.transport import (
    _ols_no_intercept,
    compute_wald_eta_psi,
    estimate_beta_ols,
    estimate_transport_hierarchy,
)


# ---------------------------------------------------------------------------
# Helpers shared across tests
# ---------------------------------------------------------------------------

def _make_transport_data(rng, T, beta, eta, psi,
                         a1_val=0.20, a2_val=1.00, a3_val=0.50,
                         sigma_Du=0.010,
                         sigma0=0.001, sigma1=0.0001, sigma2=0.001):
    """Generate a dataset consistent with the transport hierarchy."""
    a1 = np.full(T, a1_val)
    a2 = np.full(T, a2_val)
    a3 = np.full(T, a3_val)
    Du = rng.standard_normal(T) * sigma_Du
    Da0 = beta * a1 * Du + rng.standard_normal(T) * sigma0
    Da1 = (beta * a2 + eta * a1) * Du + rng.standard_normal(T) * sigma1
    Da2 = (beta * a3 + 2.0 * eta * a2 + psi * a1) * Du + rng.standard_normal(T) * sigma2
    return Da0, Da1, Da2, a1, a2, a3, Du


# ---------------------------------------------------------------------------
# OLS building blocks
# ---------------------------------------------------------------------------


def test_beta_ols_known_coefficient():
    """estimate_beta_ols recovers a known slope close to the true value."""
    rng = np.random.default_rng(0)
    T = 500
    a1 = np.full(T, 0.2)
    Du = rng.standard_normal(T) * 0.01
    Da0 = 1.5 * a1 * Du + 0.001 * rng.standard_normal(T)
    beta, _, _, _ = estimate_beta_ols(Da0, a1, Du)
    assert abs(beta - 1.5) < 0.10


def test_beta_ols_returns_positive_r2():
    """R^2 returned by estimate_beta_ols lies in [0, 1] for correlated data."""
    rng = np.random.default_rng(1)
    T = 200
    a1 = np.full(T, 0.2)
    Du = rng.standard_normal(T) * 0.01
    Da0 = 1.5 * a1 * Du + 0.002 * rng.standard_normal(T)
    _, _, _, r2 = estimate_beta_ols(Da0, a1, Du)
    assert 0.0 <= r2 <= 1.0


def test_ols_no_intercept_formula():
    """_ols_no_intercept['coef'] matches the np.linalg.lstsq solution."""
    rng = np.random.default_rng(42)
    n = 100
    x = rng.standard_normal(n)
    y = rng.standard_normal(n)
    result = _ols_no_intercept(y, x)
    beta_lstsq, _, _, _ = np.linalg.lstsq(x.reshape(-1, 1), y, rcond=None)
    assert abs(result["coef"] - beta_lstsq[0]) < 1e-10


# ---------------------------------------------------------------------------
# Transport hierarchy
# ---------------------------------------------------------------------------


def test_transport_hierarchy_step1_matches_beta():
    """Beta from step 1 of the hierarchy equals standalone estimate_beta_ols."""
    rng = np.random.default_rng(2)
    T = 200
    Da0, Da1, Da2, a1, a2, a3, Du = _make_transport_data(rng, T, 1.3, 0.5, 2.0)

    beta_standalone, _, _, _ = estimate_beta_ols(Da0, a1, Du)
    estimates, _ = estimate_transport_hierarchy(Da0, Da1, Da2, a1, a2, a3, Du)

    assert abs(estimates["beta"]["coef"] - beta_standalone) < 1e-10


def test_transport_hierarchy_known_params():
    """Hierarchy recovers true (beta, eta, psi) within 2 HC3 standard errors.

    Uses a1=a2=a3=1 (unity amplification across steps) and sigma1 >> sigma0
    (sigma2 >> sigma1) so that the HC3 SE of each step is dominated by its
    own noise rather than by error propagated from the preceding step.
    With sigma1/sigma0 = 10, HC3_SE2 ≈ true_SE2 to within a few percent,
    ensuring the 2-SE CI has approximately the nominal 95% coverage.
    """
    rng = np.random.default_rng(0)
    T = 1000
    true_beta, true_eta, true_psi = 1.3, 0.5, 5.0

    Da0, Da1, Da2, a1, a2, a3, Du = _make_transport_data(
        rng, T, true_beta, true_eta, true_psi,
        a1_val=1.0, a2_val=1.0, a3_val=1.0,
        sigma0=0.001, sigma1=0.010, sigma2=0.050,
    )
    estimates, _ = estimate_transport_hierarchy(Da0, Da1, Da2, a1, a2, a3, Du)

    for param_name, true_val in [("beta", true_beta), ("eta", true_eta), ("psi", true_psi)]:
        coef = estimates[param_name]["coef"]
        t_stat = estimates[param_name]["t_stat"]
        se = abs(coef / t_stat) if abs(t_stat) > 1e-12 else np.inf
        assert abs(coef - true_val) < 2.0 * se


# ---------------------------------------------------------------------------
# Wald test
# ---------------------------------------------------------------------------


def test_wald_test_under_null():
    """Under H0 (eta=psi=0), Wald p-values are roughly uniform over [0, 1]."""
    rng = np.random.default_rng(7)
    n_sims = 300
    T = 150
    p_values = []

    for _ in range(n_sims):
        Da0, Da1, Da2, a1, a2, a3, Du = _make_transport_data(
            rng, T, beta=1.0, eta=0.0, psi=0.0,
            sigma1=0.010, sigma2=0.050
        )
        estimates, _ = estimate_transport_hierarchy(Da0, Da1, Da2, a1, a2, a3, Du)
        eta_hat = estimates["eta"]["coef"]
        psi_hat = estimates["psi"]["coef"]
        t_eta = estimates["eta"]["t_stat"]
        t_psi = estimates["psi"]["t_stat"]
        se_eta = abs(eta_hat / t_eta) if abs(t_eta) > 1e-12 else 1.0
        se_psi = abs(psi_hat / t_psi) if abs(t_psi) > 1e-12 else 1.0
        cov = np.diag([se_eta ** 2, se_psi ** 2])
        _, p_val = compute_wald_eta_psi(eta_hat, psi_hat, cov)
        p_values.append(p_val)

    p_values = np.array(p_values)
    # Under H0, p ~ Uniform(0,1): mean ≈ 0.5, values span [0, 1]
    assert 0.30 < np.mean(p_values) < 0.70
    assert np.min(p_values) < 0.10
    assert np.max(p_values) > 0.80


def test_wald_test_against_alternative():
    """With eta=0.5 and psi=5.0, the Wald statistic is large and p-value tiny."""
    rng = np.random.default_rng(3)
    T = 500
    Da0, Da1, Da2, a1, a2, a3, Du = _make_transport_data(
        rng, T, beta=1.5, eta=0.5, psi=5.0
    )
    estimates, _ = estimate_transport_hierarchy(Da0, Da1, Da2, a1, a2, a3, Du)
    eta_hat = estimates["eta"]["coef"]
    psi_hat = estimates["psi"]["coef"]
    t_eta = estimates["eta"]["t_stat"]
    t_psi = estimates["psi"]["t_stat"]
    se_eta = abs(eta_hat / t_eta) if abs(t_eta) > 1e-12 else 1.0
    se_psi = abs(psi_hat / t_psi) if abs(t_psi) > 1e-12 else 1.0
    cov = np.diag([se_eta ** 2, se_psi ** 2])
    wald_stat, p_val = compute_wald_eta_psi(eta_hat, psi_hat, cov)

    assert wald_stat > 50.0
    assert p_val < 1e-6


# ---------------------------------------------------------------------------
# Data alignment / no-lookahead
# ---------------------------------------------------------------------------


def test_no_lookahead():
    """Using date-t values for a1 as regressors gives better beta recovery
    than lookahead alignment using date-(t+1) values."""
    rng = np.random.default_rng(0)
    T = 300
    true_beta = 1.5

    # Time-varying a1 makes alignment matter
    a1_series = rng.uniform(0.10, 0.30, T)
    Du = rng.standard_normal(T - 1) * 0.01
    Da0 = true_beta * a1_series[:-1] * Du + rng.standard_normal(T - 1) * 0.001

    a2 = np.ones(T - 1)
    a3 = np.ones(T - 1)

    # Correct: regressor a1(t) is aligned with response Da0(t→t+1)
    beta_correct, _, _, r2_correct = estimate_beta_ols(Da0, a1_series[:-1], Du)

    # Wrong: lookahead uses a1(t+1) as regressor for Da0(t→t+1)
    beta_lookahead, _, _, r2_lookahead = estimate_beta_ols(Da0, a1_series[1:], Du)

    # Correct alignment recovers true beta more accurately and has higher R^2
    assert abs(beta_correct - true_beta) < abs(beta_lookahead - true_beta)
    assert r2_correct > r2_lookahead
