"""Tests for src/pde_solver.py — SVI surface, upwind scheme, and transport validation."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from src.pde_solver import (
    butterfly_diagnostic,
    compute_derivatives,
    gatheral_functional,
    svi_exact_shift,
    svi_surface,
    transport_pde_solve,
    upwind_transport_step,
)

# ── shared SVI parameters used across multiple tests ─────────────────────────
_SVI_PARAMS = dict(a=0.04, b=0.10, rho=-0.30, m=0.0, sigma_svi=0.30)


# ---------------------------------------------------------------------------
# SVI surface
# ---------------------------------------------------------------------------


def test_svi_surface_positive():
    """All total-variance values produced by svi_surface are positive and finite."""
    k = np.linspace(-0.50, 0.50, 100)
    w = svi_surface(k, **_SVI_PARAMS)
    assert np.all(w > 0)
    assert np.all(np.isfinite(w))


# ---------------------------------------------------------------------------
# CFL condition — upwind_transport_step raises ValueError when violated
# ---------------------------------------------------------------------------


def test_upwind_cfl_condition():
    """upwind_transport_step raises ValueError when CFL > 1."""
    k = np.linspace(-0.50, 0.50, 50)
    dk = float(k[1] - k[0])
    w0 = svi_surface(k, **_SVI_PARAMS)
    beta = 1.0
    delta_u = 2.0 * dk  # CFL = beta * delta_u / dk = 2.0 > 1
    with pytest.raises(ValueError):
        upwind_transport_step(w0, k, dk, beta, delta_u)


# ---------------------------------------------------------------------------
# Numerical vs exact transport
# ---------------------------------------------------------------------------


def test_transport_exact_vs_numerical():
    """For small delta_u the upwind solution is close to the exact-shift solution."""
    k = np.linspace(-0.50, 0.50, 200)
    dk = float(k[1] - k[0])
    w0 = svi_surface(k, **_SVI_PARAMS)

    beta = 0.50
    delta_u = 0.20 * dk  # CFL = 0.1, well within stability region

    w_numerical = upwind_transport_step(w0, k, dk, beta, delta_u)
    w_exact = svi_exact_shift(k, w0, beta, delta_u)

    rmse = np.sqrt(np.mean((w_numerical - w_exact) ** 2))
    assert rmse < 1e-4


# ---------------------------------------------------------------------------
# Gatheral butterfly density
# ---------------------------------------------------------------------------


def test_gatheral_functional_shape():
    """g[w] is non-negative for a butterfly-arbitrage-free SVI surface."""
    k = np.linspace(-0.50, 0.50, 200)
    w = svi_surface(k, **_SVI_PARAMS)
    w_k, w_kk = compute_derivatives(w, k)
    g = gatheral_functional(w, w_k, w_kk, k)
    assert len(g) == len(k)
    # Small negative values only from finite-difference edge effects
    assert np.all(g >= -1e-5)


# ---------------------------------------------------------------------------
# Convergence: error decreases with smaller step
# ---------------------------------------------------------------------------


def test_convergence_monotone():
    """Upwind RMSE error decreases monotonically as the step size is halved."""
    k = np.linspace(-0.50, 0.50, 200)
    dk = float(k[1] - k[0])
    w0 = svi_surface(k, **_SVI_PARAMS)

    beta = 0.50
    u_end = 0.02  # Fixed total transport "time"

    errors = []
    for n_steps in [5, 10, 20]:
        delta_u = u_end / n_steps
        assert beta * delta_u / dk < 1.0, "CFL violated in test setup"
        history = transport_pde_solve(k, w0, beta, n_steps, delta_u)
        w_numerical = history[-1]
        w_exact = svi_exact_shift(k, w0, beta, u_end)
        errors.append(float(np.sqrt(np.mean((w_numerical - w_exact) ** 2))))

    for coarser, finer in zip(errors[:-1], errors[1:]):
        assert coarser > finer


# ---------------------------------------------------------------------------
# Zero-shift identity
# ---------------------------------------------------------------------------


def test_exact_shift_identity():
    """svi_exact_shift with delta_u=0 returns the original surface unchanged."""
    k = np.linspace(-0.50, 0.50, 100)
    w0 = svi_surface(k, **_SVI_PARAMS)
    w_shifted = svi_exact_shift(k, w0, beta=1.0, delta_u=0.0)
    assert np.allclose(w_shifted, w0, atol=1e-12)


# ---------------------------------------------------------------------------
# Butterfly diagnostic
# ---------------------------------------------------------------------------


def test_butterfly_diagnostic_returns_dict():
    """butterfly_diagnostic returns a dict with the expected keys."""
    k = np.linspace(-0.50, 0.50, 100)
    w = svi_surface(k, **_SVI_PARAMS)
    result = butterfly_diagnostic(w, k)
    assert isinstance(result, dict)
    assert "g_values" in result
    assert "min_g" in result
    assert "frac_negative" in result
    assert "mean_g" in result
