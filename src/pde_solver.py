"""
pde_solver - Transport PDE numerical solver for implied volatility surfaces.

Solves the transport equation

    ∂w/∂u + β ∂w/∂k = 0   ↔   ∂w/∂u = -β ∂w/∂k

using a first-order upwind finite-difference scheme.  The exact solution is

    w(k, u + Δu) = w₀(k + β Δu)

(advection of the smile in the positive k direction at speed β).

Butterfly no-arbitrage is monitored via the Gatheral density functional g[w].
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# SVI parametrisation
# ---------------------------------------------------------------------------

def svi_surface(
    k_grid: np.ndarray,
    a: float = 0.04,
    b: float = 0.15,
    rho: float = -0.7,
    m: float = 0.0,
    sigma_svi: float = 0.25,
) -> np.ndarray:
    """Evaluate the SVI total-variance smile on a log-moneyness grid.

    SVI: w(k) = a + b * (ρ*(k-m) + sqrt((k-m)² + σ²))

    Parameters
    ----------
    k_grid : np.ndarray
        Log-moneyness values.
    a : float
        Vertical offset (overall level).
    b : float
        Wing slope (must be ≥ 0).
    rho : float
        Correlation parameter (|ρ| < 1).
    m : float
        Horizontal translation.
    sigma_svi : float
        Curvature parameter (σ > 0).

    Returns
    -------
    np.ndarray
        Total implied variance w(k) ≥ 0.
    """
    k = np.asarray(k_grid, dtype=np.float64)
    x = k - m
    return np.asarray(a + b * (rho * x + np.sqrt(x ** 2 + sigma_svi ** 2)), dtype=np.float64)


# ---------------------------------------------------------------------------
# Exact reference solution
# ---------------------------------------------------------------------------

def svi_exact_shift(
    k_grid: np.ndarray,
    w_initial: np.ndarray,
    beta: float,
    delta_u: float,
) -> np.ndarray:
    """Exact advection solution: w(k, u+Δu) = w₀(k + β Δu).

    Evaluates the initial surface at shifted log-moneyness values using
    linear interpolation.  Grid boundary values are extended flat.

    Parameters
    ----------
    k_grid : np.ndarray
        Log-moneyness grid.
    w_initial : np.ndarray
        Initial total-variance surface on k_grid.
    beta : float
        Transport speed.
    delta_u : float
        Time (u) increment.

    Returns
    -------
    np.ndarray
        Advected surface on k_grid.
    """
    k = np.asarray(k_grid, dtype=np.float64)
    w0 = np.asarray(w_initial, dtype=np.float64)
    k_shifted = k + beta * delta_u
    return np.asarray(np.interp(k_shifted, k, w0), dtype=np.float64)


# ---------------------------------------------------------------------------
# Upwind finite-difference step
# ---------------------------------------------------------------------------

def upwind_transport_step(
    w: np.ndarray,
    k_grid: np.ndarray,
    dk: float,
    beta: float,
    delta_u: float,
) -> np.ndarray:
    """One upwind finite-difference step for ∂w/∂u + β ∂w/∂k = 0.

    Scheme
    ------
    For β > 0 (backward / left-upwind difference):
        w_new[i] = w[i] - β*(Δu/Δk)*(w[i] - w[i-1])

    For β < 0 (forward / right-upwind difference):
        w_new[i] = w[i] - β*(Δu/Δk)*(w[i+1] - w[i])

    Boundary nodes are copied (zero-flux Neumann).

    Parameters
    ----------
    w : np.ndarray, shape (N,)
        Current surface values.
    k_grid : np.ndarray, shape (N,)
        Log-moneyness grid (uniform assumed).
    dk : float
        Grid spacing (k_grid[1] - k_grid[0]).
    beta : float
        Transport speed.
    delta_u : float
        Time increment.

    Returns
    -------
    np.ndarray, shape (N,)
        Updated surface after one step.

    Raises
    ------
    ValueError
        If the CFL condition |β| * |Δu| / Δk > 1 is violated.
    """
    cfl = abs(beta) * abs(delta_u) / dk
    if cfl > 1.0 + 1e-12:
        raise ValueError(
            f"CFL condition violated: |β|*|Δu|/Δk = {cfl:.4f} > 1. "
            "Reduce delta_u or increase dk."
        )
    w = np.asarray(w, dtype=np.float64)
    nu = beta * delta_u / dk  # signed Courant number
    w_new = w.copy()

    if beta > 0:
        # Backward (upwind) difference: information from the left
        w_new[1:] = w[1:] - nu * (w[1:] - w[:-1])
        # Left boundary: zero-flux copy
        w_new[0] = w[0]
    elif beta < 0:
        # Forward (upwind) difference: information from the right
        w_new[:-1] = w[:-1] - nu * (w[1:] - w[:-1])
        # Right boundary: zero-flux copy
        w_new[-1] = w[-1]
    # beta == 0: no transport, w_new == w

    return w_new


# ---------------------------------------------------------------------------
# Multi-step PDE solver
# ---------------------------------------------------------------------------

def transport_pde_solve(
    k_grid: np.ndarray,
    w_initial: np.ndarray,
    beta: float,
    u_steps: int,
    delta_u: float,
) -> np.ndarray:
    """Evolve a smile surface via the upwind transport scheme.

    Parameters
    ----------
    k_grid : np.ndarray, shape (N,)
        Log-moneyness grid (uniform spacing assumed).
    w_initial : np.ndarray, shape (N,)
        Initial total-variance surface.
    beta : float
        Transport speed.
    u_steps : int
        Number of time steps.
    delta_u : float
        Size of each time step.

    Returns
    -------
    np.ndarray, shape (u_steps + 1, N)
        Surface at u=0, Δu, 2Δu, …, u_steps*Δu.  Row 0 is w_initial.
    """
    k = np.asarray(k_grid, dtype=np.float64)
    w0 = np.asarray(w_initial, dtype=np.float64)
    dk = float(k[1] - k[0])

    history = np.empty((u_steps + 1, len(k)), dtype=np.float64)
    history[0] = w0
    w = w0.copy()

    for step in range(1, u_steps + 1):
        w = upwind_transport_step(w, k, dk, beta, delta_u)
        history[step] = w

    return history


# ---------------------------------------------------------------------------
# Butterfly no-arbitrage diagnostics
# ---------------------------------------------------------------------------

def compute_derivatives(
    w: np.ndarray,
    k_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute first and second derivatives of w via finite differences.

    Centered differences are used for interior points; one-sided
    (first-order) differences are used at the boundaries.

    Parameters
    ----------
    w : np.ndarray, shape (N,)
        Total-variance values.
    k_grid : np.ndarray, shape (N,)
        Log-moneyness grid.

    Returns
    -------
    w_k : np.ndarray, shape (N,)
        First derivative ∂w/∂k.
    w_kk : np.ndarray, shape (N,)
        Second derivative ∂²w/∂k².
    """
    w = np.asarray(w, dtype=np.float64)
    k = np.asarray(k_grid, dtype=np.float64)
    N = len(w)
    dk = k[1] - k[0]  # assumes uniform spacing

    w_k = np.empty(N, dtype=np.float64)
    w_kk = np.empty(N, dtype=np.float64)

    # First derivative: centered interior, one-sided at boundaries
    w_k[1:-1] = (w[2:] - w[:-2]) / (2.0 * dk)
    w_k[0] = (w[1] - w[0]) / dk          # forward difference
    w_k[-1] = (w[-1] - w[-2]) / dk       # backward difference

    # Second derivative: centered interior, one-sided at boundaries
    w_kk[1:-1] = (w[2:] - 2.0 * w[1:-1] + w[:-2]) / dk ** 2
    w_kk[0] = (w[2] - 2.0 * w[1] + w[0]) / dk ** 2   # forward
    w_kk[-1] = (w[-1] - 2.0 * w[-2] + w[-3]) / dk ** 2  # backward

    return w_k, w_kk


def gatheral_functional(
    w: np.ndarray,
    w_k: np.ndarray,
    w_kk: np.ndarray,
    k: np.ndarray,
) -> np.ndarray:
    """Evaluate the Gatheral butterfly no-arbitrage density functional.

    g[w](k) = (1 - k*w_k / (2*w))² - (w_k²/4)*(1/w + 1/4) + w_kk/2

    A smile is butterfly-arbitrage free iff g[w](k) ≥ 0 everywhere.

    Parameters
    ----------
    w : np.ndarray, shape (N,)
        Total variance.
    w_k : np.ndarray, shape (N,)
        First derivative ∂w/∂k.
    w_kk : np.ndarray, shape (N,)
        Second derivative ∂²w/∂k².
    k : np.ndarray, shape (N,)
        Log-moneyness values.

    Returns
    -------
    np.ndarray, shape (N,)
        g[w] values.
    """
    w = np.asarray(w, dtype=np.float64)
    w_k = np.asarray(w_k, dtype=np.float64)
    w_kk = np.asarray(w_kk, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)

    term1 = (1.0 - k * w_k / (2.0 * w)) ** 2
    term2 = (w_k ** 2 / 4.0) * (1.0 / w + 0.25)
    term3 = w_kk / 2.0
    return term1 - term2 + term3


def butterfly_diagnostic(
    w: np.ndarray,
    k_grid: np.ndarray,
) -> dict:
    """Compute butterfly no-arbitrage diagnostics for a total-variance smile.

    Parameters
    ----------
    w : np.ndarray, shape (N,)
        Total-variance smile.
    k_grid : np.ndarray, shape (N,)
        Log-moneyness grid.

    Returns
    -------
    dict with keys:
        g_values      - np.ndarray of g[w] values.
        frac_negative - Fraction of grid points where g < 0.
        min_g         - Minimum value of g[w].
        mean_g        - Mean value of g[w].
    """
    w = np.asarray(w, dtype=np.float64)
    k = np.asarray(k_grid, dtype=np.float64)
    w_k, w_kk = compute_derivatives(w, k)
    g = gatheral_functional(w, w_k, w_kk, k)
    return {
        "g_values": g,
        "frac_negative": float(np.mean(g < 0.0)),
        "min_g": float(np.min(g)),
        "mean_g": float(np.mean(g)),
    }


# ---------------------------------------------------------------------------
# Convergence study
# ---------------------------------------------------------------------------

def convergence_study(
    k_grids: list[np.ndarray],
    delta_us: list[float],
    beta: float = 1.3,
    n_u_steps: int = 10,
) -> pd.DataFrame:
    """Run transport PDE for each (k_grid, delta_u) pair and measure accuracy.

    For each pair the initial surface is an SVI smile (default parameters),
    and the exact solution after ``n_u_steps * delta_u`` time units is
    obtained via ``svi_exact_shift``.

    Parameters
    ----------
    k_grids : list of np.ndarray
        Log-moneyness grids at different resolutions.
    delta_us : list of float
        Time-step sizes (paired with k_grids).
    beta : float, optional
        Transport speed (default 1.3).
    n_u_steps : int, optional
        Number of upwind steps per run (default 10).

    Returns
    -------
    pd.DataFrame
        One row per (k_grid, delta_u) pair with columns:
        ``n_k``, ``dk``, ``delta_u``, ``total_u``, ``max_error``, ``rmse_error``.
    """
    rows = []
    for k_grid, du in zip(k_grids, delta_us):
        k = np.asarray(k_grid, dtype=np.float64)
        dk = float(k[1] - k[0])
        w0 = svi_surface(k)

        # Numerical solution
        history = transport_pde_solve(k, w0, beta, n_u_steps, du)
        w_numerical = history[-1]

        # Exact solution
        total_u = n_u_steps * du
        w_exact = svi_exact_shift(k, w0, beta, total_u)

        error = w_numerical - w_exact
        rows.append({
            "n_k": len(k),
            "dk": dk,
            "delta_u": du,
            "total_u": total_u,
            "max_error": float(np.max(np.abs(error))),
            "rmse_error": float(np.sqrt(np.mean(error ** 2))),
        })

    return pd.DataFrame(rows)
