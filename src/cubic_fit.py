"""
cubic_fit - Cross-sectional cubic fitting and ATM jet conversion.

Conventions
-----------
Raw polynomial coefficients are ordered [c0, c1, c2, c3] so that
    w(k) = c0 + c1*k + c2*k^2 + c3*k^3.

Derivative-jet (Taylor) coefficients are ordered [a0, a1, a2, a3] where
    a_n = d^n w / dk^n |_{k=0}
i.e. a0=c0, a1=c1, a2=2*c2, a3=6*c3 and the reconstruction formula is
    w(k) = a0 + a1*k + (a2/2)*k^2 + (a3/6)*k^3.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# R² helper
# ---------------------------------------------------------------------------

def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute the coefficient of determination R².

    Parameters
    ----------
    y_true : np.ndarray
        Observed values.
    y_pred : np.ndarray
        Fitted / predicted values.

    Returns
    -------
    float
        R² = 1 - SS_res / SS_tot.  Returns 0.0 when SS_tot == 0.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot == 0.0:
        return 0.0
    return 1.0 - ss_res / ss_tot


# ---------------------------------------------------------------------------
# Raw ↔ jet conversions
# ---------------------------------------------------------------------------

def raw_to_jet(c: np.ndarray) -> np.ndarray:
    """Convert raw polynomial coefficients to derivative-jet coefficients.

    Parameters
    ----------
    c : np.ndarray, shape (4,)
        Raw coefficients [c0, c1, c2, c3] with
        w(k) = c0 + c1*k + c2*k^2 + c3*k^3.

    Returns
    -------
    np.ndarray, shape (4,)
        Jet coefficients [a0, a1, a2, a3] where
        a0=c0, a1=c1, a2=2*c2, a3=6*c3.
    """
    c = np.asarray(c, dtype=np.float64)
    return np.array([c[0], c[1], 2.0 * c[2], 6.0 * c[3]], dtype=np.float64)


def jet_to_raw(a: np.ndarray) -> np.ndarray:
    """Convert derivative-jet coefficients back to raw polynomial coefficients.

    Parameters
    ----------
    a : np.ndarray, shape (4,)
        Jet coefficients [a0, a1, a2, a3].

    Returns
    -------
    np.ndarray, shape (4,)
        Raw coefficients [c0, c1, c2, c3] where
        c0=a0, c1=a1, c2=a2/2, c3=a3/6.
    """
    a = np.asarray(a, dtype=np.float64)
    return np.array([a[0], a[1], a[2] / 2.0, a[3] / 6.0], dtype=np.float64)


# ---------------------------------------------------------------------------
# Core fitting
# ---------------------------------------------------------------------------

def fit_cubic(
    k_values: np.ndarray,
    w_values: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Fit a cubic polynomial w(k) = c0 + c1*k + c2*k^2 + c3*k^3.

    Uses ``np.polyfit`` with degree 3.  The returned coefficients are in
    *ascending* degree order [c0, c1, c2, c3].

    Parameters
    ----------
    k_values : np.ndarray
        Log-moneyness grid points.
    w_values : np.ndarray
        Observed total implied variances.

    Returns
    -------
    coeffs : np.ndarray, shape (4,)
        Raw polynomial coefficients [c0, c1, c2, c3].
    r2 : float
        Coefficient of determination R².
    """
    k = np.asarray(k_values, dtype=np.float64)
    w = np.asarray(w_values, dtype=np.float64)
    # np.polyfit returns descending order [c3, c2, c1, c0]; reverse to ascending.
    poly_desc = np.polyfit(k, w, 3)
    coeffs = poly_desc[::-1].astype(np.float64)
    w_pred = np.polyval(poly_desc, k)
    r2 = compute_r2(w, w_pred)
    return coeffs, r2


# ---------------------------------------------------------------------------
# ATM jet (k₀ = 0)
# ---------------------------------------------------------------------------

def fit_atm_jet(
    k_values: np.ndarray,
    w_values: np.ndarray,
    min_r2: float = 0.95,
) -> tuple[np.ndarray | None, float]:
    """Fit a cubic smile and return the ATM derivative-jet at k=0.

    Parameters
    ----------
    k_values : np.ndarray
        Log-moneyness grid points.
    w_values : np.ndarray
        Observed total implied variances.
    min_r2 : float, optional
        Minimum acceptable R².  If R² < min_r2 the jet is not returned.

    Returns
    -------
    jet : np.ndarray of shape (4,) or None
        ATM jet [a0, a1, a2, a3] when R² >= min_r2, else None.
    r2 : float
        Coefficient of determination R².
    """
    coeffs, r2 = fit_cubic(k_values, w_values)
    if r2 < min_r2:
        return None, r2
    jet = raw_to_jet(coeffs)
    return jet, r2


# ---------------------------------------------------------------------------
# Local (recentered) jet
# ---------------------------------------------------------------------------

def fit_local_jet(
    k_values: np.ndarray,
    w_values: np.ndarray,
    k0: float = 0.0,
    min_r2: float = 0.95,
) -> tuple[np.ndarray | None, float]:
    """Fit a cubic smile recentered at k0 and return the local derivative-jet.

    The shifted variable x = k - k0 is used so that
    w(k) = d0 + d1*x + d2*x^2 + d3*x^3.  The local jet is
    [b0, b1, b2, b3] = [d0, d1, 2*d2, 6*d3].

    Parameters
    ----------
    k_values : np.ndarray
        Log-moneyness grid points.
    w_values : np.ndarray
        Observed total implied variances.
    k0 : float, optional
        Center of the local expansion (default 0.0).
    min_r2 : float, optional
        Minimum acceptable R².

    Returns
    -------
    jet : np.ndarray of shape (4,) or None
        Local jet [b0, b1, b2, b3] when R² >= min_r2, else None.
    r2 : float
        Coefficient of determination R².
    """
    k = np.asarray(k_values, dtype=np.float64)
    w = np.asarray(w_values, dtype=np.float64)
    x = k - k0
    poly_desc = np.polyfit(x, w, 3)
    d_coeffs = poly_desc[::-1].astype(np.float64)  # [d0, d1, d2, d3]
    w_pred = np.polyval(poly_desc, x)
    r2 = compute_r2(w, w_pred)
    if r2 < min_r2:
        return None, r2
    jet = np.array(
        [d_coeffs[0], d_coeffs[1], 2.0 * d_coeffs[2], 6.0 * d_coeffs[3]],
        dtype=np.float64,
    )
    return jet, r2


# ---------------------------------------------------------------------------
# Smile reconstruction
# ---------------------------------------------------------------------------

def reconstruct_smile(a: np.ndarray, k_grid: np.ndarray) -> np.ndarray:
    """Reconstruct a smile from a derivative-jet and a log-moneyness grid.

    Evaluates w(k) = a0 + a1*k + (a2/2)*k^2 + (a3/6)*k^3.

    Parameters
    ----------
    a : np.ndarray, shape (4,)
        Derivative-jet coefficients [a0, a1, a2, a3].
    k_grid : np.ndarray
        Log-moneyness grid at which to evaluate the smile.

    Returns
    -------
    np.ndarray
        Total implied variance values on k_grid.
    """
    a = np.asarray(a, dtype=np.float64)
    k = np.asarray(k_grid, dtype=np.float64)
    return a[0] + a[1] * k + (a[2] / 2.0) * k ** 2 + (a[3] / 6.0) * k ** 3
