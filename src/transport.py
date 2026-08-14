"""
transport - Sequential transport estimator.

Implements the no-intercept OLS hierarchy that links smile-jet changes
(Da0, Da1, Da2) to underlying-asset moves (Du) via the transport
coefficients (beta, eta, psi).

Theory
------
Step 1: Da0 = beta  * a1 * Du + eps0
Step 2: Da1 - beta  * a2 * Du = eta  * a1 * Du + eps1
Step 3: Da2 - beta  * a3 * Du - 2*eta * a2 * Du = psi  * a1 * Du + eps2

Each step is a no-intercept OLS regression with HC3 standard errors.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _r2(y: np.ndarray, y_hat: np.ndarray) -> float:
    """Return R² = 1 - SS_res / SS_tot (0 when SS_tot == 0)."""
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot == 0.0:
        return 0.0
    return 1.0 - ss_res / ss_tot


def _ols_no_intercept(y: np.ndarray, x: np.ndarray) -> dict:
    """Fit y = coef * x (no intercept) with HC3 robust standard errors.

    Parameters
    ----------
    y : np.ndarray, shape (T,)
        Response variable.
    x : np.ndarray, shape (T,)
        Single regressor (no constant).

    Returns
    -------
    dict with keys:
        coef   - scalar OLS coefficient.
        t_stat - HC3 t-statistic.
        pval   - two-sided p-value from HC3 t-statistic.
        r2     - coefficient of determination R².
        resid  - np.ndarray of residuals.
    """
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    X = x.reshape(-1, 1)
    model = sm.OLS(y, X)
    res = model.fit(cov_type="HC3")
    coef = float(res.params[0])
    t_stat = float(res.tvalues[0])
    pval = float(res.pvalues[0])
    r2 = _r2(y, res.fittedvalues)
    return {
        "coef": coef,
        "t_stat": t_stat,
        "pval": pval,
        "r2": r2,
        "resid": np.asarray(res.resid, dtype=np.float64),
    }


# ---------------------------------------------------------------------------
# Single-step estimator
# ---------------------------------------------------------------------------

def estimate_beta_ols(
    Da0: np.ndarray,
    a1: np.ndarray,
    Du: np.ndarray,
) -> tuple[float, float, float, float]:
    """Estimate the transport speed beta via no-intercept OLS.

    Fits Da0 = beta * (a1 * Du) + eps with HC3 covariance.

    Parameters
    ----------
    Da0 : np.ndarray, shape (T,)
        Changes in ATM total variance.
    a1 : np.ndarray, shape (T,)
        First jet coefficient (ATM slope of the smile).
    Du : np.ndarray, shape (T,)
        Changes in the underlying log-price.

    Returns
    -------
    beta_hat : float
        OLS estimate of beta.
    t_stat : float
        HC3 t-statistic.
    p_value : float
        Two-sided p-value.
    r2 : float
        R² of the regression.
    """
    Da0 = np.asarray(Da0, dtype=np.float64)
    a1 = np.asarray(a1, dtype=np.float64)
    Du = np.asarray(Du, dtype=np.float64)
    out = _ols_no_intercept(Da0, a1 * Du)
    return out["coef"], out["t_stat"], out["pval"], out["r2"]


# ---------------------------------------------------------------------------
# Hierarchical estimator
# ---------------------------------------------------------------------------

def estimate_transport_hierarchy(
    Da0: np.ndarray,
    Da1: np.ndarray,
    Da2: np.ndarray,
    a1: np.ndarray,
    a2: np.ndarray,
    a3: np.ndarray,
    Du: np.ndarray,
) -> tuple[dict, dict]:
    """Sequentially estimate transport coefficients (beta, eta, psi).

    Parameters
    ----------
    Da0, Da1, Da2 : np.ndarray, shape (T,)
        Changes in jet coefficients 0, 1, 2.
    a1, a2, a3 : np.ndarray, shape (T,)
        Jet coefficients 1, 2, 3 at the start of each period.
    Du : np.ndarray, shape (T,)
        Changes in the underlying log-price.

    Returns
    -------
    estimates : dict
        Keys ``beta``, ``eta``, ``psi``.  Each value is a dict with
        sub-keys ``coef``, ``t_stat``, ``pval``, ``r2``.
    residuals : dict
        Keys ``eps0``, ``eps1``, ``eps2`` mapping to residual arrays.
    """
    Da0 = np.asarray(Da0, dtype=np.float64)
    Da1 = np.asarray(Da1, dtype=np.float64)
    Da2 = np.asarray(Da2, dtype=np.float64)
    a1 = np.asarray(a1, dtype=np.float64)
    a2 = np.asarray(a2, dtype=np.float64)
    a3 = np.asarray(a3, dtype=np.float64)
    Du = np.asarray(Du, dtype=np.float64)

    # Step 1: Da0 = beta * a1 * Du + eps0
    step1 = _ols_no_intercept(Da0, a1 * Du)
    beta_hat = step1["coef"]
    eps0 = step1["resid"]

    # Step 2: (Da1 - beta_hat * a2 * Du) = eta * a1 * Du + eps1
    y2 = Da1 - beta_hat * a2 * Du
    step2 = _ols_no_intercept(y2, a1 * Du)
    eta_hat = step2["coef"]
    eps1 = step2["resid"]

    # Step 3: (Da2 - beta_hat * a3 * Du - 2*eta_hat * a2 * Du) = psi * a1 * Du + eps2
    y3 = Da2 - beta_hat * a3 * Du - 2.0 * eta_hat * a2 * Du
    step3 = _ols_no_intercept(y3, a1 * Du)
    psi_hat = step3["coef"]
    eps2 = step3["resid"]

    estimates = {
        "beta": {"coef": beta_hat, "t_stat": step1["t_stat"], "pval": step1["pval"], "r2": step1["r2"]},
        "eta":  {"coef": eta_hat,  "t_stat": step2["t_stat"], "pval": step2["pval"], "r2": step2["r2"]},
        "psi":  {"coef": psi_hat,  "t_stat": step3["t_stat"], "pval": step3["pval"], "r2": step3["r2"]},
    }
    residuals = {"eps0": eps0, "eps1": eps1, "eps2": eps2}
    return estimates, residuals


# ---------------------------------------------------------------------------
# Wald test
# ---------------------------------------------------------------------------

def compute_wald_eta_psi(
    eta_hat: float,
    psi_hat: float,
    cov_2x2: np.ndarray,
) -> tuple[float, float]:
    """Compute a 2-df chi-square Wald test for H₀: eta = psi = 0.

    Parameters
    ----------
    eta_hat : float
        Estimated eta coefficient.
    psi_hat : float
        Estimated psi coefficient.
    cov_2x2 : np.ndarray, shape (2, 2)
        Joint covariance matrix of (eta_hat, psi_hat).

    Returns
    -------
    wald_stat : float
        Wald chi-square statistic with 2 degrees of freedom.
    p_value : float
        p-value from chi2(2).sf(wald_stat).
    """
    theta = np.array([eta_hat, psi_hat], dtype=np.float64)
    cov = np.asarray(cov_2x2, dtype=np.float64)
    cov_inv = np.linalg.inv(cov)
    wald_stat = float(theta @ cov_inv @ theta)
    p_value = float(stats.chi2.sf(wald_stat, df=2))
    return wald_stat, p_value
