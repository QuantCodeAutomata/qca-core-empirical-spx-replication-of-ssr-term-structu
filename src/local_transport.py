"""
local_transport - Local velocity estimation and smooth-trend Wald test.

Estimates the local transport velocity v0(k0) at a given strike level k0
using a recentered jet representation.  Sequential estimation of higher-order
local velocities (v1, v2) follows the same hierarchy as the global transport
module.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy import stats

from .transport import _ols_no_intercept


# ---------------------------------------------------------------------------
# Single-strike velocity
# ---------------------------------------------------------------------------

def estimate_local_velocity(
    Db0: np.ndarray,
    b1: np.ndarray,
    Du: np.ndarray,
    min_b1_abs: float = 1e-4,
) -> dict:
    """Estimate the local transport velocity v0(k0) at a fixed strike.

    Fits Db0 = v0 * b1 * Du + eps via no-intercept OLS with HC3 errors.

    Parameters
    ----------
    Db0 : np.ndarray, shape (T,)
        Changes in the local level jet coefficient b0 (= smile value at k0).
    b1 : np.ndarray, shape (T,)
        Local first-derivative jet coefficient b1 at k0.
    Du : np.ndarray, shape (T,)
        Changes in the underlying log-price.
    min_b1_abs : float, optional
        If ``|mean(b1)| < min_b1_abs`` the regressor is near-zero and
        estimation is unreliable.  A warning is issued and v0=NaN is returned.

    Returns
    -------
    dict with keys:
        v0     - Estimated local velocity (float or NaN).
        t_stat - HC3 t-statistic.
        pval   - Two-sided p-value.
        r2     - R² of the regression.
    """
    Db0 = np.asarray(Db0, dtype=np.float64)
    b1 = np.asarray(b1, dtype=np.float64)
    Du = np.asarray(Du, dtype=np.float64)

    if np.abs(np.mean(b1)) < min_b1_abs:
        warnings.warn(
            f"|mean(b1)| = {np.abs(np.mean(b1)):.2e} < min_b1_abs={min_b1_abs}; "
            "regressor is near-zero — returning NaN.",
            RuntimeWarning,
            stacklevel=2,
        )
        return {"v0": float("nan"), "t_stat": float("nan"), "pval": float("nan"), "r2": float("nan")}

    out = _ols_no_intercept(Db0, b1 * Du)
    return {"v0": out["coef"], "t_stat": out["t_stat"], "pval": out["pval"], "r2": out["r2"]}


# ---------------------------------------------------------------------------
# Local hierarchy (v0, v1, v2)
# ---------------------------------------------------------------------------

def estimate_local_hierarchy(
    Db0: np.ndarray,
    Db1: np.ndarray,
    Db2: np.ndarray,
    b1: np.ndarray,
    b2: np.ndarray,
    b3: np.ndarray,
    Du: np.ndarray,
) -> dict:
    """Sequentially estimate local transport velocities (v0, v1, v2).

    Mirrors the global hierarchy in ``transport.estimate_transport_hierarchy``
    using recentered jet coefficients.

    Step 1: Db0 = v0 * b1 * Du + eps0  → v0
    Step 2: Db1 - v0 * b2 * Du = v1 * b1 * Du + eps1  → v1
    Step 3: Db2 - v0 * b3 * Du - 2*v1 * b2 * Du = v2 * b1 * Du + eps2  → v2

    Parameters
    ----------
    Db0, Db1, Db2 : np.ndarray, shape (T,)
        Changes in local jet coefficients 0, 1, 2.
    b1, b2, b3 : np.ndarray, shape (T,)
        Local jet coefficients 1, 2, 3 at the start of each period.
    Du : np.ndarray, shape (T,)
        Changes in the underlying log-price.

    Returns
    -------
    dict with keys ``v0``, ``v1``, ``v2``.  Each value is a dict with
    sub-keys ``coef``, ``t_stat``, ``pval``, ``r2``.
    """
    Db0 = np.asarray(Db0, dtype=np.float64)
    Db1 = np.asarray(Db1, dtype=np.float64)
    Db2 = np.asarray(Db2, dtype=np.float64)
    b1 = np.asarray(b1, dtype=np.float64)
    b2 = np.asarray(b2, dtype=np.float64)
    b3 = np.asarray(b3, dtype=np.float64)
    Du = np.asarray(Du, dtype=np.float64)

    # Step 1
    step1 = _ols_no_intercept(Db0, b1 * Du)
    v0_hat = step1["coef"]

    # Step 2
    y2 = Db1 - v0_hat * b2 * Du
    step2 = _ols_no_intercept(y2, b1 * Du)
    v1_hat = step2["coef"]

    # Step 3
    y3 = Db2 - v0_hat * b3 * Du - 2.0 * v1_hat * b2 * Du
    step3 = _ols_no_intercept(y3, b1 * Du)

    return {
        "v0": {"coef": v0_hat,        "t_stat": step1["t_stat"], "pval": step1["pval"], "r2": step1["r2"]},
        "v1": {"coef": v1_hat,        "t_stat": step2["t_stat"], "pval": step2["pval"], "r2": step2["r2"]},
        "v2": {"coef": step3["coef"], "t_stat": step3["t_stat"], "pval": step3["pval"], "r2": step3["r2"]},
    }


# ---------------------------------------------------------------------------
# Inverse-variance weighted constant
# ---------------------------------------------------------------------------

def compute_ivw_constant(v_hat: np.ndarray, Sigma_inv: np.ndarray) -> float:
    """Compute the inverse-variance weighted (IVW) constant.

    v0_mean = (1ᵀ Σ⁻¹ v) / (1ᵀ Σ⁻¹ 1)

    Parameters
    ----------
    v_hat : np.ndarray, shape (K,)
        Vector of local velocity estimates at K strike levels.
    Sigma_inv : np.ndarray, shape (K, K)
        Inverse of the covariance matrix of v_hat.

    Returns
    -------
    float
        IVW weighted mean of v_hat.
    """
    v = np.asarray(v_hat, dtype=np.float64)
    S_inv = np.asarray(Sigma_inv, dtype=np.float64)
    ones = np.ones(len(v), dtype=np.float64)
    numerator = float(ones @ S_inv @ v)
    denominator = float(ones @ S_inv @ ones)
    return numerator / denominator


# ---------------------------------------------------------------------------
# Smooth-trend Wald test
# ---------------------------------------------------------------------------

def smooth_trend_wald(
    v0_vec: np.ndarray,
    k0_vec: np.ndarray,
    Sigma_hat: np.ndarray,
) -> tuple[float, float, float]:
    """Smooth-trend Wald test for H₀: v0 constant across k0.

    Constructs a 2-dimensional orthogonal projection onto the linear and
    quadratic polynomial trend directions in k0, then performs a Wald test
    in that projected space.

    Steps
    -----
    1. z1 = k0 - mean(k0),  z2 = (k0 - mean(k0))²
    2. Orthogonalize:
       Q[:,0] = z1 / ‖z1‖
       z2_orth = z2 - (z2 · Q[:,0]) Q[:,0]
       Q[:,1] = z2_orth / ‖z2_orth‖
    3. proj_cov = Qᵀ Σ̂ Q  (2×2)
    4. v0_mean = IVW constant (uses Σ̂⁻¹)
       proj_effect = Qᵀ (v0_vec - v0_mean · 1)
    5. wald = proj_effectᵀ proj_cov⁻¹ proj_effect
    6. p-value from chi2(2).sf(wald)

    Parameters
    ----------
    v0_vec : np.ndarray, shape (K,)
        Local velocity estimates at K strike levels.
    k0_vec : np.ndarray, shape (K,)
        Strike (log-moneyness) levels.
    Sigma_hat : np.ndarray, shape (K, K)
        Covariance matrix of v0_vec.

    Returns
    -------
    wald_stat : float
        Wald chi-square statistic (2 df).
    p_value : float
        p-value from chi2(2).sf(wald_stat).
    cond_number : float
        Condition number of Sigma_hat (indicator of numerical stability).
    """
    v0 = np.asarray(v0_vec, dtype=np.float64)
    k0 = np.asarray(k0_vec, dtype=np.float64)
    Sigma = np.asarray(Sigma_hat, dtype=np.float64)

    cond_number = float(np.linalg.cond(Sigma))
    Sigma_inv = np.linalg.inv(Sigma)

    # Build trend basis vectors
    k0_centered = k0 - np.mean(k0)
    z1 = k0_centered
    z2 = k0_centered ** 2

    # Orthogonalize via modified Gram-Schmidt
    q0 = z1 / np.linalg.norm(z1)
    z2_orth = z2 - np.dot(z2, q0) * q0
    q1 = z2_orth / np.linalg.norm(z2_orth)

    Q = np.column_stack([q0, q1])  # shape (K, 2)

    # IVW constant and deviation
    v0_mean = compute_ivw_constant(v0, Sigma_inv)
    deviation = v0 - v0_mean * np.ones(len(v0), dtype=np.float64)

    # Project into trend space
    proj_cov = Q.T @ Sigma @ Q        # 2×2
    proj_effect = Q.T @ deviation     # 2-vector

    wald_stat = float(proj_effect @ np.linalg.inv(proj_cov) @ proj_effect)
    p_value = float(stats.chi2.sf(wald_stat, df=2))

    return wald_stat, p_value, cond_number
