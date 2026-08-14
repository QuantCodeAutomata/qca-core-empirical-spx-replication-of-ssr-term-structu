"""
bootstrap - Bootstrap utilities for the sequential transport hierarchy.

Provides:
- Pairs bootstrap for transport coefficient inference.
- Moving-block bootstrap for long-run covariance estimation of time-series.
"""

from __future__ import annotations

import numpy as np

from .transport import estimate_transport_hierarchy, compute_wald_eta_psi


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _resample_pairs(
    n: int,
    seed_val: int,
    rng: np.random.Generator | None,
) -> np.ndarray:
    """Draw *n* row indices with replacement.

    Parameters
    ----------
    n : int
        Number of observations to resample.
    seed_val : int
        Integer seed used to initialise a new Generator when *rng* is None.
    rng : np.random.Generator or None
        Pre-existing random-number generator.  When provided *seed_val* is
        ignored.

    Returns
    -------
    np.ndarray, shape (n,), dtype int
        Bootstrap indices in [0, n).
    """
    if rng is None:
        rng = np.random.default_rng(seed_val)
    return rng.integers(0, n, size=n)


# ---------------------------------------------------------------------------
# Pairs bootstrap for the transport hierarchy
# ---------------------------------------------------------------------------

def pairs_bootstrap_transport(
    Da0: np.ndarray,
    Da1: np.ndarray,
    Da2: np.ndarray,
    a1: np.ndarray,
    a2: np.ndarray,
    a3: np.ndarray,
    Du: np.ndarray,
    B: int = 500,
    seed: int = 42,
) -> dict:
    """Pairs bootstrap for the sequential transport hierarchy.

    For each replicate, all arrays are resampled with the *same* row indices
    (preserving cross-sectional alignment), and ``estimate_transport_hierarchy``
    is called on the bootstrap sample.

    Parameters
    ----------
    Da0, Da1, Da2 : np.ndarray, shape (T,)
        Changes in jet coefficients 0, 1, 2.
    a1, a2, a3 : np.ndarray, shape (T,)
        Jet coefficients 1, 2, 3 at the start of each period.
    Du : np.ndarray, shape (T,)
        Changes in the underlying log-price.
    B : int, optional
        Number of bootstrap replicates (default 500).
    seed : int, optional
        Random seed (default 42).

    Returns
    -------
    dict with keys:
        beta_se       - Bootstrap standard deviation of beta.
        eta_se        - Bootstrap standard deviation of eta.
        psi_se        - Bootstrap standard deviation of psi.
        beta_samples  - np.ndarray of shape (B,) with beta estimates.
        eta_samples   - np.ndarray of shape (B,) with eta estimates.
        psi_samples   - np.ndarray of shape (B,) with psi estimates.
        cov_eta_psi   - 2×2 bootstrap covariance matrix of (eta, psi).
        wald_stat     - Wald chi-square statistic (2 df) for H₀: eta=psi=0.
        wald_pval     - p-value of the Wald statistic.
    """
    Da0 = np.asarray(Da0, dtype=np.float64)
    Da1 = np.asarray(Da1, dtype=np.float64)
    Da2 = np.asarray(Da2, dtype=np.float64)
    a1 = np.asarray(a1, dtype=np.float64)
    a2 = np.asarray(a2, dtype=np.float64)
    a3 = np.asarray(a3, dtype=np.float64)
    Du = np.asarray(Du, dtype=np.float64)

    n = len(Da0)
    rng = np.random.default_rng(seed)
    beta_samples = np.empty(B, dtype=np.float64)
    eta_samples = np.empty(B, dtype=np.float64)
    psi_samples = np.empty(B, dtype=np.float64)

    for b in range(B):
        idx = _resample_pairs(n, seed_val=0, rng=rng)
        estimates, _ = estimate_transport_hierarchy(
            Da0[idx], Da1[idx], Da2[idx],
            a1[idx], a2[idx], a3[idx], Du[idx],
        )
        beta_samples[b] = estimates["beta"]["coef"]
        eta_samples[b] = estimates["eta"]["coef"]
        psi_samples[b] = estimates["psi"]["coef"]

    # 2×2 covariance matrix of (eta, psi) from bootstrap distribution
    cov_eta_psi = np.cov(np.stack([eta_samples, psi_samples], axis=0), ddof=1)

    # Wald test using bootstrap means as point estimates and bootstrap cov
    eta_mean = float(np.mean(eta_samples))
    psi_mean = float(np.mean(psi_samples))
    wald_stat, wald_pval = compute_wald_eta_psi(eta_mean, psi_mean, cov_eta_psi)

    return {
        "beta_se": float(np.std(beta_samples, ddof=1)),
        "eta_se": float(np.std(eta_samples, ddof=1)),
        "psi_se": float(np.std(psi_samples, ddof=1)),
        "beta_samples": beta_samples,
        "eta_samples": eta_samples,
        "psi_samples": psi_samples,
        "cov_eta_psi": cov_eta_psi,
        "wald_stat": wald_stat,
        "wald_pval": wald_pval,
    }


# ---------------------------------------------------------------------------
# Moving-block bootstrap covariance
# ---------------------------------------------------------------------------

def moving_block_bootstrap_cov(
    vectors: np.ndarray,
    block_length: int = 5,
    B: int = 500,
    seed: int = 42,
) -> np.ndarray:
    """Estimate the long-run covariance matrix via moving-block bootstrap.

    For each replicate a bootstrap series of length T is constructed by
    drawing ceil(T / block_length) overlapping blocks (with replacement) and
    concatenating them (trimming to length T).  The sample mean of each
    replicate is computed, and the long-run covariance is estimated as
    T * Cov_B(mu_b) where mu_b is the replicate mean.

    Parameters
    ----------
    vectors : np.ndarray, shape (T, p)
        Matrix of T observations of a p-dimensional time series.
    block_length : int, optional
        Length of each moving block (default 5).
    B : int, optional
        Number of bootstrap replicates (default 500).
    seed : int, optional
        Random seed (default 42).

    Returns
    -------
    np.ndarray, shape (p, p)
        Long-run covariance matrix estimate.
    """
    vectors = np.asarray(vectors, dtype=np.float64)
    T, p = vectors.shape
    rng = np.random.default_rng(seed)

    # All valid block start indices
    max_start = T - block_length  # inclusive upper bound
    n_blocks = int(np.ceil(T / block_length))

    mu_boots = np.empty((B, p), dtype=np.float64)

    for b in range(B):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        # Build the bootstrap sample by concatenating blocks
        pieces = [vectors[s : s + block_length] for s in starts]
        boot_series = np.concatenate(pieces, axis=0)[:T]
        mu_boots[b] = np.mean(boot_series, axis=0)

    # Long-run covariance: T * sample covariance of bootstrap means
    cov_boot = np.cov(mu_boots.T, ddof=1)  # shape (p, p)
    return np.asarray(T * cov_boot, dtype=np.float64)
