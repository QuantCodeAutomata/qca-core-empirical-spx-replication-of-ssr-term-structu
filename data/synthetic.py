"""
data.synthetic
==============

Generate synthetic SPX implied-volatility surface panels that obey the
SSR (Spot-Smile Relationship) transport law.

The ATM jet (a₀, a₁, a₂, a₃) represents the Taylor expansion of total
variance around k = 0:

    w(k) ≈ a₀ + a₁·k + (a₂/2)·k² + (a₃/6)·k³

Under a daily log-forward move Δu, the jet evolves as:

    Δa₀ = β · a₁ · Δu + ε₀
    Δa₁ = (β · a₂ + η · a₁) · Δu + ε₁
    Δa₂ = (β · a₃ + 2η · a₂ + ψ · a₁) · Δu + ε₂

The true transport parameters (β, η, ψ) are stored in :data:`TRUE_PARAMS`.
"""

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------

#: Tenor grid in months.
TENORS_MONTHS: list[int] = [1, 2, 3, 6, 9, 12, 24]

#: Standard K/F moneyness grid used throughout the project.
MONEYNESS_GRID: list[float] = [
    0.85, 0.90, 0.925, 0.95, 0.975,
    1.00,
    1.025, 1.05, 1.075, 1.10, 1.15,
]

#: True SSR transport parameters (β, η, ψ) for each tenor in months.
TRUE_PARAMS: dict[int, tuple[float, float, float]] = {
    1:  (1.4375,  1.9308, 61.632),
    2:  (1.3757,  1.2766, 49.284),
    3:  (1.3357,  0.9008, 37.260),
    6:  (1.2291,  0.3168, 17.547),
    9:  (1.1590, -0.0309,  8.861),
    12: (1.1145, -0.1554,  3.915),
    24: (1.0114, -0.3623,  0.207),
}

# Jet noise standard deviations
_SIG0: float = 0.002
_SIG1: float = 0.005
_SIG2: float = 0.020

# Log-moneyness grid (pre-computed)
_K_GRID: np.ndarray = np.log(np.array(MONEYNESS_GRID))

# Column names for the 11 total-variance smile points.
# Format: w_{int(round(m * 1000)):04d}, e.g. w_0850, w_0925, w_1000.
_W_COLS: list[str] = [f"w_{int(round(m * 1000)):04d}" for m in MONEYNESS_GRID]


# ---------------------------------------------------------------------------
# SVI helpers
# ---------------------------------------------------------------------------

def svi_total_variance(
    k: np.ndarray,
    a: float,
    b: float,
    rho: float,
    m: float,
    sigma: float,
) -> np.ndarray:
    """Compute the SVI total-variance smile.

    .. math::
        w(k) = a + b\\bigl(\\rho(k - m) + \\sqrt{(k - m)^2 + \\sigma^2}\\bigr)

    Parameters
    ----------
    k : np.ndarray
        Log-moneyness values log(K/F).
    a, b, rho, m, sigma : float
        Raw SVI parameters.  Must satisfy the no-arbitrage conditions
        b ≥ 0, |rho| < 1, sigma > 0, a + b·sigma·sqrt(1 − rho²) ≥ 0.

    Returns
    -------
    np.ndarray
        Total variance w(k) = σ_impl(k)² · T at each point in ``k``.
    """
    z = np.asarray(k, dtype=float) - m
    return a + b * (rho * z + np.sqrt(z ** 2 + sigma ** 2))


def svi_derivatives(
    k: float | np.ndarray,
    a: float,
    b: float,
    rho: float,
    m: float,
    sigma: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute the SVI total-variance smile and its first three k-derivatives.

    Analytical formulas (with z = k − m, D = √(z² + σ²)):

    Closed-form expressions::

        w     = a + b*(rho*z + D)
        w_k   = b*(rho + z/D)
        w_kk  = b*sigma**2 / D**3
        w_kkk = -3*b*sigma**2*z / D**5

    Parameters
    ----------
    k : float or np.ndarray
        Log-moneyness at which to evaluate.
    a, b, rho, m, sigma : float
        SVI parameters.

    Returns
    -------
    tuple of (w, w_k, w_kk, w_kkk)
        Each element has the same shape as the broadcasted ``k``.
    """
    k = np.asarray(k, dtype=float)
    z = k - m
    D = np.sqrt(z ** 2 + sigma ** 2)
    w = a + b * (rho * z + D)
    w_k = b * (rho + z / D)
    w_kk = b * sigma ** 2 / D ** 3
    w_kkk = -3.0 * b * sigma ** 2 * z / D ** 5
    return w, w_k, w_kk, w_kkk


def calibrate_svi_for_tenor(
    T_years: float,
    atm_vol: float | None = None,
) -> dict[str, float]:
    """Return SVI parameters calibrated to a realistic SPX smile for tenor T.

    Uses the symmetric centre m = 0 and a negative skew rho = −0.70
    typical of SPX.  The ATM total variance is anchored to
    ``atm_vol² · T``, defaulting to ``(0.18·√T)² · T``.

    Parameters
    ----------
    T_years : float
        Time to expiry in years.
    atm_vol : float, optional
        Target ATM implied volatility.  Defaults to ``0.18·√T_years``.

    Returns
    -------
    dict
        Keys: ``a``, ``b``, ``rho``, ``m``, ``sigma``.

        - ``a0 = a + b·sigma`` equals the ATM total variance.
        - ``a1 = b·rho`` (negative, giving the left skew).
        - ``a2 = b/sigma`` (positive curvature).
    """
    if atm_vol is None:
        atm_vol = 0.18 * np.sqrt(T_years)

    atm_var = atm_vol ** 2 * T_years      # target a0
    rho = -0.70
    m = 0.0
    sigma = 0.20 + 0.10 * T_years         # smile width grows with T
    # b: chosen so wing steepness is realistic (half the atm_var budget)
    b = 0.5 * atm_var / sigma
    # a: residual so that a + b*sigma = atm_var
    a = max(atm_var - b * sigma, 0.001)
    return {"a": a, "b": b, "rho": rho, "m": m, "sigma": sigma}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _jet_from_svi(
    a: float,
    b: float,
    rho: float,
    m: float,
    sigma: float,
) -> tuple[float, float, float, float]:
    """Extract the ATM jet (a0, a1, a2, a3) from SVI params at k = 0."""
    w, w_k, w_kk, w_kkk = svi_derivatives(0.0, a, b, rho, m, sigma)
    return float(w), float(w_k), float(w_kk), float(w_kkk)


def _reconstruct_w(
    a0: np.ndarray | float,
    a1: np.ndarray | float,
    a2: np.ndarray | float,
    a3: np.ndarray | float,
    k_grid: np.ndarray,
) -> np.ndarray:
    """Reconstruct total-variance from the ATM jet via Taylor expansion.

    .. math::
        w(k) = a_0 + a_1 k + \\tfrac{a_2}{2} k^2 + \\tfrac{a_3}{6} k^3

    Parameters
    ----------
    a0, a1, a2, a3 : array-like or float
        Jet coefficients.  May have shape ``(n_days,)`` for vectorised use;
        in that case ``k_grid`` is broadcast along a new trailing axis.
    k_grid : np.ndarray, shape (n_k,)
        Log-moneyness evaluation points.

    Returns
    -------
    np.ndarray
        Shape ``(n_days, n_k)`` if inputs are 1-D, else ``(n_k,)``.
    """
    a0 = np.asarray(a0)
    a1 = np.asarray(a1)
    a2 = np.asarray(a2)
    a3 = np.asarray(a3)
    k = k_grid

    # Add trailing axis for broadcasting when inputs are 1-D vectors
    if a0.ndim == 1:
        a0, a1, a2, a3 = a0[:, None], a1[:, None], a2[:, None], a3[:, None]

    return a0 + a1 * k + (a2 / 2.0) * k ** 2 + (a3 / 6.0) * k ** 3


def _r2_cubic_fit(k_grid: np.ndarray, w_values: np.ndarray) -> float:
    """Compute the R² of a degree-3 polynomial fit to (k_grid, w_values).

    Parameters
    ----------
    k_grid : np.ndarray, shape (n,)
        Log-moneyness values.
    w_values : np.ndarray, shape (n,)
        Total-variance values.

    Returns
    -------
    float
        R² in [0, 1]; returns 1.0 if ``w_values`` is constant.
    """
    coeffs = np.polyfit(k_grid, w_values, 3)
    w_fit = np.polyval(coeffs, k_grid)
    ss_res = np.sum((w_values - w_fit) ** 2)
    ss_tot = np.sum((w_values - np.mean(w_values)) ** 2)
    return 1.0 if ss_tot == 0.0 else 1.0 - ss_res / ss_tot


# ---------------------------------------------------------------------------
# Panel generation
# ---------------------------------------------------------------------------

def generate_spx_panel(
    n_days: int = 1200,
    seed: int = 42,
) -> dict[int, pd.DataFrame]:
    """Generate a synthetic SSR transport panel for all seven tenors.

    For each tenor ``T_months``, simulates ``n_days`` daily ATM-jet values
    under the transport law::

        Δa₀ = β · a₁ · Δu + ε₀
        Δa₁ = (β · a₂ + η · a₁) · Δu + ε₁
        Δa₂ = (β · a₃ + 2η · a₂ + ψ · a₁) · Δu + ε₂

    where ``(β, η, ψ)`` are drawn from :data:`TRUE_PARAMS` and ``a₃`` is
    approximated as ``−(a₂/2) · 0.5`` at each step.

    All tenors share the same underlying log-forward path ``u``.
    Noise terms are drawn independently per tenor.

    Parameters
    ----------
    n_days : int
        Number of business days to simulate.
    seed : int
        Seed for :func:`numpy.random.default_rng`.

    Returns
    -------
    dict[int, pd.DataFrame]
        Mapping ``tenor_months → DataFrame`` with columns:

        - ``date``          : business dates starting 2021-07-12
        - ``tenor_months``  : tenor label (constant within each DataFrame)
        - ``u``             : cumulative log-forward (u₀ = 0)
        - ``Du``            : daily log-forward increment Δu
        - ``a0, a1, a2, a3``: ATM jet coefficients
        - ``w_0850`` … ``w_1150``: total variance at 11 moneyness levels
    """
    rng = np.random.default_rng(seed)

    biz_dates = pd.bdate_range(start="2021-07-12", periods=n_days)

    # Shared log-forward path across all tenors
    du_path = rng.normal(0.0, 0.01, size=n_days)
    du_path[0] = 0.0          # u₀ = 0  →  Δu₀ = 0 by convention
    u_path = np.cumsum(du_path)

    panel: dict[int, pd.DataFrame] = {}

    for T_months in TENORS_MONTHS:
        T_years = T_months / 12.0
        beta, eta, psi = TRUE_PARAMS[T_months]

        # ---- initial jet from SVI calibration ----
        svi_params = calibrate_svi_for_tenor(T_years)
        a0_0, a1_0, a2_0, _ = _jet_from_svi(**svi_params)
        a3_0 = -(a2_0 / 2.0) * 0.5   # use transport-law approximation

        # ---- noise draws for this tenor ----
        eps0 = rng.normal(0.0, _SIG0, size=n_days)
        eps1 = rng.normal(0.0, _SIG1, size=n_days)
        eps2 = rng.normal(0.0, _SIG2, size=n_days)

        # ---- evolve jet day by day ----
        a0_arr = np.empty(n_days)
        a1_arr = np.empty(n_days)
        a2_arr = np.empty(n_days)
        a3_arr = np.empty(n_days)

        a0_arr[0] = a0_0
        a1_arr[0] = a1_0
        a2_arr[0] = a2_0
        a3_arr[0] = a3_0

        for t in range(1, n_days):
            Du = du_path[t]
            a0_p = a0_arr[t - 1]
            a1_p = a1_arr[t - 1]
            a2_p = a2_arr[t - 1]
            a3_p = -(a2_p / 2.0) * 0.5          # approximation at time t−1

            a0_arr[t] = max(a0_p + beta * a1_p * Du + eps0[t], 0.001)
            a1_arr[t] = a1_p + (beta * a2_p + eta * a1_p) * Du + eps1[t]
            a2_arr[t] = a2_p + (beta * a3_p + 2.0 * eta * a2_p + psi * a1_p) * Du + eps2[t]
            a3_arr[t] = -(a2_arr[t] / 2.0) * 0.5

        # ---- reconstruct w at the moneyness grid (vectorised) ----
        # w_matrix shape: (n_days, 11)
        w_matrix = _reconstruct_w(a0_arr, a1_arr, a2_arr, a3_arr, _K_GRID)

        df = pd.DataFrame(
            {
                "date":         biz_dates,
                "tenor_months": T_months,
                "u":            u_path,
                "Du":           du_path,
                "a0":           a0_arr,
                "a1":           a1_arr,
                "a2":           a2_arr,
                "a3":           a3_arr,
            }
        )
        for i, col in enumerate(_W_COLS):
            df[col] = w_matrix[:, i]

        panel[T_months] = df

    return panel


def generate_filtered_panel(
    n_days: int = 1200,
    seed: int = 42,
) -> dict[int, pd.DataFrame]:
    """Build quality-filtered consecutive-day pairs from the synthetic panel.

    Calls :func:`generate_spx_panel`, then for each tenor constructs all
    adjacent-day pairs and retains only those satisfying:

    1. ``|Δu| ≥ 0.001``  — exclude near-zero spot moves (noise-dominated).
    2. Cubic R² ≥ 0.95 for **both** the t and t+1 smile vectors — ensures
       the 11-point smile is well-described by the jet truncation.

    Parameters
    ----------
    n_days : int
        Passed to :func:`generate_spx_panel`.
    seed : int
        Passed to :func:`generate_spx_panel`.

    Returns
    -------
    dict[int, pd.DataFrame]
        Mapping ``tenor_months → DataFrame`` of filtered pairs.  Columns:

        - ``date_t``, ``date_t1``              : observation dates
        - ``u_t``, ``u_t1``, ``Du``            : log-forward levels and increment
        - ``a0_t … a3_t``, ``a0_t1 … a3_t1``  : jet at t and t+1
        - ``Da0``, ``Da1``, ``Da2``            : jet increments (Δa₀, Δa₁, Δa₂)
        - ``w_XXXX_t``, ``w_XXXX_t1``          : smile at t and t+1
          for each of the 11 moneyness labels (``0850`` … ``1150``)
    """
    panel = generate_spx_panel(n_days=n_days, seed=seed)

    filtered: dict[int, pd.DataFrame] = {}

    for T_months, df in panel.items():
        df = df.reset_index(drop=True)
        n = len(df)

        rows: list[dict] = []
        for t in range(n - 1):
            row_t = df.iloc[t]
            row_t1 = df.iloc[t + 1]
            Du = row_t1["Du"]

            # Filter 1: minimum spot move
            if abs(Du) < 0.001:
                continue

            # Filter 2: cubic R² for both days
            w_t = row_t[_W_COLS].to_numpy(dtype=float)
            w_t1 = row_t1[_W_COLS].to_numpy(dtype=float)
            if _r2_cubic_fit(_K_GRID, w_t) < 0.95 or _r2_cubic_fit(_K_GRID, w_t1) < 0.95:
                continue

            record: dict = {
                "date_t":  row_t["date"],
                "date_t1": row_t1["date"],
                "u_t":     row_t["u"],
                "u_t1":    row_t1["u"],
                "Du":      Du,
                "a0_t":    row_t["a0"],
                "a1_t":    row_t["a1"],
                "a2_t":    row_t["a2"],
                "a3_t":    row_t["a3"],
                "a0_t1":   row_t1["a0"],
                "a1_t1":   row_t1["a1"],
                "a2_t1":   row_t1["a2"],
                "a3_t1":   row_t1["a3"],
                "Da0":     row_t1["a0"] - row_t["a0"],
                "Da1":     row_t1["a1"] - row_t["a1"],
                "Da2":     row_t1["a2"] - row_t["a2"],
            }
            for col in _W_COLS:
                record[f"{col}_t"] = row_t[col]
                record[f"{col}_t1"] = row_t1[col]

            rows.append(record)

        filtered[T_months] = pd.DataFrame(rows).reset_index(drop=True)

    return filtered
