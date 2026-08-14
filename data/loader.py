"""
data.loader
===========

Fetch live SPX spot prices and option chains via the Massive API, and
construct implied-volatility surfaces at a standard moneyness grid.

Environment variables
---------------------
MASSIVE_API_KEY : str
    API key for the Massive RESTClient.  Must be set before calling any
    live-data function.
"""

import os

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm
from massive import RESTClient

# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------

#: Flat SOFR proxy used when no external rate feed is available.
DEFAULT_RATE: float = 0.05

#: Approximate SPX continuous dividend yield.
DEFAULT_DIV_YIELD: float = 0.015

#: Standard moneyness grid (K/F ratios).
MONEYNESS_GRID: list[float] = [
    0.85, 0.90, 0.925, 0.95, 0.975,
    1.00,
    1.025, 1.05, 1.075, 1.10, 1.15,
]


# ---------------------------------------------------------------------------
# Forward price
# ---------------------------------------------------------------------------

def compute_forward(
    spot: float,
    rate: float,
    div_yield: float,
    T: float,
) -> float:
    """Compute the cost-of-carry forward price.

    Parameters
    ----------
    spot:
        Current index level S.
    rate:
        Continuously compounded risk-free rate r (e.g. 0.05 for 5%).
    div_yield:
        Continuous dividend yield q (e.g. 0.015 for 1.5%).
    T:
        Time to expiry in years.

    Returns
    -------
    float
        Forward price F = S · exp((r − q) · T).
    """
    return spot * np.exp((rate - div_yield) * T)


# ---------------------------------------------------------------------------
# Black-Scholes helpers (internal)
# ---------------------------------------------------------------------------

def _bs_price(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    option_type: str,
) -> float:
    """Return the Black-Scholes price for a European call or put."""
    if T <= 0.0 or sigma <= 0.0:
        intrinsic_call = max(S * np.exp(-q * T) - K * np.exp(-r * T), 0.0)
        return intrinsic_call if option_type == "call" else max(K * np.exp(-r * T) - S * np.exp(-q * T), 0.0)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    discount_S = S * np.exp(-q * T)
    discount_K = K * np.exp(-r * T)
    if option_type == "call":
        return discount_S * norm.cdf(d1) - discount_K * norm.cdf(d2)
    return discount_K * norm.cdf(-d2) - discount_S * norm.cdf(-d1)


def _implied_vol(
    price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    option_type: str = "call",
    tol: float = 1e-8,
) -> float:
    """Compute Black-Scholes implied volatility via Brent root-finding.

    Parameters
    ----------
    price:
        Observed option price (mid or last).
    S, K, T, r, q:
        Spot, strike, time-to-expiry (years), rate, dividend yield.
    option_type:
        ``'call'`` or ``'put'``.
    tol:
        Absolute tolerance passed to :func:`scipy.optimize.brentq`.

    Returns
    -------
    float
        Implied volatility, or ``np.nan`` if root-finding fails.
    """
    objective = lambda sigma: _bs_price(S, K, T, r, q, sigma, option_type) - price
    try:
        return brentq(objective, 1e-6, 10.0, xtol=tol, maxiter=200)
    except ValueError:
        return np.nan


# ---------------------------------------------------------------------------
# Live data fetching
# ---------------------------------------------------------------------------

def fetch_spx_spot(start_date: str, end_date: str) -> pd.DataFrame:
    """Fetch daily SPX OHLC prices from the Massive API.

    Parameters
    ----------
    start_date:
        First date in ``'YYYY-MM-DD'`` format (inclusive).
    end_date:
        Last date in ``'YYYY-MM-DD'`` format (inclusive).

    Returns
    -------
    pd.DataFrame
        Columns: ``date`` (datetime64), ``open``, ``high``, ``low``,
        ``close`` (all float64), sorted ascending by date.

    Raises
    ------
    KeyError
        If ``MASSIVE_API_KEY`` is not set in the environment.
    ValueError
        If the returned DataFrame fails validation.
    """
    client = RESTClient(api_key=os.environ["MASSIVE_API_KEY"])
    bars = client.get_aggs(
        ticker="SPX",
        multiplier=1,
        timespan="day",
        from_=start_date,
        to=end_date,
    )
    records = [
        {
            "date": pd.Timestamp(bar.timestamp, unit="ms").normalize(),
            "open": float(bar.open),
            "high": float(bar.high),
            "low": float(bar.low),
            "close": float(bar.close),
        }
        for bar in bars
    ]
    df = pd.DataFrame(records).sort_values("date").reset_index(drop=True)
    _validate_spot_df(df)
    return df


def fetch_spx_options(
    date: str,
    min_dte: int = 20,
    max_dte: int = 800,
) -> pd.DataFrame:
    """Fetch the SPX option chain for a single date from the Massive API.

    Parameters
    ----------
    date:
        Observation date in ``'YYYY-MM-DD'`` format.
    min_dte:
        Minimum days-to-expiry to include.
    max_dte:
        Maximum days-to-expiry to include.

    Returns
    -------
    pd.DataFrame
        Columns: ``ticker``, ``expiration_date``, ``strike``,
        ``option_type`` (``'call'``/``'put'``), ``bid``, ``ask``, ``mid``,
        ``last_price``, ``volume``, ``open_interest``, ``dte``.

    Raises
    ------
    ValueError
        If the returned DataFrame fails validation.
    """
    as_of = pd.Timestamp(date)
    exp_min = (as_of + pd.Timedelta(days=min_dte)).strftime("%Y-%m-%d")
    exp_max = (as_of + pd.Timedelta(days=max_dte)).strftime("%Y-%m-%d")

    client = RESTClient(api_key=os.environ["MASSIVE_API_KEY"])
    contracts = client.list_options_contracts(
        underlying_ticker="SPX",
        as_of=date,
        expiration_date_gte=exp_min,
        expiration_date_lte=exp_max,
        limit=1000,
    )

    records = []
    for c in contracts:
        day = getattr(c, "day", None)
        records.append(
            {
                "ticker": c.ticker,
                "expiration_date": pd.Timestamp(c.expiration_date),
                "strike": float(c.strike_price),
                "option_type": c.contract_type,
                "bid": float(day.bid) if day is not None else np.nan,
                "ask": float(day.ask) if day is not None else np.nan,
                "mid": (float(day.bid) + float(day.ask)) / 2.0 if day is not None else np.nan,
                "last_price": float(day.close) if day is not None else np.nan,
                "volume": float(day.volume) if day is not None else np.nan,
                "open_interest": float(getattr(c, "open_interest", np.nan)),
            }
        )

    df = pd.DataFrame(records)
    df["dte"] = (df["expiration_date"] - as_of).dt.days
    df = df[(df["dte"] >= min_dte) & (df["dte"] <= max_dte)].reset_index(drop=True)
    _validate_options_df(df)
    return df


# ---------------------------------------------------------------------------
# IV surface construction
# ---------------------------------------------------------------------------

def build_iv_surface(
    options_df: pd.DataFrame,
    spot: float,
    rate: float,
    tenor_days: int,
    div_yield: float = DEFAULT_DIV_YIELD,
) -> pd.DataFrame:
    """Compute the Black-Scholes IV surface at the standard moneyness grid.

    Selects options whose DTE is closest to ``tenor_days`` (within ±5 days or
    the nearest available expiry), computes per-contract implied vols, then
    linearly interpolates onto the 11-point moneyness grid.

    Parameters
    ----------
    options_df:
        Raw option chain as returned by :func:`fetch_spx_options`.
    spot:
        Current SPX level S.
    rate:
        Risk-free rate r (continuously compounded).
    tenor_days:
        Target tenor in calendar days (used to select the expiry slice and
        to define T = tenor_days / 365).
    div_yield:
        Continuous dividend yield q.

    Returns
    -------
    pd.DataFrame
        One row per moneyness level with columns:
        ``moneyness`` (K/F), ``k`` (log(K/F)), ``w`` (σ²·T),
        ``iv`` (σ), ``tenor_days``, ``forward``.

    Raises
    ------
    ValueError
        If the surface contains NaN or negative total-variance values.
    """
    T = tenor_days / 365.0
    F = compute_forward(spot, rate, div_yield, T)

    df = options_df.copy()
    df["dte_diff"] = (df["dte"] - tenor_days).abs()
    nearest = df["dte_diff"].min()
    # Allow up to 5 calendar-day slack around the target expiry
    df = df[df["dte_diff"] <= max(5, nearest)].copy()

    # Prefer mid price; fall back to last traded price
    df["price"] = df["mid"].where(
        df["mid"].notna() & (df["mid"] > 0),
        other=df["last_price"],
    )
    df = df[df["price"] > 0].copy()

    df["iv"] = df.apply(
        lambda row: _implied_vol(
            price=row["price"],
            S=spot,
            K=row["strike"],
            T=T,
            r=rate,
            q=div_yield,
            option_type=row["option_type"],
        ),
        axis=1,
    )
    df = df[df["iv"].notna() & (df["iv"] > 0)].copy()
    df["k"] = np.log(df["strike"] / F)
    df["w"] = df["iv"] ** 2 * T
    df = df.sort_values("k")

    k_grid = np.log(np.array(MONEYNESS_GRID))
    w_interp = np.interp(k_grid, df["k"].values, df["w"].values)

    result = pd.DataFrame(
        {
            "moneyness": MONEYNESS_GRID,
            "k": k_grid,
            "w": w_interp,
            "iv": np.sqrt(np.maximum(w_interp / T, 0.0)),
            "tenor_days": tenor_days,
            "forward": F,
        }
    )
    _validate_surface_df(result)
    return result


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _validate_spot_df(df: pd.DataFrame) -> None:
    """Assert that a spot DataFrame has the required structure.

    Parameters
    ----------
    df:
        DataFrame to validate.

    Raises
    ------
    ValueError
        On missing columns, NaN prices, or non-positive closes.
    """
    required = {"date", "open", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Spot DataFrame missing columns: {missing}")
    if df["close"].isna().any():
        raise ValueError("Spot DataFrame contains NaN close prices.")
    if (df["close"] <= 0).any():
        raise ValueError("Spot DataFrame contains non-positive close prices.")


def _validate_options_df(df: pd.DataFrame) -> None:
    """Assert that an options DataFrame has the required structure.

    Parameters
    ----------
    df:
        DataFrame to validate.

    Raises
    ------
    ValueError
        On missing columns, empty result, or unexpected option_type values.
    """
    required = {"strike", "option_type", "dte", "expiration_date"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Options DataFrame missing columns: {missing}")
    if df.empty:
        raise ValueError("Options DataFrame is empty after DTE filtering.")
    unexpected = set(df["option_type"].unique()) - {"call", "put"}
    if unexpected:
        raise ValueError(
            f"option_type column contains unexpected values: {unexpected}"
        )


def _validate_surface_df(df: pd.DataFrame) -> None:
    """Assert that an IV surface DataFrame contains valid total-variance values.

    Parameters
    ----------
    df:
        DataFrame to validate.

    Raises
    ------
    ValueError
        If any total-variance value is NaN or negative.
    """
    if df["w"].isna().any():
        raise ValueError("IV surface contains NaN total-variance values.")
    if (df["w"] < 0).any():
        raise ValueError("IV surface contains negative total-variance values.")
