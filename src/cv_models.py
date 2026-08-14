"""
cv_models - Cross-validation forecasting models for smile transport.

Implements four forecasting models of increasing complexity:
  1. Random Walk (benchmark): predict zero changes.
  2. SSR-only: beta estimated, higher-order transport via propagation.
  3. SSR + skew (beta + eta).
  4. Full transport (beta + eta + psi).

Evaluation uses smile-level RMSE and per-jet RMSE in a blocked CV scheme.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .transport import _ols_no_intercept, estimate_transport_hierarchy


# ---------------------------------------------------------------------------
# Model predictions
# ---------------------------------------------------------------------------

def predict_random_walk(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return zero-change predictions (random-walk benchmark).

    Parameters
    ----------
    n : int
        Number of test observations.

    Returns
    -------
    Da0_hat, Da1_hat, Da2_hat : np.ndarray, each shape (n,)
        All-zero arrays.
    """
    zeros = np.zeros(n, dtype=np.float64)
    return zeros.copy(), zeros.copy(), zeros.copy()


def predict_ssr_only(
    a1_train: np.ndarray,
    a2_train: np.ndarray,
    a3_train: np.ndarray,
    Du_train: np.ndarray,
    Da0_train: np.ndarray,
    a1_test: np.ndarray,
    a2_test: np.ndarray,
    a3_test: np.ndarray,
    Du_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Estimate beta on train data; propagate via SSR for all jet changes.

    Fits Da0 = beta * a1 * Du (no intercept) on training data, then predicts:
        Da0_hat = beta * a1 * Du
        Da1_hat = beta * a2 * Du
        Da2_hat = beta * a3 * Du

    Parameters
    ----------
    a1_train, a2_train, a3_train : np.ndarray, shape (T_train,)
        Jet coefficients on the training set.
    Du_train : np.ndarray, shape (T_train,)
        Underlying changes on the training set.
    Da0_train : np.ndarray, shape (T_train,)
        ATM variance changes on the training set.
    a1_test, a2_test, a3_test : np.ndarray, shape (T_test,)
        Jet coefficients on the test set.
    Du_test : np.ndarray, shape (T_test,)
        Underlying changes on the test set.

    Returns
    -------
    Da0_hat, Da1_hat, Da2_hat : np.ndarray, each shape (T_test,)
    beta_hat : float
    """
    out = _ols_no_intercept(
        np.asarray(Da0_train, dtype=np.float64),
        np.asarray(a1_train, dtype=np.float64) * np.asarray(Du_train, dtype=np.float64),
    )
    beta_hat = out["coef"]
    a1_t = np.asarray(a1_test, dtype=np.float64)
    a2_t = np.asarray(a2_test, dtype=np.float64)
    a3_t = np.asarray(a3_test, dtype=np.float64)
    Du_t = np.asarray(Du_test, dtype=np.float64)
    Da0_hat = beta_hat * a1_t * Du_t
    Da1_hat = beta_hat * a2_t * Du_t
    Da2_hat = beta_hat * a3_t * Du_t
    return Da0_hat, Da1_hat, Da2_hat, beta_hat


def predict_ssr_skew(
    a1_train: np.ndarray,
    a2_train: np.ndarray,
    a3_train: np.ndarray,
    Du_train: np.ndarray,
    Da0_train: np.ndarray,
    Da1_train: np.ndarray,
    a1_test: np.ndarray,
    a2_test: np.ndarray,
    a3_test: np.ndarray,
    Du_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Estimate beta and eta on train data; predict jet changes on test.

    Fits transport Steps 1 and 2 on training data, then predicts:
        Da0_hat = beta * a1 * Du
        Da1_hat = (beta * a2 + eta * a1) * Du
        Da2_hat = (beta * a3 + 2*eta * a2) * Du

    Parameters
    ----------
    a1_train, a2_train, a3_train : np.ndarray, shape (T_train,)
    Du_train : np.ndarray, shape (T_train,)
    Da0_train : np.ndarray, shape (T_train,)
    Da1_train : np.ndarray, shape (T_train,)
    a1_test, a2_test, a3_test : np.ndarray, shape (T_test,)
    Du_test : np.ndarray, shape (T_test,)

    Returns
    -------
    Da0_hat, Da1_hat, Da2_hat : np.ndarray, each shape (T_test,)
    beta_hat, eta_hat : float
    """
    a1_tr = np.asarray(a1_train, dtype=np.float64)
    a2_tr = np.asarray(a2_train, dtype=np.float64)
    Du_tr = np.asarray(Du_train, dtype=np.float64)
    Da0_tr = np.asarray(Da0_train, dtype=np.float64)
    Da1_tr = np.asarray(Da1_train, dtype=np.float64)

    step1 = _ols_no_intercept(Da0_tr, a1_tr * Du_tr)
    beta_hat = step1["coef"]

    y2 = Da1_tr - beta_hat * a2_tr * Du_tr
    step2 = _ols_no_intercept(y2, a1_tr * Du_tr)
    eta_hat = step2["coef"]

    a1_t = np.asarray(a1_test, dtype=np.float64)
    a2_t = np.asarray(a2_test, dtype=np.float64)
    a3_t = np.asarray(a3_test, dtype=np.float64)
    Du_t = np.asarray(Du_test, dtype=np.float64)

    Da0_hat = beta_hat * a1_t * Du_t
    Da1_hat = (beta_hat * a2_t + eta_hat * a1_t) * Du_t
    Da2_hat = (beta_hat * a3_t + 2.0 * eta_hat * a2_t) * Du_t
    return Da0_hat, Da1_hat, Da2_hat, beta_hat, eta_hat


def predict_full_transport(
    a1_train: np.ndarray,
    a2_train: np.ndarray,
    a3_train: np.ndarray,
    Du_train: np.ndarray,
    Da0_train: np.ndarray,
    Da1_train: np.ndarray,
    Da2_train: np.ndarray,
    a1_test: np.ndarray,
    a2_test: np.ndarray,
    a3_test: np.ndarray,
    Du_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Estimate beta, eta, psi on train data; predict jet changes on test.

    Fits all three transport steps on training data, then predicts:
        Da0_hat = beta * a1 * Du
        Da1_hat = (beta * a2 + eta * a1) * Du
        Da2_hat = (beta * a3 + 2*eta * a2 + psi * a1) * Du

    Parameters
    ----------
    a1_train, a2_train, a3_train : np.ndarray, shape (T_train,)
    Du_train : np.ndarray, shape (T_train,)
    Da0_train, Da1_train, Da2_train : np.ndarray, shape (T_train,)
    a1_test, a2_test, a3_test : np.ndarray, shape (T_test,)
    Du_test : np.ndarray, shape (T_test,)

    Returns
    -------
    Da0_hat, Da1_hat, Da2_hat : np.ndarray, each shape (T_test,)
    beta_hat, eta_hat, psi_hat : float
    """
    estimates, _ = estimate_transport_hierarchy(
        np.asarray(Da0_train, dtype=np.float64),
        np.asarray(Da1_train, dtype=np.float64),
        np.asarray(Da2_train, dtype=np.float64),
        np.asarray(a1_train, dtype=np.float64),
        np.asarray(a2_train, dtype=np.float64),
        np.asarray(a3_train, dtype=np.float64),
        np.asarray(Du_train, dtype=np.float64),
    )
    beta_hat = estimates["beta"]["coef"]
    eta_hat = estimates["eta"]["coef"]
    psi_hat = estimates["psi"]["coef"]

    a1_t = np.asarray(a1_test, dtype=np.float64)
    a2_t = np.asarray(a2_test, dtype=np.float64)
    a3_t = np.asarray(a3_test, dtype=np.float64)
    Du_t = np.asarray(Du_test, dtype=np.float64)

    Da0_hat = beta_hat * a1_t * Du_t
    Da1_hat = (beta_hat * a2_t + eta_hat * a1_t) * Du_t
    Da2_hat = (beta_hat * a3_t + 2.0 * eta_hat * a2_t + psi_hat * a1_t) * Du_t
    return Da0_hat, Da1_hat, Da2_hat, beta_hat, eta_hat, psi_hat


# ---------------------------------------------------------------------------
# RMSE metrics
# ---------------------------------------------------------------------------

def smile_rmse(
    Da0_hat: np.ndarray,
    Da1_hat: np.ndarray,
    Da2_hat: np.ndarray,
    Da0_true: np.ndarray,
    Da1_true: np.ndarray,
    Da2_true: np.ndarray,
    k_grid: np.ndarray,
) -> float:
    """Compute smile-level RMSE across a log-moneyness grid.

    For each time step t and strike k_j:
        Dw_pred(t, k_j) = Da0_hat[t] + Da1_hat[t]*k_j + 0.5*Da2_hat[t]*k_j^2
        Dw_true(t, k_j) = Da0_true[t] + Da1_true[t]*k_j + 0.5*Da2_true[t]*k_j^2

    RMSE = sqrt(mean_{t,j}[(Dw_pred - Dw_true)^2])

    Parameters
    ----------
    Da0_hat, Da1_hat, Da2_hat : np.ndarray, shape (T,)
        Predicted jet changes.
    Da0_true, Da1_true, Da2_true : np.ndarray, shape (T,)
        True jet changes.
    k_grid : np.ndarray, shape (J,)
        Log-moneyness grid.

    Returns
    -------
    float
        Smile-level RMSE.
    """
    Da0_h = np.asarray(Da0_hat, dtype=np.float64)
    Da1_h = np.asarray(Da1_hat, dtype=np.float64)
    Da2_h = np.asarray(Da2_hat, dtype=np.float64)
    Da0_tr = np.asarray(Da0_true, dtype=np.float64)
    Da1_tr = np.asarray(Da1_true, dtype=np.float64)
    Da2_tr = np.asarray(Da2_true, dtype=np.float64)
    k = np.asarray(k_grid, dtype=np.float64)

    # Broadcast: (T,) outer (J,) -> (T, J)
    Dw_pred = Da0_h[:, None] + Da1_h[:, None] * k[None, :] + 0.5 * Da2_h[:, None] * k[None, :] ** 2
    Dw_true = Da0_tr[:, None] + Da1_tr[:, None] * k[None, :] + 0.5 * Da2_tr[:, None] * k[None, :] ** 2
    return float(np.sqrt(np.mean((Dw_pred - Dw_true) ** 2)))


def _jet_rmse(y_hat: np.ndarray, y_true: np.ndarray) -> float:
    """Root mean squared error for a single jet component."""
    return float(np.sqrt(np.mean((np.asarray(y_hat) - np.asarray(y_true)) ** 2)))


# ---------------------------------------------------------------------------
# Blocked cross-validation
# ---------------------------------------------------------------------------

def blocked_cv(
    panel_df: pd.DataFrame,
    n_folds: int = 5,
) -> dict:
    """Perform n-fold blocked (contiguous) cross-validation.

    The T observations are split into *n_folds* contiguous blocks.  For each
    fold the focal block is the test set and the remaining blocks form the
    training set.

    Required columns in *panel_df*: Da0, Da1, Da2, a1, a2, a3, Du.
    Optional columns: any column named ``w_{k}`` (e.g., ``w_-0.5``) encodes
    a strike level k and is used to compute smile-level RMSE.

    Parameters
    ----------
    panel_df : pd.DataFrame
        Panel data with one row per time step.
    n_folds : int, optional
        Number of contiguous folds (default 5).

    Returns
    -------
    dict with keys:
        ``per_fold`` - dict mapping fold index (0-based) to per-model RMSE dicts.
        ``avg``      - dict with across-fold averaged RMSEs for each model.

    Each per-model RMSE dict has keys:
        ``rmse_Da0``, ``rmse_Da1``, ``rmse_Da2``, ``rmse_smile`` (NaN if no k_grid).
    """
    df = panel_df.reset_index(drop=True)
    T = len(df)

    # Extract required columns
    Da0 = df["Da0"].to_numpy(dtype=np.float64)
    Da1 = df["Da1"].to_numpy(dtype=np.float64)
    Da2 = df["Da2"].to_numpy(dtype=np.float64)
    a1 = df["a1"].to_numpy(dtype=np.float64)
    a2 = df["a2"].to_numpy(dtype=np.float64)
    a3 = df["a3"].to_numpy(dtype=np.float64)
    Du = df["Du"].to_numpy(dtype=np.float64)

    # Parse optional k_grid from column names "w_{float}"
    k_cols = [c for c in df.columns if c.startswith("w_")]
    if k_cols:
        k_grid = np.array([float(c[2:]) for c in k_cols], dtype=np.float64)
    else:
        k_grid = None

    # Contiguous fold boundaries
    fold_sizes = np.full(n_folds, T // n_folds, dtype=int)
    fold_sizes[: T % n_folds] += 1  # distribute remainder
    boundaries = np.concatenate([[0], np.cumsum(fold_sizes)])
    fold_indices = [np.arange(boundaries[i], boundaries[i + 1]) for i in range(n_folds)]

    model_names = ["rw", "ssr_only", "ssr_skew", "full_transport"]
    per_fold: dict[int, dict] = {}

    for fold_i, test_idx in enumerate(fold_indices):
        train_idx = np.concatenate([fold_indices[j] for j in range(n_folds) if j != fold_i])

        # Slices
        tr = train_idx
        te = test_idx
        n_te = len(te)

        results: dict[str, dict] = {}

        # ---- Random Walk ----
        Da0_h, Da1_h, Da2_h = predict_random_walk(n_te)
        results["rw"] = {
            "rmse_Da0": _jet_rmse(Da0_h, Da0[te]),
            "rmse_Da1": _jet_rmse(Da1_h, Da1[te]),
            "rmse_Da2": _jet_rmse(Da2_h, Da2[te]),
            "rmse_smile": (
                smile_rmse(Da0_h, Da1_h, Da2_h, Da0[te], Da1[te], Da2[te], k_grid)
                if k_grid is not None else float("nan")
            ),
        }

        # ---- SSR only ----
        Da0_h, Da1_h, Da2_h, _ = predict_ssr_only(
            a1[tr], a2[tr], a3[tr], Du[tr], Da0[tr],
            a1[te], a2[te], a3[te], Du[te],
        )
        results["ssr_only"] = {
            "rmse_Da0": _jet_rmse(Da0_h, Da0[te]),
            "rmse_Da1": _jet_rmse(Da1_h, Da1[te]),
            "rmse_Da2": _jet_rmse(Da2_h, Da2[te]),
            "rmse_smile": (
                smile_rmse(Da0_h, Da1_h, Da2_h, Da0[te], Da1[te], Da2[te], k_grid)
                if k_grid is not None else float("nan")
            ),
        }

        # ---- SSR + skew ----
        Da0_h, Da1_h, Da2_h, _, _ = predict_ssr_skew(
            a1[tr], a2[tr], a3[tr], Du[tr], Da0[tr], Da1[tr],
            a1[te], a2[te], a3[te], Du[te],
        )
        results["ssr_skew"] = {
            "rmse_Da0": _jet_rmse(Da0_h, Da0[te]),
            "rmse_Da1": _jet_rmse(Da1_h, Da1[te]),
            "rmse_Da2": _jet_rmse(Da2_h, Da2[te]),
            "rmse_smile": (
                smile_rmse(Da0_h, Da1_h, Da2_h, Da0[te], Da1[te], Da2[te], k_grid)
                if k_grid is not None else float("nan")
            ),
        }

        # ---- Full transport ----
        Da0_h, Da1_h, Da2_h, _, _, _ = predict_full_transport(
            a1[tr], a2[tr], a3[tr], Du[tr], Da0[tr], Da1[tr], Da2[tr],
            a1[te], a2[te], a3[te], Du[te],
        )
        results["full_transport"] = {
            "rmse_Da0": _jet_rmse(Da0_h, Da0[te]),
            "rmse_Da1": _jet_rmse(Da1_h, Da1[te]),
            "rmse_Da2": _jet_rmse(Da2_h, Da2[te]),
            "rmse_smile": (
                smile_rmse(Da0_h, Da1_h, Da2_h, Da0[te], Da1[te], Da2[te], k_grid)
                if k_grid is not None else float("nan")
            ),
        }

        per_fold[fold_i] = results

    # Average across folds
    avg: dict[str, dict] = {}
    for model in model_names:
        avg[model] = {}
        for metric in ("rmse_Da0", "rmse_Da1", "rmse_Da2", "rmse_smile"):
            values = [per_fold[i][model][metric] for i in range(n_folds)]
            finite = [v for v in values if np.isfinite(v)]
            avg[model][metric] = float(np.mean(finite)) if finite else float("nan")

    return {"per_fold": per_fold, "avg": avg}
