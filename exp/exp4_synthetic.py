"""
Exp 4: Synthetic finite-sample validation and power analysis for transport estimators.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from data.synthetic import generate_filtered_panel, TRUE_PARAMS, TENORS_MONTHS
from src.transport import estimate_transport_hierarchy

_RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')


# ---------------------------------------------------------------------------
# Residual extraction
# ---------------------------------------------------------------------------

def generate_synthetic_residuals(
    panels: dict,
    tenor: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, tuple]:
    """Extract empirical residuals from the fitted transport hierarchy.

    Fits the full three-step hierarchy on the filtered pair panel for the
    given tenor and returns the per-step residuals alongside the regressor
    DataFrame and the true parameters.

    Parameters
    ----------
    panels : dict[int, pd.DataFrame]
        Filtered pair panels from ``generate_filtered_panel``.
    tenor : int, optional
        Tenor in months (default 3).

    Returns
    -------
    eps0 : np.ndarray, shape (T,)
        Step-1 residuals (ATM level equation).
    eps1 : np.ndarray, shape (T,)
        Step-2 residuals (skew equation).
    eps2 : np.ndarray, shape (T,)
        Step-3 residuals (curvature equation).
    regressors_df : pd.DataFrame
        Columns: a1, a2, a3, Du, Da0, Da1, Da2 for the full panel.
    true_params : tuple[float, float, float]
        True (beta, eta, psi) from ``TRUE_PARAMS[tenor]``.
    """
    df = panels[tenor]
    Da0 = df['Da0'].to_numpy(dtype=float)
    Da1 = df['Da1'].to_numpy(dtype=float)
    Da2 = df['Da2'].to_numpy(dtype=float)
    a1  = df['a1_t'].to_numpy(dtype=float)
    a2  = df['a2_t'].to_numpy(dtype=float)
    a3  = df['a3_t'].to_numpy(dtype=float)
    Du  = df['Du'].to_numpy(dtype=float)

    _, residuals = estimate_transport_hierarchy(Da0, Da1, Da2, a1, a2, a3, Du)

    regressors_df = pd.DataFrame({
        'a1': a1, 'a2': a2, 'a3': a3, 'Du': Du,
        'Da0': Da0, 'Da1': Da1, 'Da2': Da2,
    })
    true_params = TRUE_PARAMS[tenor]
    return residuals['eps0'], residuals['eps1'], residuals['eps2'], regressors_df, true_params


# ---------------------------------------------------------------------------
# Moving-block residual resampler
# ---------------------------------------------------------------------------

def moving_block_resample_residuals(
    eps_triples: np.ndarray,
    n_target: int,
    block_length: int = 5,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Resample a (T, 3) residual matrix using moving-block bootstrap.

    Draws ceil(n_target / block_length) overlapping blocks at random start
    positions (with replacement) and concatenates them, trimming to exactly
    n_target rows.

    Parameters
    ----------
    eps_triples : np.ndarray, shape (T, 3)
        Original residuals for the three transport equations.
    n_target : int
        Desired number of rows in the resampled output.
    block_length : int, optional
        Length of each moving block (default 5).
    rng : np.random.Generator, optional
        Random-number generator.  A new seeded generator is created if None.

    Returns
    -------
    np.ndarray, shape (n_target, 3)
        Resampled residuals preserving within-block serial correlation.
    """
    eps_triples = np.asarray(eps_triples, dtype=float)
    T = len(eps_triples)
    if rng is None:
        rng = np.random.default_rng()
    n_blocks = int(np.ceil(n_target / block_length))
    max_start = T - block_length
    starts = rng.integers(0, max_start + 1, size=n_blocks)
    pieces = [eps_triples[s: s + block_length] for s in starts]
    return np.concatenate(pieces, axis=0)[:n_target]


# ---------------------------------------------------------------------------
# Monte Carlo replication study
# ---------------------------------------------------------------------------

def run_synthetic_replication(
    panels: dict,
    n_rep: int = 500,
    block_length: int = 5,
    seed: int = 42,
    tenor: int = 3,
) -> pd.DataFrame:
    """Monte Carlo replication study for the transport hierarchy estimator.

    For each of n_rep replications:
    1. Resample the (T, 3) residual matrix via moving-block bootstrap.
    2. Construct synthetic jet changes using the true parameters and the
       original regressor sequence.
    3. Re-estimate (beta, eta, psi) via the full OLS hierarchy (HC3).
    4. Record point estimates and HC3-based standard errors.

    Parameters
    ----------
    panels : dict[int, pd.DataFrame]
    n_rep : int, optional
        Number of Monte Carlo replications (default 500).
    block_length : int, optional
        Moving-block length for residual resampling (default 5).
    seed : int, optional
        Random seed (default 42).
    tenor : int, optional
        Tenor to use for the replication study (default 3 months).

    Returns
    -------
    pd.DataFrame
        Shape (n_rep, 6).  Columns: beta_hat, eta_hat, psi_hat,
        se_beta, se_eta, se_psi.
    """
    eps0, eps1, eps2, reg_df, true_params = generate_synthetic_residuals(panels, tenor)
    beta_true, eta_true, psi_true = true_params

    T = len(eps0)
    eps_triples = np.column_stack([eps0, eps1, eps2])  # (T, 3)

    a1 = reg_df['a1'].to_numpy(dtype=float)
    a2 = reg_df['a2'].to_numpy(dtype=float)
    a3 = reg_df['a3'].to_numpy(dtype=float)
    Du = reg_df['Du'].to_numpy(dtype=float)

    rng = np.random.default_rng(seed)
    records = []

    for _ in range(n_rep):
        eps_new = moving_block_resample_residuals(eps_triples, T, block_length, rng)

        # Synthetic jet changes under true model
        Da0_s = beta_true * a1 * Du + eps_new[:, 0]
        Da1_s = (beta_true * a2 + eta_true * a1) * Du + eps_new[:, 1]
        Da2_s = (beta_true * a3 + 2.0 * eta_true * a2 + psi_true * a1) * Du + eps_new[:, 2]

        estimates, _ = estimate_transport_hierarchy(Da0_s, Da1_s, Da2_s, a1, a2, a3, Du)

        def _safe_se(coef: float, t: float) -> float:
            return abs(coef / t) if abs(t) > 1e-10 else float('nan')

        records.append({
            'beta_hat': estimates['beta']['coef'],
            'eta_hat':  estimates['eta']['coef'],
            'psi_hat':  estimates['psi']['coef'],
            'se_beta':  _safe_se(estimates['beta']['coef'], estimates['beta']['t_stat']),
            'se_eta':   _safe_se(estimates['eta']['coef'],  estimates['eta']['t_stat']),
            'se_psi':   _safe_se(estimates['psi']['coef'],  estimates['psi']['t_stat']),
        })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Calibration statistics
# ---------------------------------------------------------------------------

def compute_calibration_stats(
    true_params: tuple[float, float, float],
    estimates_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute bias, standard deviation, reported SE, and empirical 95% coverage.

    Parameters
    ----------
    true_params : tuple[float, float, float]
        True (beta, eta, psi).
    estimates_df : pd.DataFrame
        Output of :func:`run_synthetic_replication`.  Must contain columns
        ``{beta,eta,psi}_hat`` and ``se_{beta,eta,psi}``.

    Returns
    -------
    pd.DataFrame
        Index: ['beta', 'eta', 'psi'].  Columns:
        ``true_val``, ``bias``, ``empirical_sd``,
        ``mean_reported_se``, ``coverage_95``.
    """
    beta_true, eta_true, psi_true = true_params
    true_vals = {'beta': beta_true, 'eta': eta_true, 'psi': psi_true}
    rows = []

    for name, true_val in true_vals.items():
        hats = estimates_df[f'{name}_hat'].to_numpy(dtype=float)
        ses  = estimates_df[f'se_{name}'].to_numpy(dtype=float)

        bias         = float(np.nanmean(hats) - true_val)
        empirical_sd = float(np.nanstd(hats, ddof=1))
        mean_se      = float(np.nanmean(ses))

        # 95% coverage: |estimate - true| / se ≤ 1.96
        valid = np.isfinite(ses) & (ses > 0)
        coverage = float(np.mean(np.abs(hats[valid] - true_val) / ses[valid] <= 1.96))

        rows.append({
            'param':            name,
            'true_val':         true_val,
            'bias':             bias,
            'empirical_sd':     empirical_sd,
            'mean_reported_se': mean_se,
            'coverage_95':      coverage,
        })

    return pd.DataFrame(rows).set_index('param')


# ---------------------------------------------------------------------------
# Power study
# ---------------------------------------------------------------------------

def run_power_study(
    panels: dict,
    ns: list[int] | None = None,
    n_rep: int = 200,
    seed: int = 42,
    tenor: int = 3,
) -> pd.DataFrame:
    """Power analysis for the two-sided test H₀: η = 0 at the 5% level.

    For each sample size N, subsets the panel to N observations, resamples
    residuals to length N, generates synthetic data under the true model
    (with true η > 0 for the 3M tenor), re-estimates the hierarchy, and
    checks whether the HC3 t-statistic for η exceeds 1.96 in absolute value.

    Parameters
    ----------
    panels : dict[int, pd.DataFrame]
    ns : list of int, optional
        Sample sizes to evaluate.  Defaults to ``[50, 100, 200, 500]``.
    n_rep : int, optional
        Replications per sample size (default 200).
    seed : int, optional
        Random seed (default 42).
    tenor : int, optional
        Tenor to use (default 3 months; true η ≈ 0.90 > 0).

    Returns
    -------
    pd.DataFrame
        Columns: N, rejection_rate.
    """
    if ns is None:
        ns = [50, 100, 200, 500]

    df = panels[tenor]
    Da0_full = df['Da0'].to_numpy(dtype=float)
    Da1_full = df['Da1'].to_numpy(dtype=float)
    Da2_full = df['Da2'].to_numpy(dtype=float)
    a1_full  = df['a1_t'].to_numpy(dtype=float)
    a2_full  = df['a2_t'].to_numpy(dtype=float)
    a3_full  = df['a3_t'].to_numpy(dtype=float)
    Du_full  = df['Du'].to_numpy(dtype=float)

    beta_true, eta_true, psi_true = TRUE_PARAMS[tenor]
    rng = np.random.default_rng(seed)
    rows = []

    for N in ns:
        n_use = min(N, len(Da0_full))
        a1 = a1_full[:n_use]; a2 = a2_full[:n_use]
        a3 = a3_full[:n_use]; Du = Du_full[:n_use]

        # Residuals from fitting the hierarchy on N obs
        _, res_N = estimate_transport_hierarchy(
            Da0_full[:n_use], Da1_full[:n_use], Da2_full[:n_use],
            a1, a2, a3, Du,
        )
        eps_triples_N = np.column_stack([res_N['eps0'], res_N['eps1'], res_N['eps2']])

        reject_count = 0
        for _ in range(n_rep):
            eps_new = moving_block_resample_residuals(
                eps_triples_N, n_use, block_length=5, rng=rng,
            )
            Da0_s = beta_true * a1 * Du + eps_new[:, 0]
            Da1_s = (beta_true * a2 + eta_true * a1) * Du + eps_new[:, 1]
            Da2_s = (beta_true * a3 + 2.0 * eta_true * a2 + psi_true * a1) * Du + eps_new[:, 2]

            est, _ = estimate_transport_hierarchy(Da0_s, Da1_s, Da2_s, a1, a2, a3, Du)
            if abs(est['eta']['t_stat']) > 1.96:
                reject_count += 1

        rows.append({'N': N, 'rejection_rate': reject_count / n_rep})
        print(f'  N={N:4d}  rejection_rate={reject_count / n_rep:.3f}')

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _plot_coefficient_distributions(estimates_df: pd.DataFrame, true_params: tuple, out_path: str) -> None:
    """Histogram of beta/eta/psi across replications with true-value markers."""
    beta_true, eta_true, psi_true = true_params
    param_map = [
        ('beta_hat', beta_true, 'β'),
        ('eta_hat',  eta_true,  'η'),
        ('psi_hat',  psi_true,  'ψ'),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (col, true_val, label) in zip(axes, param_map):
        vals = estimates_df[col].dropna().to_numpy()
        ax.hist(vals, bins=40, color='steelblue', alpha=0.75, edgecolor='white')
        ax.axvline(true_val, color='firebrick', lw=2, ls='--', label=f'True {label}={true_val:.3f}')
        ax.axvline(vals.mean(), color='darkorange', lw=1.5, ls=':', label=f'Mean={vals.mean():.3f}')
        ax.set_xlabel(f'{label} estimate')
        ax.set_title(f'{label} distribution')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    fig.suptitle('Exp 4 – Replication Distribution of Transport Coefficients (3M)', fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_power_curve(power_df: pd.DataFrame, true_eta: float, out_path: str) -> None:
    """Rejection rate vs sample size for H₀: η = 0."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(power_df['N'], power_df['rejection_rate'], 'o-',
            color='steelblue', lw=2, ms=7)
    ax.axhline(0.05, color='grey', lw=1, ls='--', label='Nominal size 5%')
    ax.axhline(0.80, color='firebrick', lw=1, ls=':', label='80% power')
    ax.set_xlabel('Sample size N')
    ax.set_ylabel('Rejection rate')
    ax.set_title(f'Exp 4 – Power of H₀: η=0 Test (true η={true_eta:.3f}, 3M tenor)')
    ax.set_ylim(-0.02, 1.05)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run Exp 4 synthetic validation: calibration and power study."""
    os.makedirs(_RESULTS_DIR, exist_ok=True)

    print('Exp 4: Loading synthetic panel …')
    panels = generate_filtered_panel(n_days=1200, seed=42)

    # ---- Replication study ----
    print('\nExp 4: Monte Carlo replication (n_rep=500, 3M tenor) …')
    estimates_df = run_synthetic_replication(panels, n_rep=500, block_length=5, seed=42, tenor=3)

    true_params_3m = TRUE_PARAMS[3]
    calib_df = compute_calibration_stats(true_params_3m, estimates_df)
    print('\nCalibration statistics (3M tenor):')
    print(calib_df.round(5).to_string())

    # ---- Power study ----
    print('\nExp 4: Power study (H₀: η=0, ns=[50,100,200,500], n_rep=200) …')
    power_df = run_power_study(panels, ns=[50, 100, 200, 500], n_rep=200, seed=42, tenor=3)
    print('\nPower study results:')
    print(power_df.round(3).to_string(index=False))

    # ---- Save CSVs ----
    cal_path = os.path.join(_RESULTS_DIR, 'exp4_calibration_stats.csv')
    calib_df.to_csv(cal_path)
    print(f'\nSaved {cal_path}')

    # ---- Plots ----
    p1 = os.path.join(_RESULTS_DIR, 'exp4_coefficient_distributions.png')
    _plot_coefficient_distributions(estimates_df, true_params_3m, p1)
    print(f'Saved {p1}')

    p2 = os.path.join(_RESULTS_DIR, 'exp4_power_curve.png')
    _plot_power_curve(power_df, true_eta=TRUE_PARAMS[3][1], out_path=p2)
    print(f'Saved {p2}')

    print('\nExp 4 complete.')


if __name__ == '__main__':
    main()
