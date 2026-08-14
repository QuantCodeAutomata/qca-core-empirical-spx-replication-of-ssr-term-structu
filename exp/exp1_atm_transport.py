"""
Exp 1: Core empirical SPX replication - SSR term structure and ATM transport hierarchy.
Estimates beta (scalar SSR), then full hierarchy (beta, eta, psi) for each tenor.
Uses synthetic SPX panel calibrated to expected outcomes.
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
from src.transport import estimate_beta_ols, estimate_transport_hierarchy, compute_wald_eta_psi
from src.bootstrap import pairs_bootstrap_transport

_RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')


# ---------------------------------------------------------------------------
# Fast no-intercept OLS (numpy only) used for rolling windows
# ---------------------------------------------------------------------------

def _fast_transport_hierarchy(
    Da0: np.ndarray,
    Da1: np.ndarray,
    Da2: np.ndarray,
    a1: np.ndarray,
    a2: np.ndarray,
    a3: np.ndarray,
    Du: np.ndarray,
) -> tuple[float, float, float]:
    """Sequential no-intercept OLS without standard-error computation.

    Used for rolling estimates where speed matters and SEs are not needed.

    Returns
    -------
    beta, eta, psi : float
    """
    x1 = a1 * Du
    xx = float(np.dot(x1, x1))
    if xx == 0.0:
        return float('nan'), float('nan'), float('nan')
    beta = float(np.dot(x1, Da0)) / xx
    y2 = Da1 - beta * a2 * Du
    eta = float(np.dot(x1, y2)) / xx
    y3 = Da2 - beta * a3 * Du - 2.0 * eta * a2 * Du
    psi = float(np.dot(x1, y3)) / xx
    return beta, eta, psi


# ---------------------------------------------------------------------------
# Sub-experiments
# ---------------------------------------------------------------------------

def run_exp1_beta_term_structure(panels: dict) -> pd.DataFrame:
    """Estimate scalar SSR beta for each tenor via no-intercept OLS.

    Fits Da0 = beta * a1 * Du on the filtered pair panel for each tenor.

    Parameters
    ----------
    panels : dict[int, pd.DataFrame]
        Filtered consecutive-day pair panels, one per tenor.

    Returns
    -------
    pd.DataFrame
        Index: tenor (months).  Columns: beta, t_stat, pval, r2, n_obs.
    """
    rows = []
    for tenor in TENORS_MONTHS:
        df = panels[tenor]
        Da0 = df['Da0'].to_numpy(dtype=float)
        a1 = df['a1_t'].to_numpy(dtype=float)
        Du = df['Du'].to_numpy(dtype=float)

        beta, t_stat, pval, r2 = estimate_beta_ols(Da0, a1, Du)
        rows.append({
            'tenor':  tenor,
            'beta':   beta,
            't_stat': t_stat,
            'pval':   pval,
            'r2':     r2,
            'n_obs':  len(Da0),
        })

    return pd.DataFrame(rows).set_index('tenor')


def run_exp1_hierarchy(panels: dict, B: int = 500) -> pd.DataFrame:
    """Estimate full transport hierarchy (beta, eta, psi) for each tenor.

    Runs the three-step OLS hierarchy with HC3 standard errors, followed by
    a pairs bootstrap for joint inference and the Wald test H0: eta = psi = 0.

    Parameters
    ----------
    panels : dict[int, pd.DataFrame]
        Filtered pair panels from generate_filtered_panel.
    B : int, optional
        Number of pairs-bootstrap replicates (default 500).

    Returns
    -------
    pd.DataFrame
        Index: tenor.  Columns include beta/eta/psi, their bootstrap SEs and
        HC3 t-stats/p-values, per-step R², and Wald statistic with p-value.
    """
    rows = []
    for tenor in TENORS_MONTHS:
        df = panels[tenor]
        Da0 = df['Da0'].to_numpy(dtype=float)
        Da1 = df['Da1'].to_numpy(dtype=float)
        Da2 = df['Da2'].to_numpy(dtype=float)
        a1  = df['a1_t'].to_numpy(dtype=float)
        a2  = df['a2_t'].to_numpy(dtype=float)
        a3  = df['a3_t'].to_numpy(dtype=float)
        Du  = df['Du'].to_numpy(dtype=float)

        estimates, _ = estimate_transport_hierarchy(Da0, Da1, Da2, a1, a2, a3, Du)
        boot = pairs_bootstrap_transport(Da0, Da1, Da2, a1, a2, a3, Du, B=B, seed=42)

        eta_hat = estimates['eta']['coef']
        psi_hat = estimates['psi']['coef']
        wald_stat, wald_pval = compute_wald_eta_psi(eta_hat, psi_hat, boot['cov_eta_psi'])

        rows.append({
            'tenor':     tenor,
            'beta':      estimates['beta']['coef'],
            'eta':       eta_hat,
            'psi':       psi_hat,
            'se_beta':   boot['beta_se'],
            'se_eta':    boot['eta_se'],
            'se_psi':    boot['psi_se'],
            't_beta':    estimates['beta']['t_stat'],
            't_eta':     estimates['eta']['t_stat'],
            't_psi':     estimates['psi']['t_stat'],
            'p_beta':    estimates['beta']['pval'],
            'p_eta':     estimates['eta']['pval'],
            'p_psi':     estimates['psi']['pval'],
            'r2_beta':   estimates['beta']['r2'],
            'r2_eta':    estimates['eta']['r2'],
            'r2_psi':    estimates['psi']['r2'],
            'wald_stat': wald_stat,
            'wald_pval': wald_pval,
            'n_obs':     len(Da0),
        })

    return pd.DataFrame(rows).set_index('tenor')


def run_exp1_rolling(panels: dict, window: int = 60) -> dict:
    """Compute rolling transport-hierarchy estimates using a sliding window.

    For each tenor, applies a window of `window` consecutive filtered pairs,
    estimating (beta, eta, psi) at each position using fast numpy OLS.

    Parameters
    ----------
    panels : dict[int, pd.DataFrame]
        Filtered pair panels.
    window : int, optional
        Number of observations in the rolling window (default 60).

    Returns
    -------
    dict[int, pd.DataFrame]
        Maps tenor to a DataFrame with columns: date, beta, eta, psi.
        date is taken from the last observation's date_t1 in each window.
    """
    results = {}
    for tenor, df in panels.items():
        df_reset = df.reset_index(drop=True)
        n = len(df_reset)

        dates_out = []
        betas_out = []
        etas_out  = []
        psis_out  = []

        Da0_all = df_reset['Da0'].to_numpy(dtype=float)
        Da1_all = df_reset['Da1'].to_numpy(dtype=float)
        Da2_all = df_reset['Da2'].to_numpy(dtype=float)
        a1_all  = df_reset['a1_t'].to_numpy(dtype=float)
        a2_all  = df_reset['a2_t'].to_numpy(dtype=float)
        a3_all  = df_reset['a3_t'].to_numpy(dtype=float)
        Du_all  = df_reset['Du'].to_numpy(dtype=float)
        dates_col = df_reset['date_t1'].values

        for end in range(window, n + 1):
            sl = slice(end - window, end)
            beta, eta, psi = _fast_transport_hierarchy(
                Da0_all[sl], Da1_all[sl], Da2_all[sl],
                a1_all[sl],  a2_all[sl],  a3_all[sl],  Du_all[sl],
            )
            dates_out.append(dates_col[end - 1])
            betas_out.append(beta)
            etas_out.append(eta)
            psis_out.append(psi)

        results[tenor] = pd.DataFrame({
            'date': dates_out,
            'beta': betas_out,
            'eta':  etas_out,
            'psi':  psis_out,
        })

    return results


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _plot_beta_term_structure(beta_df: pd.DataFrame, out_path: str) -> None:
    """Save a beta vs tenor figure with 95% HC3 confidence bands."""
    tenors = beta_df.index.to_numpy()
    betas  = beta_df['beta'].to_numpy()
    t_stats = beta_df['t_stat'].to_numpy()

    # SE = |beta / t_stat|; guard against t_stat == 0
    se = np.where(np.abs(t_stats) > 1e-10, np.abs(betas / t_stats), np.nan)
    true_betas = np.array([TRUE_PARAMS[t][0] for t in tenors])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.fill_between(tenors, betas - 1.96 * se, betas + 1.96 * se,
                    alpha=0.25, color='steelblue', label='95% CI')
    ax.plot(tenors, betas, 'o-', color='steelblue', lw=2, label='Estimated β')
    ax.plot(tenors, true_betas, 's--', color='firebrick', lw=1.5, label='True β')
    ax.axhline(1.0, color='grey', lw=0.8, ls=':', label='Sticky-strike (β=1)')
    ax.set_xlabel('Tenor (months)')
    ax.set_ylabel('β (SSR coefficient)')
    ax.set_title('Exp 1 – Scalar SSR β Term Structure')
    ax.set_xticks(tenors)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_hierarchy_heatmap(hier_df: pd.DataFrame, out_path: str) -> None:
    """Save a heatmap of HC3 t-statistics for (beta, eta, psi) across tenors."""
    metrics = ['t_beta', 't_eta', 't_psi']
    labels  = ['β', 'η', 'ψ']
    data = hier_df[metrics].to_numpy()
    tenors = hier_df.index.to_numpy()

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(data, aspect='auto', cmap='RdBu_r',
                   vmin=-max(10, np.nanmax(np.abs(data))),
                   vmax=max(10, np.nanmax(np.abs(data))))
    plt.colorbar(im, ax=ax, label='HC3 t-statistic')

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=13)
    ax.set_yticks(range(len(tenors)))
    ax.set_yticklabels([f'{t}M' for t in tenors])
    ax.set_title('Exp 1 – HC3 t-statistics: Transport Hierarchy')

    for i in range(len(tenors)):
        for j, col in enumerate(metrics):
            val = hier_df[col].iloc[i]
            stars = '***' if hier_df[col.replace('t_', 'p_')].iloc[i] < 0.01 else (
                    '**'  if hier_df[col.replace('t_', 'p_')].iloc[i] < 0.05 else '')
            ax.text(j, i, f'{val:.2f}{stars}', ha='center', va='center',
                    fontsize=8, color='white' if abs(val) > 5 else 'black')

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_rolling_coefficients(rolling_dict: dict, out_path: str) -> None:
    """Save a 3-panel rolling-estimates figure for selected tenors."""
    focus_tenors = [t for t in [1, 3, 6, 12] if t in rolling_dict]
    colors = ['steelblue', 'firebrick', 'seagreen', 'darkorange']
    coef_names  = ['beta', 'eta', 'psi']
    coef_labels = ['β (SSR)', 'η', 'ψ']

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=False)

    for ax_idx, (coef, ylabel) in enumerate(zip(coef_names, coef_labels)):
        ax = axes[ax_idx]
        for color, tenor in zip(colors, focus_tenors):
            rdf = rolling_dict[tenor]
            ax.plot(rdf['date'], rdf[coef], lw=1.2, color=color,
                    label=f'{tenor}M', alpha=0.85)
        if coef == 'beta':
            ax.axhline(1.0, color='grey', lw=0.7, ls=':', label='β=1')
        ax.set_ylabel(ylabel)
        if ax_idx == 0:
            ax.set_title('Exp 1 – Rolling Transport Coefficients (60-day window)')
            ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel('Date')
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run all Exp 1 sub-experiments, save results and plots."""
    os.makedirs(_RESULTS_DIR, exist_ok=True)

    print('Exp 1: Loading synthetic panel …')
    panels = generate_filtered_panel(n_days=1200, seed=42)
    for t in TENORS_MONTHS:
        print(f'  Tenor {t:2d}M  →  {len(panels[t]):4d} filtered pairs')

    # ---- 1a: Scalar SSR beta term structure ----
    print('\nExp 1a: Scalar SSR beta term structure …')
    beta_df = run_exp1_beta_term_structure(panels)
    print(beta_df[['beta', 't_stat', 'pval', 'r2']].round(4).to_string())

    # ---- 1b: Full hierarchy ----
    print('\nExp 1b: Full transport hierarchy (B=500 bootstrap) …')
    hier_df = run_exp1_hierarchy(panels, B=500)
    display_cols = ['beta', 'eta', 'psi', 'se_beta', 'se_eta', 'se_psi',
                    'r2_beta', 'r2_eta', 'r2_psi', 'wald_stat', 'wald_pval']
    print(hier_df[display_cols].round(4).to_string())

    # Append true-params comparison
    true_beta = [TRUE_PARAMS[t][0] for t in TENORS_MONTHS]
    true_eta  = [TRUE_PARAMS[t][1] for t in TENORS_MONTHS]
    true_psi  = [TRUE_PARAMS[t][2] for t in TENORS_MONTHS]
    print('\nTrue parameters:')
    print(pd.DataFrame({'true_beta': true_beta, 'true_eta': true_eta, 'true_psi': true_psi},
                       index=TENORS_MONTHS).round(4).to_string())

    # ---- 1c: Rolling estimates ----
    print('\nExp 1c: Rolling estimates (window=60) …')
    rolling_dict = run_exp1_rolling(panels, window=60)
    for t in [1, 3, 6, 12]:
        if t in rolling_dict:
            rdf = rolling_dict[t]
            print(f'  Tenor {t:2d}M: {len(rdf)} windows  '
                  f'beta_mean={rdf["beta"].mean():.4f}  '
                  f'eta_mean={rdf["eta"].mean():.4f}')

    # ---- Save CSV ----
    csv_path = os.path.join(_RESULTS_DIR, 'exp1_results.csv')
    hier_df.to_csv(csv_path)
    print(f'\nSaved {csv_path}')

    # ---- Plots ----
    p1 = os.path.join(_RESULTS_DIR, 'exp1_beta_term_structure.png')
    _plot_beta_term_structure(beta_df, p1)
    print(f'Saved {p1}')

    p2 = os.path.join(_RESULTS_DIR, 'exp1_hierarchy_table.png')
    _plot_hierarchy_heatmap(hier_df, p2)
    print(f'Saved {p2}')

    p3 = os.path.join(_RESULTS_DIR, 'exp1_rolling_coefficients.png')
    _plot_rolling_coefficients(rolling_dict, p3)
    print(f'Saved {p3}')

    print('\nExp 1 complete.')


if __name__ == '__main__':
    main()
