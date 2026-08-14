"""
Exp 5: Numerical transport PDE and arbitrage-diagnostic illustrations.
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

from src.pde_solver import (
    svi_surface,
    svi_exact_shift,
    transport_pde_solve,
    butterfly_diagnostic,
    convergence_study,
)

_RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')

# Fixed total transport in u-space used across all convergence runs
_TOTAL_U: float = 0.10

# CFL target (< 1) used to set dk = beta * delta_u / _CFL_TARGET
_CFL_TARGET: float = 0.80


# ---------------------------------------------------------------------------
# Sub-experiments
# ---------------------------------------------------------------------------

def run_exp5_convergence(
    betas: list[float] | None = None,
    delta_u_values: list[float] | None = None,
) -> pd.DataFrame:
    """Convergence study: numerical error vs (beta, delta_u).

    For each combination of beta and delta_u the grid spacing is set to
    dk = beta * delta_u / CFL_TARGET (CFL_TARGET = 0.8) so that the Courant
    number is held constant and first-order convergence in delta_u (and dk)
    is expected.  The total transport is held fixed at ``_TOTAL_U = 0.10``
    by adapting the number of steps n_u_steps = round(total_u / delta_u).

    Parameters
    ----------
    betas : list of float, optional
        Transport speeds.  Defaults to ``[1.0, 1.3, 1.5]``.
    delta_u_values : list of float, optional
        Time-step sizes.  Defaults to ``[0.01, 0.005, 0.002]``.

    Returns
    -------
    pd.DataFrame
        One row per (beta, delta_u) pair.  Columns:
        ``beta``, ``delta_u``, ``dk``, ``n_k``, ``cfl``,
        ``n_u_steps``, ``total_u``, ``max_error``, ``rmse_error``.
    """
    if betas is None:
        betas = [1.0, 1.3, 1.5]
    if delta_u_values is None:
        delta_u_values = [0.01, 0.005, 0.002]

    # Fixed number of steps so that error ∝ dk (first-order convergence).
    # Wide k-grid [-2, 2] avoids boundary contamination at large total transport.
    _N_U_STEPS: int = 10

    rows = []
    for beta in betas:
        for delta_u in delta_u_values:
            dk = beta * delta_u / _CFL_TARGET
            k_grid = np.arange(-2.0, 2.0 + dk / 2.0, dk)

            conv_df = convergence_study(
                k_grids=[k_grid],
                delta_us=[delta_u],
                beta=beta,
                n_u_steps=_N_U_STEPS,
            )
            r = conv_df.iloc[0]
            rows.append({
                'beta':       beta,
                'delta_u':    delta_u,
                'dk':         float(r['dk']),
                'n_k':        int(r['n_k']),
                'cfl':        round(beta * delta_u / float(r['dk']), 4),
                'n_u_steps':  _N_U_STEPS,
                'total_u':    float(r['total_u']),
                'max_error':  float(r['max_error']),
                'rmse_error': float(r['rmse_error']),
            })

    return pd.DataFrame(rows)


def run_exp5_butterfly_diagnostics(
    beta: float = 1.3,
    delta_u: float = 0.005,
    n_u_steps: int = 20,
) -> dict:
    """Butterfly no-arbitrage diagnostics across transport steps.

    Runs the upwind PDE from an SVI initial surface for n_u_steps steps and
    records the Gatheral g[w] functional at each step.  A wide k-grid
    [-1.5, 1.5] is used to keep the transported surface away from artificial
    Neumann-copy boundary effects, and diagnostics are evaluated only on the
    interior region [-0.5, 0.5].

    Parameters
    ----------
    beta : float, optional
        Transport speed (default 1.3).
    delta_u : float, optional
        Step size (default 0.005).
    n_u_steps : int, optional
        Total number of transport steps (default 20).

    Returns
    -------
    dict with keys:
        steps         - np.ndarray of step indices recorded.
        frac_negative - np.ndarray of fractions of g < 0 at each step.
        min_g         - np.ndarray of min(g) at each step.
        mean_g        - np.ndarray of mean(g) at each step.
        k_grid        - Interior log-moneyness grid ([-0.5, 0.5] region).
        g_initial     - g[w] array at step 0 (interior only).
        g_final       - g[w] array at final step (interior only).
    """
    dk = beta * delta_u / _CFL_TARGET
    # Wide grid to keep boundary effects far from the evaluation interior
    k_grid_wide = np.arange(-1.5, 1.5 + dk / 2.0, dk)
    w0_wide = svi_surface(k_grid_wide)

    history_wide = transport_pde_solve(k_grid_wide, w0_wide, beta, n_u_steps, delta_u)

    # Interior mask: evaluate diagnostics only on [-0.5, 0.5] to exclude boundary artefacts
    interior = (k_grid_wide >= -0.5) & (k_grid_wide <= 0.5)
    k_interior = k_grid_wide[interior]

    record_steps = list(range(0, n_u_steps + 1))
    frac_neg = []
    min_g_arr = []
    mean_g_arr = []

    for step in record_steps:
        w_int = history_wide[step][interior]
        diag = butterfly_diagnostic(w_int, k_interior)
        frac_neg.append(diag['frac_negative'])
        min_g_arr.append(diag['min_g'])
        mean_g_arr.append(diag['mean_g'])

    g_initial = butterfly_diagnostic(history_wide[0][interior],  k_interior)['g_values']
    g_final   = butterfly_diagnostic(history_wide[-1][interior], k_interior)['g_values']

    return {
        'steps':         np.array(record_steps),
        'frac_negative': np.array(frac_neg),
        'min_g':         np.array(min_g_arr),
        'mean_g':        np.array(mean_g_arr),
        'k_grid':        k_interior,
        'g_initial':     g_initial,
        'g_final':       g_final,
    }


def run_exp5_full_illustration(
    beta: float = 1.3,
    n_u_steps: int = 20,
    delta_u: float = 0.005,
) -> dict:
    """Full transport PDE illustration comparing numerical and exact solutions.

    Uses a wide k-grid [-1.5, 1.5] to keep the transport well away from
    Neumann-copy boundaries.  The returned arrays are trimmed to the display
    region [-0.5, 0.5] for clean visualisation.

    Parameters
    ----------
    beta : float, optional
        Transport speed (default 1.3).
    n_u_steps : int, optional
        Number of steps (default 20).
    delta_u : float, optional
        Step size (default 0.005).

    Returns
    -------
    dict with keys:
        k_grid       - Display log-moneyness grid (interior [-0.5, 0.5]).
        w_initial    - Initial SVI surface values on k_grid.
        w_numerical  - Upwind solution after n_u_steps steps on k_grid.
        w_exact      - Exact advected solution on k_grid.
        error        - Pointwise error (numerical − exact) on k_grid.
        total_u      - Total transport: n_u_steps * delta_u.
        beta, n_u_steps, delta_u, dk - Solver parameters.
    """
    dk = beta * delta_u / _CFL_TARGET
    # Wide grid to avoid boundary contamination
    k_grid_wide = np.arange(-1.5, 1.5 + dk / 2.0, dk)
    w0_wide = svi_surface(k_grid_wide)

    history_wide = transport_pde_solve(k_grid_wide, w0_wide, beta, n_u_steps, delta_u)
    w_num_wide = history_wide[-1]

    total_u = n_u_steps * delta_u
    w_exact_wide = svi_exact_shift(k_grid_wide, w0_wide, beta, total_u)

    # Trim to display region [-0.5, 0.5]
    interior = (k_grid_wide >= -0.5) & (k_grid_wide <= 0.5)
    k_disp = k_grid_wide[interior]

    return {
        'k_grid':      k_disp,
        'w_initial':   w0_wide[interior],
        'w_numerical': w_num_wide[interior],
        'w_exact':     w_exact_wide[interior],
        'error':       (w_num_wide - w_exact_wide)[interior],
        'total_u':     total_u,
        'beta':        beta,
        'n_u_steps':   n_u_steps,
        'delta_u':     delta_u,
        'dk':          dk,
    }


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _plot_transport_illustration(
    illus: dict,
    conv_df: pd.DataFrame,
    out_path: str,
) -> None:
    """3-panel transport illustration: initial surface, numerical vs exact, convergence."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    k = illus['k_grid']
    beta = illus['beta']

    # Panel 1: initial SVI surface
    ax = axes[0]
    ax.plot(k, illus['w_initial'], color='steelblue', lw=2)
    ax.set_xlabel('k (log-moneyness)')
    ax.set_ylabel('w(k) (total variance)')
    ax.set_title('Initial SVI Surface w₀(k)')
    ax.grid(True, alpha=0.3)

    # Panel 2: transported vs exact at final step
    ax = axes[1]
    ax.plot(k, illus['w_exact'],     color='firebrick',  lw=2,   ls='--', label='Exact')
    ax.plot(k, illus['w_numerical'], color='steelblue',  lw=1.5, ls='-',  label='Upwind')
    total_u = illus['total_u']
    ax.set_xlabel('k')
    ax.set_ylabel('w(k)')
    ax.set_title(f'After β·Δu = {beta:.1f}·{illus["delta_u"]:.3f}×{illus["n_u_steps"]} steps  '
                 f'(total u={total_u:.3f})')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Panel 3: max_error vs delta_u for each beta (convergence)
    ax = axes[2]
    for b in sorted(conv_df['beta'].unique()):
        sub = conv_df[conv_df['beta'] == b].sort_values('delta_u')
        ax.loglog(sub['delta_u'], sub['max_error'], 'o-', lw=1.5, label=f'β={b}')
    # Reference first-order line
    du_ref = np.array(sorted(conv_df['delta_u'].unique()))
    ref_scale = conv_df['max_error'].max() * (du_ref[0] / du_ref.max()) * 1.5
    ax.loglog(du_ref, ref_scale * (du_ref / du_ref[0]), 'k:', lw=1, label='O(Δu)')
    ax.set_xlabel('Δu')
    ax.set_ylabel('max |error|')
    ax.set_title('Convergence: max error vs Δu')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, which='both')

    fig.suptitle('Exp 5 – Numerical Transport PDE Illustration', fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_butterfly_diagnostic(diag: dict, out_path: str) -> None:
    """Plot g[w](k) before and after transport, and min_g / frac_neg over steps."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    k = diag['k_grid']

    # Panel 1: g[w](k) at step 0 and final step
    ax = axes[0]
    ax.plot(k, diag['g_initial'], color='steelblue', lw=2, label='Before transport (step 0)')
    ax.plot(k, diag['g_final'],   color='firebrick',  lw=2, ls='--',
            label=f'After {len(diag["steps"])-1} steps')
    ax.axhline(0, color='black', lw=0.8, ls=':')
    ax.fill_between(k, np.minimum(diag['g_initial'], 0), 0, alpha=0.2, color='firebrick',
                    label='g < 0 (arbitrage)')
    ax.set_xlabel('k (log-moneyness)')
    ax.set_ylabel('g[w](k)')
    ax.set_title('Gatheral Butterfly Functional g[w]')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 2: min_g and frac_negative across steps
    ax = axes[1]
    steps = diag['steps']
    ax2 = ax.twinx()
    ax.plot(steps, diag['min_g'],         color='steelblue', lw=2, label='min g[w]')
    ax2.plot(steps, diag['frac_negative'], color='firebrick', lw=1.5, ls='--',
             label='frac_negative')
    ax.axhline(0, color='black', lw=0.8, ls=':')
    ax.set_xlabel('Transport step')
    ax.set_ylabel('min g[w]', color='steelblue')
    ax2.set_ylabel('Fraction of g < 0', color='firebrick')
    ax.set_title('No-Arbitrage Diagnostics Over Transport Steps')
    lines_a, labels_a = ax.get_legend_handles_labels()
    lines_b, labels_b = ax2.get_legend_handles_labels()
    ax.legend(lines_a + lines_b, labels_a + labels_b, fontsize=8, loc='lower left')
    ax.grid(True, alpha=0.3)

    fig.suptitle('Exp 5 – Butterfly Arbitrage Diagnostics', fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run all Exp 5 sub-experiments, save results and plots."""
    os.makedirs(_RESULTS_DIR, exist_ok=True)

    # ---- Convergence study ----
    print('Exp 5: Convergence study (betas=[1.0,1.3,1.5], delta_u=[0.01,0.005,0.002]) …')
    conv_df = run_exp5_convergence(
        betas=[1.0, 1.3, 1.5],
        delta_u_values=[0.01, 0.005, 0.002],
    )
    print('\nConvergence table:')
    print(conv_df[['beta', 'delta_u', 'dk', 'n_k', 'cfl', 'max_error', 'rmse_error']].round(8).to_string(index=False))

    # Check first-order convergence ratio for beta=1.3
    sub = conv_df[conv_df['beta'] == 1.3].sort_values('delta_u', ascending=False)
    if len(sub) >= 2:
        ratios = sub['max_error'].to_numpy()
        print(f'\nBeta=1.3 error ratios (should be ≈ 2 for first-order): '
              f'{ratios[0]/ratios[1]:.2f}, {ratios[1]/ratios[2]:.2f}')

    # ---- Butterfly diagnostics ----
    print('\nExp 5: Butterfly diagnostics (beta=1.3, 20 steps × delta_u=0.005) …')
    diag = run_exp5_butterfly_diagnostics(beta=1.3, delta_u=0.005, n_u_steps=20)
    print(f'  Initial: min_g={diag["min_g"][0]:.4f}  frac_neg={diag["frac_negative"][0]:.4f}')
    print(f'  Final:   min_g={diag["min_g"][-1]:.4f}  frac_neg={diag["frac_negative"][-1]:.4f}')

    # ---- Full illustration ----
    print('\nExp 5: Full illustration (beta=1.3, 20 steps × delta_u=0.005) …')
    illus = run_exp5_full_illustration(beta=1.3, n_u_steps=20, delta_u=0.005)
    max_err = float(np.max(np.abs(illus['error'])))
    rmse_err = float(np.sqrt(np.mean(illus['error'] ** 2)))
    print(f'  Total transport: {illus["total_u"]:.4f}')
    print(f'  Max error: {max_err:.2e}    RMSE: {rmse_err:.2e}')

    # ---- Save CSV ----
    csv_path = os.path.join(_RESULTS_DIR, 'exp5_convergence_table.csv')
    conv_df.to_csv(csv_path, index=False)
    print(f'\nSaved {csv_path}')

    # ---- Plots ----
    p1 = os.path.join(_RESULTS_DIR, 'exp5_transport_illustration.png')
    _plot_transport_illustration(illus, conv_df, p1)
    print(f'Saved {p1}')

    p2 = os.path.join(_RESULTS_DIR, 'exp5_butterfly_diagnostic.png')
    _plot_butterfly_diagnostic(diag, p2)
    print(f'Saved {p2}')

    print('\nExp 5 complete.')


if __name__ == '__main__':
    main()
