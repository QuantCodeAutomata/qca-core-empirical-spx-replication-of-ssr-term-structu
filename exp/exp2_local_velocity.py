"""
Exp 2: Local moneyness-dependent transport velocity estimation and strike-constancy tests.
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
from src.cubic_fit import fit_local_jet
from src.local_transport import estimate_local_velocity, smooth_trend_wald
from src.bootstrap import moving_block_bootstrap_cov

_RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Seven expansion centres in log-moneyness.
K0_CENTERS: np.ndarray = np.array([-0.10, -0.075, -0.05, -0.025, 0.0, 0.025, 0.05])

#: K/F moneyness grid (11 points) matching the synthetic panel.
_MONEYNESS_GRID: list[float] = [
    0.85, 0.90, 0.925, 0.95, 0.975, 1.00,
    1.025, 1.05, 1.075, 1.10, 1.15,
]

#: Log-moneyness grid (11 points).
_K_LOG_GRID: np.ndarray = np.log(np.array(_MONEYNESS_GRID))

#: Column-name stems for the 11 smile points.
_M_LABELS: list[str] = [f'{int(round(m * 1000)):04d}' for m in _MONEYNESS_GRID]

#: Filtered-panel w_XXXX_t and w_XXXX_t1 column names.
_W_T_COLS:  list[str] = [f'w_{lbl}_t'  for lbl in _M_LABELS]
_W_T1_COLS: list[str] = [f'w_{lbl}_t1' for lbl in _M_LABELS]


# ---------------------------------------------------------------------------
# Local-jet panel construction
# ---------------------------------------------------------------------------

def build_local_jet_panel(panels: dict, k0_centers: np.ndarray) -> dict:
    """Fit recentered cubic jets at each expansion centre for every tenor.

    For each tenor and each centre k0, the 11-point smile on both the t and
    t+1 sides of every filtered pair is fitted with a local cubic jet using
    :func:`src.cubic_fit.fit_local_jet`, and the increments Db0, Db1, Db2
    are computed.

    Parameters
    ----------
    panels : dict[int, pd.DataFrame]
        Filtered pair panels from ``generate_filtered_panel``.
    k0_centers : np.ndarray, shape (K,)
        Log-moneyness expansion centres.

    Returns
    -------
    dict[int, dict[int, pd.DataFrame]]
        ``result[tenor][k0_idx]`` is a DataFrame with columns:
        ``date``, ``Du``, ``b0_t``, ``b1_t``, ``b2_t``, ``b3_t``,
        ``b0_t1``, ``b1_t1``, ``b2_t1``, ``b3_t1``,
        ``Db0``, ``Db1``, ``Db2``.
        Rows where either smile fit failed (R² < 0) are dropped.
    """
    result: dict[int, dict[int, pd.DataFrame]] = {}

    for tenor, df in panels.items():
        result[tenor] = {}

        df_r = df.reset_index(drop=True)
        n_rows = len(df_r)
        W_t  = df_r[_W_T_COLS].to_numpy(dtype=float)   # (T, 11)
        W_t1 = df_r[_W_T1_COLS].to_numpy(dtype=float)  # (T, 11)
        Du_arr = df_r['Du'].to_numpy(dtype=float)
        dates  = df_r['date_t'].values

        for k0_idx, k0 in enumerate(k0_centers):
            b_t  = np.full((n_rows, 4), np.nan)   # [b0,b1,b2,b3] at t
            b_t1 = np.full((n_rows, 4), np.nan)   # [b0,b1,b2,b3] at t+1

            for i in range(n_rows):
                jet_t,  _ = fit_local_jet(_K_LOG_GRID, W_t[i],  k0, min_r2=0.0)
                jet_t1, _ = fit_local_jet(_K_LOG_GRID, W_t1[i], k0, min_r2=0.0)
                if jet_t  is not None:
                    b_t[i]  = jet_t
                if jet_t1 is not None:
                    b_t1[i] = jet_t1

            valid = ~(np.any(np.isnan(b_t), axis=1) | np.any(np.isnan(b_t1), axis=1))

            local_df = pd.DataFrame({
                'date':  dates[valid],
                'Du':    Du_arr[valid],
                'b0_t':  b_t[valid, 0],
                'b1_t':  b_t[valid, 1],
                'b2_t':  b_t[valid, 2],
                'b3_t':  b_t[valid, 3],
                'b0_t1': b_t1[valid, 0],
                'b1_t1': b_t1[valid, 1],
                'b2_t1': b_t1[valid, 2],
                'b3_t1': b_t1[valid, 3],
                'Db0':   b_t1[valid, 0] - b_t[valid, 0],
                'Db1':   b_t1[valid, 1] - b_t[valid, 1],
                'Db2':   b_t1[valid, 2] - b_t[valid, 2],
            }).reset_index(drop=True)

            result[tenor][k0_idx] = local_df

    return result


# ---------------------------------------------------------------------------
# Local velocity profiles
# ---------------------------------------------------------------------------

def run_exp2_local_profiles(local_panels: dict) -> dict:
    """Estimate local transport velocity v0(k0) at each of 7 centres per tenor.

    Fits ``Db0 = v0 * b1_t * Du + eps`` via no-intercept OLS with HC3 errors
    (delegating to :func:`src.local_transport.estimate_local_velocity`).

    Parameters
    ----------
    local_panels : dict[int, dict[int, pd.DataFrame]]
        Output of :func:`build_local_jet_panel`.

    Returns
    -------
    dict[int, pd.DataFrame]
        Maps tenor to a DataFrame with columns:
        ``k0``, ``v0``, ``t_stat``, ``pval``, ``r2``.
    """
    profiles: dict[int, pd.DataFrame] = {}

    for tenor, k0_dict in local_panels.items():
        rows = []
        for k0_idx, k0 in enumerate(K0_CENTERS):
            ldf = k0_dict[k0_idx]
            result = estimate_local_velocity(
                ldf['Db0'].to_numpy(dtype=float),
                ldf['b1_t'].to_numpy(dtype=float),
                ldf['Du'].to_numpy(dtype=float),
            )
            rows.append({
                'k0':    k0,
                'v0':    result['v0'],
                't_stat': result['t_stat'],
                'pval':  result['pval'],
                'r2':    result['r2'],
            })
        profiles[tenor] = pd.DataFrame(rows)

    return profiles


# ---------------------------------------------------------------------------
# Strike-constancy tests
# ---------------------------------------------------------------------------

def run_exp2_constancy_tests(
    local_panels: dict,
    local_profiles: dict,
    block_lengths: list[int] | None = None,
    B: int = 500,
) -> pd.DataFrame:
    """Smooth-trend Wald test for strike-constancy of the velocity profile.

    For each tenor the joint covariance of the 7 v0 estimates is obtained
    via moving-block bootstrap of the OLS influence functions, then the
    smooth-trend Wald test (H0: v0 constant across k0) is applied.  The
    test is repeated for each block length in *block_lengths*.

    Parameters
    ----------
    local_panels : dict[int, dict[int, pd.DataFrame]]
    local_profiles : dict[int, pd.DataFrame]
    block_lengths : list of int, optional
        Block lengths for the MBB covariance estimator.
        Defaults to [5, 10, 21].
    B : int, optional
        Number of MBB replicates (default 500).

    Returns
    -------
    pd.DataFrame
        One row per tenor.  Columns: ``n_obs``,
        ``wald_stat_bl{L}``, ``wald_pval_bl{L}``, ``cond_number_bl{L}``
        for each block length L in *block_lengths*.
    """
    if block_lengths is None:
        block_lengths = [5, 10, 21]

    rows = []
    for tenor in TENORS_MONTHS:
        profile_df = local_profiles[tenor]
        v0_vec = profile_df['v0'].to_numpy(dtype=float)

        # Build influence-function matrix: shape (T_common, 7)
        # IF_{jt} = x_{jt} * eps_{jt} / Q_j
        # where x_{jt} = b1_t[j] * Du[j], Q_j = sum(x_j^2)
        # Use the k0_idx=3 (k0=−0.025, closest to ATM) for reference T
        ref_df = local_panels[tenor][3]
        T = len(ref_df)

        IF_matrix = np.full((T, len(K0_CENTERS)), np.nan)
        for k0_idx in range(len(K0_CENTERS)):
            ldf = local_panels[tenor][k0_idx]
            if len(ldf) < T:
                # Align to shortest panel by truncation (should not happen for synthetic data)
                T_used = min(T, len(ldf))
                Db0 = ldf['Db0'].to_numpy(dtype=float)[:T_used]
                x   = (ldf['b1_t'] * ldf['Du']).to_numpy(dtype=float)[:T_used]
                t_fill = T_used
            else:
                Db0 = ldf['Db0'].to_numpy(dtype=float)[:T]
                x   = (ldf['b1_t'] * ldf['Du']).to_numpy(dtype=float)[:T]
                t_fill = T
            Q = float(np.dot(x, x))
            if Q == 0.0:
                continue
            v0_j  = float(np.dot(x, Db0)) / Q
            eps_j = Db0 - v0_j * x
            IF_matrix[:t_fill, k0_idx] = x * eps_j / Q

        # Drop rows with NaN (alignment gaps)
        mask = ~np.any(np.isnan(IF_matrix), axis=1)
        IF_clean = IF_matrix[mask]
        T_eff = len(IF_clean)

        row: dict = {'tenor': tenor, 'n_obs': T_eff}
        for bl in block_lengths:
            LRCV = moving_block_bootstrap_cov(IF_clean, block_length=bl, B=B, seed=42)
            # Project LRCV to the nearest PSD matrix via eigenvalue clamping:
            # the bootstrap estimate can have tiny negative eigenvalues from
            # floating-point accumulation, causing condition numbers ~10^17.
            # Clamping eigenvalues to max_lambda * 1e-6 caps condition at 10^6.
            eigvals, eigvecs = np.linalg.eigh(LRCV)
            eigvals_clamped = np.maximum(eigvals, eigvals.max() * 1e-6)
            LRCV_psd = eigvecs @ np.diag(eigvals_clamped) @ eigvecs.T
            # Sigma_hat = T * LRCV_psd (empirically verified: T * LRCV ≈ Cov(v0_hat))
            # The MBB returns the long-run variance of the IF sequence; multiplying
            # by T converts this to the variance of the sum = Cov(v0_hat).
            Sigma_hat = T_eff * LRCV_psd
            wald_s, wald_p, cond_n = smooth_trend_wald(v0_vec, K0_CENTERS, Sigma_hat)
            row[f'wald_stat_bl{bl}']   = wald_s
            row[f'wald_pval_bl{bl}']   = wald_p
            row[f'cond_number_bl{bl}'] = cond_n

        rows.append(row)

    return pd.DataFrame(rows).set_index('tenor')


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _plot_velocity_profiles(local_profiles: dict, out_path: str) -> None:
    """Save one subplot per tenor showing v0 vs k0 with true-beta reference."""
    n_tenors = len(TENORS_MONTHS)
    ncols = 4
    nrows = int(np.ceil(n_tenors / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.5 * nrows), sharey=False)
    axes_flat = axes.flatten() if hasattr(axes, 'flatten') else [axes]

    for ax_i, tenor in enumerate(TENORS_MONTHS):
        ax = axes_flat[ax_i]
        pf = local_profiles[tenor]
        k0_vals = pf['k0'].to_numpy()
        v0_vals = pf['v0'].to_numpy()
        t_stats = pf['t_stat'].to_numpy()

        # SE = |v0 / t_stat| when t_stat != 0
        se = np.where(np.abs(t_stats) > 1e-10, np.abs(v0_vals / t_stats), np.nan)
        true_beta = TRUE_PARAMS[tenor][0]

        ax.fill_between(k0_vals, v0_vals - 1.96 * se, v0_vals + 1.96 * se,
                        alpha=0.2, color='steelblue')
        ax.plot(k0_vals, v0_vals, 'o-', color='steelblue', lw=1.5, ms=5)
        ax.axhline(true_beta, color='firebrick', ls='--', lw=1.2,
                   label=f'True β={true_beta:.3f}')
        ax.set_title(f'{tenor}M', fontsize=10)
        ax.set_xlabel('k₀', fontsize=8)
        ax.set_ylabel('v₀(k₀)', fontsize=8)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    # Hide unused axes
    for ax_i in range(n_tenors, len(axes_flat)):
        axes_flat[ax_i].set_visible(False)

    fig.suptitle('Exp 2 – Local Transport Velocity Profiles v₀(k₀)', fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run all Exp 2 sub-experiments, save results and plots."""
    os.makedirs(_RESULTS_DIR, exist_ok=True)

    print('Exp 2: Loading synthetic panel …')
    panels = generate_filtered_panel(n_days=1200, seed=42)

    print('Exp 2: Building local-jet panels (7 centres × 7 tenors) …')
    local_panels = build_local_jet_panel(panels, K0_CENTERS)
    for tenor in TENORS_MONTHS:
        n = len(local_panels[tenor][3])  # k0=−0.025 reference
        print(f'  Tenor {tenor:2d}M  →  {n} obs per centre')

    print('\nExp 2: Estimating local velocity profiles …')
    local_profiles = run_exp2_local_profiles(local_panels)
    for tenor in TENORS_MONTHS:
        pf = local_profiles[tenor]
        print(f'  Tenor {tenor:2d}M  v0 range: '
              f'[{pf["v0"].min():.4f}, {pf["v0"].max():.4f}]  '
              f'(true β={TRUE_PARAMS[tenor][0]:.4f})')

    print('\nExp 2: Constancy tests (B=500, block_lengths=[5,10,21]) …')
    constancy_df = run_exp2_constancy_tests(
        local_panels, local_profiles, block_lengths=[5, 10, 21], B=500,
    )
    print(constancy_df.round(4).to_string())

    # ---- Save CSV ----
    csv_path = os.path.join(_RESULTS_DIR, 'exp2_constancy_tests.csv')
    constancy_df.to_csv(csv_path)
    print(f'\nSaved {csv_path}')

    # ---- Plot velocity profiles ----
    p1 = os.path.join(_RESULTS_DIR, 'exp2_velocity_profiles.png')
    _plot_velocity_profiles(local_profiles, p1)
    print(f'Saved {p1}')

    print('\nExp 2 complete.')


if __name__ == '__main__':
    main()
