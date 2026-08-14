"""
Exp 3: Out-of-sample blocked time-series cross-validation of transport models.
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

from data.synthetic import generate_filtered_panel, TENORS_MONTHS
from src.cv_models import blocked_cv

_RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')

# K/F moneyness and corresponding log-moneyness grid
_MONEYNESS_GRID: list[float] = [
    0.85, 0.90, 0.925, 0.95, 0.975, 1.00,
    1.025, 1.05, 1.075, 1.10, 1.15,
]
_K_LOG_GRID: np.ndarray = np.log(np.array(_MONEYNESS_GRID))

# Display names for the four CV models
_MODEL_LABELS: dict[str, str] = {
    'rw':             'Random Walk',
    'ssr_only':       'SSR-only (β)',
    'ssr_skew':       'SSR+Skew (β,η)',
    'full_transport': 'Full (β,η,ψ)',
}


# ---------------------------------------------------------------------------
# Panel preparation
# ---------------------------------------------------------------------------

def _prepare_cv_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Convert a filtered-pair panel to the format expected by blocked_cv.

    Renames the lagged-jet columns from ``*_t`` to ``*`` (a1, a2, a3) and
    appends ``w_{k}`` columns (with zero values) so that ``blocked_cv`` can
    extract the log-moneyness grid for smile-RMSE computation.

    Parameters
    ----------
    df : pd.DataFrame
        Filtered pair panel for a single tenor.

    Returns
    -------
    pd.DataFrame
        Columns: Da0, Da1, Da2, a1, a2, a3, Du, w_{k_j} for 11 k-values.
    """
    cv_df = pd.DataFrame({
        'Da0': df['Da0'].to_numpy(dtype=float),
        'Da1': df['Da1'].to_numpy(dtype=float),
        'Da2': df['Da2'].to_numpy(dtype=float),
        'a1':  df['a1_t'].to_numpy(dtype=float),
        'a2':  df['a2_t'].to_numpy(dtype=float),
        'a3':  df['a3_t'].to_numpy(dtype=float),
        'Du':  df['Du'].to_numpy(dtype=float),
    })
    # Add k-grid columns; values are unused — only names matter for k_grid extraction
    for k in _K_LOG_GRID:
        cv_df[f'w_{k:.6f}'] = 0.0
    return cv_df


# ---------------------------------------------------------------------------
# CV runner
# ---------------------------------------------------------------------------

def run_exp3_blocked_cv(
    panels: dict,
    tenors_focus: list[int] | None = None,
    n_folds: int = 5,
) -> dict:
    """Run n-fold blocked time-series CV for each focus tenor.

    Parameters
    ----------
    panels : dict[int, pd.DataFrame]
        Filtered pair panels from ``generate_filtered_panel``.
    tenors_focus : list of int, optional
        Subset of tenors to evaluate.  Defaults to ``[1, 3, 6, 12]``.
    n_folds : int, optional
        Number of contiguous CV folds (default 5).

    Returns
    -------
    dict[int, dict]
        Maps tenor to the output of :func:`src.cv_models.blocked_cv`.
        Each value has keys ``per_fold`` and ``avg``.
    """
    if tenors_focus is None:
        tenors_focus = [1, 3, 6, 12]

    cv_results: dict[int, dict] = {}
    for tenor in tenors_focus:
        df = panels[tenor]
        cv_df = _prepare_cv_panel(df)
        cv_results[tenor] = blocked_cv(cv_df, n_folds=n_folds)

    return cv_results


# ---------------------------------------------------------------------------
# Result formatting
# ---------------------------------------------------------------------------

def format_cv_table(cv_results: dict) -> pd.DataFrame:
    """Assemble CV results into a comparison table.

    For each (tenor, model) pair reports RMSE for Da0, Da1, Da2, and the
    smile-level RMSE, plus the percentage improvement over the random-walk
    baseline for Da0 and smile RMSE.

    Parameters
    ----------
    cv_results : dict[int, dict]
        Output of :func:`run_exp3_blocked_cv`.

    Returns
    -------
    pd.DataFrame
        MultiIndex (tenor, model).  Numeric columns:
        ``rmse_Da0``, ``rmse_Da1``, ``rmse_Da2``, ``smile_rmse``,
        ``pct_imp_Da0``, ``pct_imp_smile``.
    """
    rows = []
    for tenor, cv_res in cv_results.items():
        avg = cv_res['avg']
        rw_da0   = avg['rw']['rmse_Da0']
        rw_smile = avg['rw']['rmse_smile']

        for model in ['rw', 'ssr_only', 'ssr_skew', 'full_transport']:
            m = avg[model]
            pct_da0   = (rw_da0   - m['rmse_Da0'])   / rw_da0   * 100 if rw_da0   > 0 else float('nan')
            pct_smile = (rw_smile - m['rmse_smile']) / rw_smile * 100 if rw_smile > 0 else float('nan')
            rows.append({
                'tenor':        tenor,
                'model':        model,
                'rmse_Da0':     m['rmse_Da0'],
                'rmse_Da1':     m['rmse_Da1'],
                'rmse_Da2':     m['rmse_Da2'],
                'smile_rmse':   m['rmse_smile'],
                'pct_imp_Da0':  pct_da0,
                'pct_imp_smile': pct_smile,
            })

    df = pd.DataFrame(rows)
    df.set_index(['tenor', 'model'], inplace=True)
    return df


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _plot_rmse_comparison(cv_results: dict, out_path: str) -> None:
    """Save a grouped bar chart of model RMSEs for each focus tenor."""
    tenors = sorted(cv_results.keys())
    models = ['rw', 'ssr_only', 'ssr_skew', 'full_transport']
    colors = ['#9e9e9e', '#2196f3', '#ff9800', '#4caf50']

    fig, axes = plt.subplots(2, len(tenors), figsize=(14, 7), sharey='row')
    if len(tenors) == 1:
        axes = axes.reshape(2, 1)

    metric_pairs = [('rmse_Da0', 'RMSE(ΔaTM level, Da0)'),
                    ('rmse_smile', 'Smile RMSE')]

    for row_i, (metric, ylabel) in enumerate(metric_pairs):
        for col_i, tenor in enumerate(tenors):
            ax = axes[row_i, col_i]
            avg = cv_results[tenor]['avg']
            vals = [avg[m][metric] for m in models]
            x = np.arange(len(models))
            bars = ax.bar(x, vals, color=colors, edgecolor='white', width=0.7)
            ax.set_xticks(x)
            ax.set_xticklabels([_MODEL_LABELS[m] for m in models],
                               rotation=30, ha='right', fontsize=8)
            if col_i == 0:
                ax.set_ylabel(ylabel, fontsize=9)
            ax.set_title(f'{tenor}M', fontsize=10)
            ax.grid(True, axis='y', alpha=0.3)
            # Annotate bars
            for bar, val in zip(bars, vals):
                if np.isfinite(val):
                    ax.text(bar.get_x() + bar.get_width() / 2,
                            bar.get_height() * 1.02,
                            f'{val:.4f}', ha='center', va='bottom', fontsize=7)

    fig.suptitle('Exp 3 – Out-of-Sample RMSE by Model', fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run Exp 3 cross-validation, save results and plots."""
    os.makedirs(_RESULTS_DIR, exist_ok=True)

    print('Exp 3: Loading synthetic panel …')
    panels = generate_filtered_panel(n_days=1200, seed=42)

    print('Exp 3: Running 5-fold blocked CV for tenors [1, 3, 6, 12] …')
    cv_results = run_exp3_blocked_cv(panels, tenors_focus=[1, 3, 6, 12], n_folds=5)

    print('\nExp 3: CV averages:')
    table = format_cv_table(cv_results)
    print(table.round(6).to_string())

    # ---- Save CSV ----
    csv_path = os.path.join(_RESULTS_DIR, 'exp3_cv_results.csv')
    table.to_csv(csv_path)
    print(f'\nSaved {csv_path}')

    # ---- Print % improvement of full transport vs RW ----
    print('\nPercentage improvement of full transport over random walk:')
    for tenor in sorted(cv_results.keys()):
        if (tenor, 'full_transport') in table.index:
            row = table.loc[(tenor, 'full_transport')]
            print(f'  {tenor:2d}M  Da0: {row["pct_imp_Da0"]:+.1f}%  '
                  f'Smile: {row["pct_imp_smile"]:+.1f}%')

    # ---- Plot ----
    p1 = os.path.join(_RESULTS_DIR, 'exp3_rmse_comparison.png')
    _plot_rmse_comparison(cv_results, p1)
    print(f'Saved {p1}')

    print('\nExp 3 complete.')


if __name__ == '__main__':
    main()
