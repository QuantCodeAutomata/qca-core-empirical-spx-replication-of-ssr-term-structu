# AGENTS.md — Project Knowledge

## Project Overview
SPX implied-volatility surface transport replication using the SSR
(Spot-Smile Relationship) framework.  Seven tenors (1–24 months),
11 moneyness levels (K/F from 0.85 to 1.15), ATM-jet representation.

## Key Design Decisions

### ATM Jet Convention
- w(k) ≈ a0 + a1·k + (a2/2)·k² + (a3/6)·k³   (Taylor, NOT (1/2!)a2k² = a2k²)
- a0=w(0), a1=w'(0), a2=w''(0), a3=w'''(0)
- a3 is approximated as −(a2/2)·0.5 = −a2/4 everywhere in the transport

### Column Naming for w_k
- Raw panel: `w_0850`, `w_0900`, `w_0925`, …, `w_1150`  (format: `f"w_{int(round(m*1000)):04d}"`)
- Filtered pairs: `w_0850_t`, `w_0850_t1`, etc.

### SVI Parameters (calibrate_svi_for_tenor)
- m=0 (symmetric), rho=−0.70, sigma=0.20+0.10·T, b=0.5·atm_var/sigma
- ATM vol default: 0.18·√T  (18% flat implied vol)
- Initial a3 from SVI=0 (since m=0), overridden immediately to −a2/4

### Noise Sigmas in Transport Law
- sig0=0.002 (a0 noise), sig1=0.005 (a1 noise), sig2=0.020 (a2 noise)

### Filtering Criteria (generate_filtered_panel)
- |Δu| ≥ 0.001 (exclude near-zero spot moves)
- Cubic fit R² ≥ 0.95 on BOTH the t and t+1 smile vectors

### Log-forward Path
- All tenors share the same Du path: N(0, 0.01²) daily increments
- Noise for each tenor's jet evolution drawn independently

## File Map
| File | Purpose |
|------|---------|
| `data/loader.py` | Live SPX data via `from massive import RESTClient`; requires `MASSIVE_API_KEY` env var |
| `data/synthetic.py` | Synthetic panel generation; no external dependencies beyond numpy/pandas |
| `data/__init__.py` | Package marker with module docstring |
| `src/__init__.py` | Package docstring only (no star imports) |
| `src/cubic_fit.py` | Cubic fitting + raw↔jet conversion + smile reconstruction |
| `src/transport.py` | No-intercept OLS transport hierarchy (β, η, ψ) with HC3; `_ols_no_intercept` helper |
| `src/bootstrap.py` | Pairs bootstrap + moving-block bootstrap long-run covariance |
| `src/local_transport.py` | Local velocity (v0,v1,v2) + smooth-trend Wald test + IVW constant |
| `src/cv_models.py` | Four forecast models (RW, SSR-only, SSR-skew, full) + blocked CV |
| `src/pde_solver.py` | Upwind PDE solver, SVI surface, butterfly g[w] diagnostic, convergence study |

## src Module Conventions

### Polynomial / jet
- `np.polyfit` returns **descending** order → always `[::-1]` to get `[c0,c1,c2,c3]`.
- Raw→jet: `[c0, c1, 2*c2, 6*c3]`; jet→raw: `[a0, a1, a2/2, a3/6]`.
- Reconstruction: `w(k) = a0 + a1*k + (a2/2)*k² + (a3/6)*k³`.

### Transport hierarchy (src/transport.py)
```
Step 1: Da0 = β  * a1*Du + ε0
Step 2: Da1 − β  * a2*Du = η  * a1*Du + ε1
Step 3: Da2 − β  * a3*Du − 2η * a2*Du = ψ * a1*Du + ε2
```
All steps: no-intercept OLS, HC3 (`sm.OLS(...).fit(cov_type='HC3')`).

### PDE convention (src/pde_solver.py)
- Equation: `∂w/∂u + β ∂w/∂k = 0`; exact solution `w(k, u+Δu) = w₀(k + β Δu)`.
- Upwind (β > 0): `w_new[i] = w[i] − β*(Δu/Δk)*(w[i] − w[i-1])`.
- CFL enforced: raises `ValueError` if `|β|*|Δu|/Δk > 1`.
- Boundary: zero-flux Neumann (copy boundary node).

### CV smile RMSE
`Dw(k) = Da0 + Da1*k + 0.5*Da2*k²`; RMSE averaged over all (t, k_j).  
`blocked_cv` reads k_grid from columns named `w_{float}` in the panel DataFrame.

## TRUE_PARAMS (β, η, ψ) per tenor
1m:(1.4375,1.9308,61.632), 2m:(1.3757,1.2766,49.284), 3m:(1.3357,0.9008,37.260),
6m:(1.2291,0.3168,17.547), 9m:(1.1590,−0.0309,8.861), 12m:(1.1145,−0.1554,3.915),
24m:(1.0114,−0.3623,0.207)

## Python Version
Uses Python 3.10+ union type syntax (`float | None`, `dict[int, ...]`).

## Testing
Run `python -m pytest tests/ -v` from the project root (37 tests, all pass).
`data/synthetic.py` can be smoke-tested without any API key.
`data/loader.py` requires a live `MASSIVE_API_KEY` and the `massive` package.

### Import pattern for tests
`src/` is a package (`src/__init__.py` exists).  `bootstrap.py` and `cv_models.py`
use **relative imports** (`from .transport import ...`), so tests must import them as
part of the package, NOT as flat modules:
```python
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))  # parent of src/
from src.bootstrap import pairs_bootstrap_transport
from src.cv_models import blocked_cv
```

### Exact function signatures (critical for tests)

**cubic_fit.py**
- `fit_cubic(k, w)` → `(c_array, r2)` — coefficients in ascending order [c0,c1,c2,c3]
- `fit_atm_jet(k, w, min_r2=0.95)` → `(jet_or_None, r2)` — returns tuple
- `fit_local_jet(k, w, k0=0.0, min_r2=0.95)` → `(jet_or_None, r2)` — NOT `fit_local_jet_at`
- `compute_r2(y_true, y_pred)` → `float` — NOT `r_squared`
- `reconstruct_smile(a, k_grid)` → `np.ndarray`
- No `MONEYNESS_GRID` constant; define locally as `np.linspace(-0.20, 0.20, 11)`

**transport.py**
- `_ols_no_intercept(y, x)` → `dict` with keys: `coef`, `t_stat`, `pval`, `r2`, `resid`
  (argument order is `y` first, `x` second)
- `estimate_beta_ols(Da0, a1, Du)` → `(beta, t_stat, p_value, r2)` — takes 3 arrays
- `estimate_transport_hierarchy(Da0, Da1, Da2, a1, a2, a3, Du)` → `(estimates, residuals)`
  where `estimates` = `{'beta': {'coef':…,'t_stat':…,'pval':…,'r2':…}, 'eta': {…}, 'psi': {…}}`
  and `residuals` = `{'eps0':…, 'eps1':…, 'eps2':…}`
- `compute_wald_eta_psi(eta_hat, psi_hat, cov_2x2)` → `(wald_stat, p_value)`
- No `transport_hierarchy` or `prepare_transport_data` functions

**bootstrap.py**
- `pairs_bootstrap_transport(Da0, Da1, Da2, a1, a2, a3, Du, B=500, seed=42)` → `dict`
  keys: `beta_se`, `eta_se`, `psi_se`, `beta_samples`, `eta_samples`, `psi_samples`,
  `cov_eta_psi`, `wald_stat`, `wald_pval`
- `moving_block_bootstrap_cov(vectors, block_length=5, B=500, seed=42)` → `np.ndarray (p,p)`
  (parameter is `block_length`, NOT `block_size`)

**pde_solver.py**
- `svi_surface(k_grid, a, b, rho, m, sigma_svi)` — parameter is `sigma_svi` NOT `sigma`
- `svi_exact_shift(k_grid, w_initial, beta, delta_u)` — NOT `exact_shift`
- `upwind_transport_step(w, k_grid, dk, beta, delta_u)` — takes dk separately; raises `ValueError` if CFL > 1
- `transport_pde_solve(k_grid, w_initial, beta, u_steps, delta_u)` → `np.ndarray (u_steps+1, N)`
- `compute_derivatives(w, k_grid)` → `(w_k, w_kk)`
- `gatheral_functional(w, w_k, w_kk, k)` — takes 4 args; NOT `(w, k)`
- `butterfly_diagnostic(w, k_grid)` → `dict` with keys `g_values`, `frac_negative`, `min_g`, `mean_g`
  (no `is_arbitrage_free` key)

**cv_models.py**
- `predict_random_walk(n)` → `(Da0_zeros, Da1_zeros, Da2_zeros)` — takes `int`, not arrays
- `predict_ssr_only(a1_tr, a2_tr, a3_tr, Du_tr, Da0_tr, a1_te, a2_te, a3_te, Du_te)` → `(Da0_h, Da1_h, Da2_h, beta)`
- `predict_full_transport(a1_tr, a2_tr, a3_tr, Du_tr, Da0_tr, Da1_tr, Da2_tr, a1_te, a2_te, a3_te, Du_te)` → `(Da0_h, Da1_h, Da2_h, beta, eta, psi)`
- `smile_rmse(Da0_hat, Da1_hat, Da2_hat, Da0_true, Da1_true, Da2_true, k_grid)` → `float` — takes 7 args
- `_jet_rmse(y_hat, y_true)` → `float` — internal helper, importable directly
- `blocked_cv(panel_df, n_folds=5)` → `dict` with keys `per_fold` (list of n_folds dicts) and `avg`;
  takes a **pandas DataFrame** (not T, n_folds); reads k_grid from columns named `w_{float}`;
  model keys per fold: `rw`, `ssr_only`, `ssr_skew`, `full_transport`;
  implements k-fold CV (training uses all non-focal folds), not walk-forward CV

### Sequential estimator variance (critical for tests)
The HC3 SE from each step of `estimate_transport_hierarchy` reflects only the
residual noise of that step, NOT the propagation from preceding steps.  The true
variance of η̂ is: `Var(η̂) ≈ σ₁²/Σ(x²) + (a₂/a₁)² * σ₀²/Σ(x²)`.
For the 2-SE test to work, use `a1_val=a2_val=a3_val=1.0` (unity amplification)
and `sigma1 >> sigma0`, `sigma2 >> sigma1` so HC3 SE ≈ true SE.

### numpy polyfit edge-case behaviour
- 1 point + degree 3 → `np.linalg.LinAlgError` (SVD did not converge)
- 2 or 3 points + degree 3 → `RankWarning` (poorly conditioned), no exception

## Experiment Scripts (exp/)

### File map
| File | Purpose |
|------|---------|
| `exp/__init__.py` | Package marker + docstring |
| `exp/exp1_atm_transport.py` | Scalar β term structure, full hierarchy (B=500), rolling estimates |
| `exp/exp2_local_velocity.py` | Local-jet panels, v0(k0) profiles, strike-constancy Wald tests |
| `exp/exp3_cv_forecast.py` | 5-fold blocked CV for 4 forecast models, RMSE comparison |
| `exp/exp4_synthetic.py` | DGP validation: residual bootstrap replication + power study |
| `exp/exp5_pde.py` | PDE transport: convergence study, butterfly diagnostic, illustration |

### Key conventions for exp files
- `_RESULTS_DIR` = `../results/` relative to the exp/ directory — always `os.makedirs(_RESULTS_DIR, exist_ok=True)` in `main()`.
- All mains use `generate_filtered_panel(n_days=1200, seed=42)` for production runs.
- All plots use `matplotlib.use('Agg')` before importing pyplot.
- `if __name__ == '__main__': main()` at end of each file.

### exp2 — Sigma_hat scaling for constancy test
`moving_block_bootstrap_cov(IF_matrix)` returns the LONG-RUN VARIANCE of the IF
sequence (not Cov(v0_hat) directly). The correct asymptotic covariance is:

    Sigma_hat = T_eff * LRCV_psd   (empirically verified: ratio ≈ 1.05)

NOT `LRCV / T_eff` (which is off by T²). Also: the MBB estimate can have tiny
negative eigenvalues from float accumulation → project to PSD via eigenvalue clamping
before passing to `smooth_trend_wald`:

    eigvals, eigvecs = np.linalg.eigh(LRCV)
    LRCV_psd = eigvecs @ np.diag(np.maximum(eigvals, eigvals.max()*1e-6)) @ eigvecs.T

This caps the condition number at 10^6 instead of the degenerate 10^17.

### exp3 — plot call signature
`_plot_rmse_comparison(cv_results, out_path)` — takes the **raw dict** from
`run_exp3_blocked_cv`, NOT the formatted table from `format_cv_table`.

### exp4 — plot call signature
`_plot_power_curve(power_df, true_eta, out_path)` — requires `true_eta` as second
positional argument (use `TRUE_PARAMS[tenor][1]`).

### exp5 — CFL and grid parameters
- Fixed `_N_U_STEPS=10` (number of PDE steps in convergence study).
- k-grid `[-2.0, 2.0]` for convergence; `[-1.5, 1.5]` with interior mask `[-0.5, 0.5]` for butterfly.
- `dk = beta * delta_u / CFL` with `CFL=0.8`; first-order convergence confirmed (error ≈ delta_u).
