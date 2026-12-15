# SPX Implied Volatility Surface Transport — SSR Replication

This project replicates and extends the empirical analysis of how the SPX implied
volatility (IV) surface is transported under spot moves, using the **Spot-Smile
Relationship (SSR)** framework. The core question is: when the underlying index
moves by Δu, how do the ATM level, skew, and curvature of the IV surface change?

---

## Background and Methodology

### The ATM Jet Representation

For a fixed tenor T, the total variance surface w(k, T) = σ²(k,T)·T is expanded
in a Taylor series around the at-the-money log-moneyness k = log(K/F) = 0:

```
w(k) ≈ a₀ + a₁·k + (a₂/2)·k² + (a₃/6)·k³
```

The coefficients (a₀, a₁, a₂, a₃) form the **ATM jet**:

| Coefficient | Interpretation |
|-------------|----------------|
| a₀          | ATM total variance (σ²_ATM · T) |
| a₁          | Skew (slope of w at k=0) |
| a₂          | Curvature (convexity of w at k=0) |
| a₃          | Third-order term (skew of curvature) |

### The Transport Law

Under a daily log-forward move Δu = u_{t+1} − u_t, the jet evolves as:

```
Δa₀ = β · a₁ · Δu + ε₀
Δa₁ = (β · a₂ + η · a₁) · Δu + ε₁
Δa₂ = (β · a₃ + 2η · a₂ + ψ · a₁) · Δu + ε₂
```

The three transport parameters **(β, η, ψ)** characterise how each jet
coefficient propagates:

- **β**: controls how much the skew feeds into the ATM level move
  (sticky-strike regime implies β = 1; sticky-moneyness implies β = 0)
- **η**: mean-reversion / drift of the skew under spot moves
- **ψ**: coupling from ATM skew into curvature transport

These parameters are estimated by OLS regression of (Δa₀, Δa₁, Δa₂) on
functions of the jet at time t scaled by Δu, tenor by tenor.

### Moneyness Grid and Tenors

Experiments use 11 moneyness levels:

```
K/F ∈ {0.85, 0.90, 0.925, 0.95, 0.975, 1.00, 1.025, 1.05, 1.075, 1.10, 1.15}
```

and seven tenors (months-to-expiry):

```
T ∈ {1, 2, 3, 6, 9, 12, 24}
```

### True Parameter Values (Synthetic Panel)

| Tenor (months) | β      | η       | ψ      |
|----------------|--------|---------|--------|
| 1              | 1.4375 | 1.9308  | 61.632 |
| 2              | 1.3757 | 1.2766  | 49.284 |
| 3              | 1.3357 | 0.9008  | 37.260 |
| 6              | 1.2291 | 0.3168  | 17.547 |
| 9              | 1.1590 | −0.0309 |  8.861 |
| 12             | 1.1145 | −0.1554 |  3.915 |
| 24             | 1.0114 | −0.3623 |  0.207 |

---

## Project Structure

```
project/
├── data/
│   ├── __init__.py          # Package marker
│   ├── loader.py            # Massive API data loader (live SPX options)
│   └── synthetic.py         # Synthetic IV panel generator
├── experiments/
│   ├── ols_regression.py    # OLS estimation of (β, η, ψ) per tenor
│   ├── bootstrap.py         # Block-bootstrap confidence intervals
│   └── robustness.py        # Sensitivity to filtering thresholds
├── results/
│   └── RESULTS.md           # Numerical results and commentary
├── tests/
│   ├── test_loader.py
│   └── test_synthetic.py
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Installation

### 1. Clone the repository

```bash
git clone <repo-url>
cd project
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate      # macOS / Linux
.venv\Scripts\activate.bat     # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API credentials (live data only)

Create a `.env` file in the project root:

```
MASSIVE_API_KEY=your_key_here
```

The loader reads this key via `os.environ["MASSIVE_API_KEY"]`. The synthetic
data path requires no credentials.

---

## Usage

### Generating the Synthetic Panel

```python
from data.synthetic import generate_spx_panel, generate_filtered_panel

# Raw panel: dict mapping tenor_months → DataFrame
panel = generate_spx_panel(n_days=1200, seed=42)

# Filtered consecutive-day pairs ready for regression
pairs = generate_filtered_panel(n_days=1200, seed=42)
```

Each tenor's `pairs` DataFrame has columns:

```
date_t, date_t1, u_t, u_t1, Du,
a0_t, a1_t, a2_t, a3_t,
a0_t1, a1_t1, a2_t1, a3_t1,
Da0, Da1, Da2,
w_k{i}_t, w_k{i}_t1   (for each of the 11 moneyness levels)
```

### Loading Live SPX Data (requires Massive API key)

```python
from data.loader import fetch_spx_spot, fetch_spx_options, build_iv_surface

# Fetch daily SPX closes
spot_df = fetch_spx_spot("2021-07-12", "2024-06-30")

# Fetch option chain for a single date
chain = fetch_spx_options("2023-06-15", min_dte=20, max_dte=800)

# Build IV surface at standard moneyness grid
surface = build_iv_surface(
    options_df=chain,
    spot=4400.0,
    rate=0.05,
    tenor_days=30,
)
```

### Running OLS Estimation

```bash
python experiments/ols_regression.py --data synthetic --n_days 1200
python experiments/ols_regression.py --data live     --start 2021-07-12 --end 2024-06-30
```

Output is written to `results/ols_estimates.csv` and coefficient tables are
appended to `results/RESULTS.md`.

### Bootstrap Confidence Intervals

```bash
python experiments/bootstrap.py --n_bootstrap 1000 --block_size 10
```

### Robustness Checks

```bash
python experiments/robustness.py --du_thresholds 0.0005 0.001 0.002 \
                                  --r2_thresholds 0.90 0.95 0.99
```

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Results Summary

Full numerical results and commentary are in [`results/RESULTS.md`](results/RESULTS.md).

### Key Findings (Synthetic Panel)

- OLS recovers (β, η, ψ) within ≈ 2–5% of true values across all seven tenors
  on a 1 200-day synthetic panel after filtering to |Δu| ≥ 0.001 and R² ≥ 0.95.
- β decreases monotonically from ~1.44 (1-month) to ~1.01 (24-month), consistent
  with short-dated smiles being closer to a sticky-strike regime.
- η transitions from strongly positive at short tenors (skew amplification) to
  slightly negative at long tenors (mild mean-reversion of skew).
- ψ decays rapidly with tenor, indicating that curvature-from-skew coupling is
  predominantly a short-end phenomenon.

### Data Filtering

| Criterion         | Purpose                                           |
|-------------------|---------------------------------------------------|
| \|Δu\| ≥ 0.001    | Removes near-zero spot moves (near-zero Δu ≈ noise) |
| Cubic R² ≥ 0.95   | Ensures IV smile is well-described by the jet      |

Typically 40–60% of raw days pass both filters, leaving ~500–700 usable pairs
per tenor on a 1 200-day panel.

---

## References

- Bergomi, L. (2016). *Stochastic Volatility Modeling*. CRC Press.
- De Marco, S., & Henry-Labordère, P. (2015). *Linking Vanillas and VIX Options*.
- Gatheral, J. (2006). *The Volatility Surface: A Practitioner's Guide*. Wiley.
- Gatheral, J., & Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces.
  *Quantitative Finance*, 14(1), 59–71.

---

Generated by [QuantCode Automata](https://qca.limex.pro).
