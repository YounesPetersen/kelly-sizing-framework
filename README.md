# Efficient Growth under Estimation Risk: A Bayesian-Robust Kelly Approach

**MSc Mathematical Finance Dissertation — University of Warwick (2025)**

## Overview

The classical Kelly criterion maximises long-run wealth growth by sizing bets as *f = μ / σ²*. In practice, the true mean and variance are unknown and must be estimated from data — introducing **estimation risk** that causes systematic overleveraging, deep drawdowns, and potential ruin.

This project proposes and stress-tests a framework of **Bayesian, Robust, and novel Hybrid Kelly strategies** that manage this estimation risk while preserving as much growth as possible. Each strategy admits a closed-form solution for a single risky asset, making them practical for real-time portfolio sizing.

### Key Findings

| Strategy | Growth (CAGR) | Drawdown Relief | Sharpe | Best Use Case |
|---|---|---|---|---|
| **Classic Kelly** | Highest | Worst drawdowns | Moderate | Known parameters only |
| **Bayesian Kelly** | −2–3 pp | ≈16 pp shallower | Often highest | General-purpose shrinkage |
| **Robust Kelly** | Low / negative | Varies | Poor without caps | Extreme conservatism |
| **Hybrid (Analytical)** | Near-Bayesian | Shallowest overall | Near-Bayesian | Best risk-adjusted profile |
| **Half-Kelly (any)** | −4–5 pp | ≈25 pp shallower | Moderate | Practitioner default |

## Strategies Implemented

- **Classic Kelly** — plug-in estimate *f = x̄ / s²*
- **Bayesian Kelly** — Normal-Inverse-Gamma conjugate prior with adaptive shrinkage
- **Robust Kelly** — worst-case mean/variance from confidence intervals
- **Hybrid Convex** — convex blend of Bayesian and Robust with power-law decay
- **Hybrid Analytical** — closed-form posterior-anchored ambiguity set
- **Fractional variants** — any strategy scaled by 25%, 50%, or 75%

## Simulation Design

Each strategy is evaluated via **10,000 Monte Carlo paths** across **six return-generating models**:

| Model | Key Feature |
|---|---|
| Geometric Brownian Motion (GBM) | IID Gaussian baseline |
| Student-*t* (ν = 5) | Heavy tails |
| Gaussian Mixture | Leptokurtosis + skewness |
| GARCH(1,1) | Volatility clustering |
| Markov Regime-Switching | Structural breaks |
| Heston Stochastic Volatility | Mean-reverting vol + leverage effect |

Rolling-window estimation is performed every 5 trading days over warmup periods of **1, 5, and 10 years**, producing a total of **114 strategy × DGP × warmup** configurations evaluated on:

- Median CAGR and terminal wealth
- Sharpe and Sortino ratios
- Maximum drawdown
- 95% Conditional Value-at-Risk (CVaR)

## Repository Structure

```
kelly-sizing-framework/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── strategies.py        # All 5 Kelly variants + fractional wrapper
│   ├── dgps.py              # 6 return-generating processes
│   ├── metrics.py           # Sharpe, Sortino, MaxDD, CVaR
│   ├── simulation.py        # Rolling-window engine + Numba JIT core
│   └── config.py            # Global simulation parameters
├── notebooks/
│   ├── run_simulations.ipynb # Full simulation pipeline
│   └── analysis.ipynb       # Results tables, plots, comparisons
├── data/
│   └── results/
│       ├── simulation_results_1yr.csv
│       ├── simulation_results_5yr.csv
│       ├── simulation_results_10yr.csv
│       └── results_consolidated.csv
└── figures/                  # Generated plots (not tracked)
```

## Quick Start

```bash
# Clone and install dependencies
git clone https://github.com/<your-username>/kelly-sizing-framework.git
cd kelly-sizing-framework
pip install -r requirements.txt

# Run a simulation (example)
python -c "
from src.strategies import classic_kelly, bayesian_kelly
from src.dgps import simulate_gbm
import numpy as np

returns = simulate_gbm(n_steps=252*10, n_paths=1, seed=42)
print(f'Classic Kelly fraction: {classic_kelly(returns.T):.4f}')
print(f'Bayesian Kelly fraction: {bayesian_kelly(returns.T):.4f}')
"
```

Or open `notebooks/run_simulations.ipynb` to reproduce the full experiment.

## Tech Stack

Python · NumPy · SciPy · Pandas · Numba · Matplotlib · Seaborn

## Citation

> Petersen, Y. (2025). *Efficient Growth under Estimation Risk: A Bayesian-Robust Kelly Approach*. MSc Dissertation, Warwick Business School, University of Warwick. Supervised by Prof. David Hobson.

## License

MIT — see [LICENSE](LICENSE).
