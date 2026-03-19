"""
Monte Carlo simulation engine.

Core components:
    - compute_f_matrix:     Build rolling Kelly-fraction matrix
    - compound_growth_nb:   Numba-JIT'd wealth path compounding
    - run_simulations:      Full driver across all DGPs and strategies
"""

import numpy as np
import pandas as pd
from numpy.random import default_rng
from numba import njit, prange

from .config import (
    DAYS_PER_YEAR, N_STEPS, WARMUP_DAYS,
    RECALC_INTERVAL, ACTIVE_YEARS, FRACTIONS,
)
from .strategies import (
    classic_kelly, bayesian_kelly, robust_kelly,
    hybrid_kelly_convex, hybrid_kelly_analytical,
    make_fractional,
)
from .dgps import DGP_REGISTRY
from .metrics import (
    compute_sharpe, compute_sortino,
    compute_max_drawdown, compute_cvar,
)


# ─── Base strategy registry ──────────────────────────────────────────

BASE_STRATEGIES = {
    "Classic": classic_kelly,
    "Robust": robust_kelly,
    "Bayesian": bayesian_kelly,
    "HybridA": hybrid_kelly_analytical,
    "HybridC": hybrid_kelly_convex,
}


# ─── Rolling Kelly-fraction computation ──────────────────────────────

def compute_f_matrix(R_paths_T: np.ndarray, estimator) -> np.ndarray:
    """
    Build an (n_paths × n_blocks) matrix of Kelly fractions,
    re-estimated every RECALC_INTERVAL days over a rolling window.

    Parameters
    ----------
    R_paths_T : array of shape (n_steps, n_paths) — transposed returns.
    estimator : callable(returns) → float

    Returns
    -------
    f_mat : array of shape (n_paths, n_blocks)
    """
    n_paths = R_paths_T.shape[1]
    n_blocks = (N_STEPS - WARMUP_DAYS + RECALC_INTERVAL - 1) // RECALC_INTERVAL
    f_mat = np.empty((n_paths, n_blocks), dtype=np.float32)

    for bi in range(n_blocks):
        t = WARMUP_DAYS + bi * RECALC_INTERVAL
        window = R_paths_T[t - WARMUP_DAYS : t]
        f_mat[:, bi] = estimator(window)

    return f_mat


# ─── Numba-JIT'd wealth compounding ─────────────────────────────────

@njit(parallel=True)
def compound_growth_nb(R_paths: np.ndarray, f_mat: np.ndarray) -> np.ndarray:
    """
    Compound wealth paths using precomputed Kelly fractions.

    Applies bankruptcy truncation (wealth floored at 0).
    Uses Numba parallel JIT for performance across 10k+ paths.

    Parameters
    ----------
    R_paths : array of shape (n_paths, n_steps) — simple returns.
    f_mat : array of shape (n_paths, n_blocks) — Kelly fractions.

    Returns
    -------
    w : array of shape (n_paths, n_steps + 1) — wealth paths.
    """
    n_paths = R_paths.shape[0]
    w = np.ones((n_paths, N_STEPS + 1), np.float32)
    wealth = np.ones(n_paths, np.float32)
    n_blocks = f_mat.shape[1]

    for i in prange(n_paths):
        for bi in range(n_blocks):
            t = WARMUP_DAYS + bi * RECALC_INTERVAL
            t_end = t + RECALC_INTERVAL if t + RECALC_INTERVAL < N_STEPS else N_STEPS
            f = f_mat[i, bi]
            for s in range(t, t_end):
                val = wealth[i] * (1.0 + f * R_paths[i, s])
                wealth[i] = val if val > 0.0 else 0.0
                w[i, s + 1] = wealth[i]

    return w


# ─── Simulation driver ───────────────────────────────────────────────

def run_simulations(
    n_paths: int = 10_000,
    seed: int = 2025,
    fractional: list[tuple[float, str]] | None = None,
) -> tuple[dict, pd.DataFrame]:
    """
    Run the full Monte Carlo experiment across all DGPs and strategies.

    Parameters
    ----------
    n_paths : Number of simulated wealth paths per DGP.
    seed : Master random seed for reproducibility.
    fractional : List of (fraction, strategy_name) pairs, e.g. [(0.5, "Classic")].
                 If None, uses all combinations from config.FRACTIONS.

    Returns
    -------
    wealth_curves : dict of {dgp_name: {strategy_name: wealth_array}}
    stats : DataFrame indexed by (DGP, Strategy) with performance metrics.
    """
    rng = default_rng(seed)

    if fractional is None:
        fractional = [
            (f, strat)
            for f in FRACTIONS
            for strat in ["Classic", "Robust", "Bayesian", "HybridA", "HybridC"]
        ]

    wealth_curves = {}
    rows = []

    for dgp_name, (dgp_func, dgp_kw, is_log) in DGP_REGISTRY.items():
        seed_i = rng.integers(1 << 32)
        log_r = dgp_func(n_steps=N_STEPS, n_paths=n_paths, seed=seed_i, **dgp_kw)

        # Convert to simple returns if needed
        pct_r = (np.exp(log_r) - 1.0 if is_log else log_r).astype(np.float32)

        wealth_curves[dgp_name] = {}

        # Pure strategies
        for strat_name, estimator in BASE_STRATEGIES.items():
            f_mat = compute_f_matrix(pct_r.T, estimator)
            paths = compound_growth_nb(pct_r, f_mat)
            rows.append(_compute_row(dgp_name, strat_name, paths))

        # Fractional strategies
        for frac, base_name in fractional:
            frac_name = f"{base_name}-{int(frac * 100)}%"
            est = make_fractional(BASE_STRATEGIES[base_name], frac)
            f_mat = compute_f_matrix(pct_r.T, est)
            paths = compound_growth_nb(pct_r, f_mat)
            rows.append(_compute_row(dgp_name, frac_name, paths))

    stats = pd.DataFrame(rows).set_index(["DGP", "Strategy"]).sort_index()
    return wealth_curves, stats


def _compute_row(dgp_name: str, strat_name: str, paths: np.ndarray) -> dict:
    """Compute summary statistics for a single DGP × strategy combination."""
    terminal = paths[:, -1]
    ok = terminal > 0
    cagr = np.full_like(terminal, np.nan)
    cagr[ok] = np.exp(np.log(terminal[ok]) / ACTIVE_YEARS) - 1

    return {
        "DGP": dgp_name,
        "Strategy": strat_name,
        "MedianCAGR": np.nanmedian(cagr),
        "MedianTerminal": np.nanmedian(terminal),
        "BankruptFrac": 1 - ok.mean(),
        "Sharpe": np.nanmedian(compute_sharpe(paths)[ok]),
        "Sortino": np.nanmedian(compute_sortino(paths)[ok]),
        "MaxDrawdown": np.nanmedian(compute_max_drawdown(paths)[ok]),
        "CVar": np.nanmedian(compute_cvar(paths)),
    }
