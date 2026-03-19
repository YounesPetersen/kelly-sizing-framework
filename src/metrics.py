"""
Risk and return metrics for evaluating wealth paths.

All functions accept wealth paths of shape (n_paths, n_steps+1)
and return per-path metric arrays of shape (n_paths,).
"""

import numpy as np
from .config import DAYS_PER_YEAR


def compute_sharpe(paths: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Annualised Sharpe ratio from wealth paths."""
    rets = paths[:, 1:] / (paths[:, :-1] + eps) - 1
    mean = np.nanmean(rets, axis=1)
    std = np.nanstd(rets, axis=1, ddof=1)
    return mean / (std + eps) * np.sqrt(DAYS_PER_YEAR)


def compute_sortino(
    paths: np.ndarray, target: float = 0.01 / 252, eps: float = 1e-8
) -> np.ndarray:
    """Annualised Sortino ratio (downside deviation relative to target)."""
    rets = paths[:, 1:] / (paths[:, :-1] + eps) - 1
    down = np.where(rets < target, rets - target, 0.0)
    dd = np.sqrt(np.nanmean(down ** 2, axis=1))
    mean = np.nanmean(rets, axis=1) - target
    return mean / (dd + eps) * np.sqrt(DAYS_PER_YEAR)


def compute_max_drawdown(paths: np.ndarray) -> np.ndarray:
    """Maximum drawdown (most negative value) per path."""
    running_max = np.maximum.accumulate(paths, axis=1)
    drawdowns = (paths - running_max) / (running_max + 1e-12)
    return np.min(drawdowns, axis=1)


def compute_cvar(paths: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """
    95% Conditional Value-at-Risk on terminal wealth.

    Measures the expected loss in the worst α-fraction of outcomes.
    """
    terminal = paths[:, -1]
    cutoff = int(np.ceil(alpha * len(terminal)))
    sorted_terminal = np.sort(terminal)
    worst = sorted_terminal[:cutoff]
    cvar = 1 - np.mean(worst)
    return np.full(len(terminal), cvar)
