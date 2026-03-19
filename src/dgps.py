"""
Synthetic return-generating processes for Monte Carlo simulation.

Each function returns an array of shape (n_paths, n_steps) containing
either log-returns or simple returns (documented per function).
"""

import numpy as np
from numpy.random import default_rng


def simulate_gbm(
    mu: float = 0.07,
    sigma: float = 0.15,
    dt: float = 1 / 252,
    n_steps: int = 252 * 10,
    n_paths: int = 1,
    seed: int | None = None,
) -> np.ndarray:
    """
    Geometric Brownian Motion — IID Gaussian baseline.

    Returns log-returns: rₜ = ln(Sₜ/Sₜ₋₁).
    """
    rng = default_rng(seed)
    return rng.normal(mu * dt, sigma * np.sqrt(dt), size=(n_paths, n_steps))


def simulate_student_t(
    df: int = 5,
    mu: float = 0.07,
    sigma: float = 0.15,
    dt: float = 1 / 252,
    n_steps: int = 252 * 10,
    n_paths: int = 1,
    seed: int | None = None,
) -> np.ndarray:
    """
    Heavy-tailed returns via standardised Student-t innovations.

    Returns log-returns.
    """
    rng = default_rng(seed)
    scale = sigma * np.sqrt((df - 2) / df) * np.sqrt(dt)
    return rng.standard_t(df, size=(n_paths, n_steps)) * scale + mu * dt


def simulate_mixture(
    p: float = 0.8,
    mu1: float = 0.05,
    sigma1: float = 0.10,
    mu2: float = -0.02,
    sigma2: float = 0.25,
    dt: float = 1 / 252,
    n_steps: int = 252 * 10,
    n_paths: int = 1,
    seed: int | None = None,
) -> np.ndarray:
    """
    Gaussian mixture — leptokurtosis and skewness without time-varying parameters.

    With probability p, draw from (μ₁, σ₁); otherwise from (μ₂, σ₂).
    Returns log-returns.
    """
    rng = default_rng(seed)
    mix = rng.uniform(size=(n_paths, n_steps)) > p
    shocks = rng.normal(mu1 * dt, sigma1 * np.sqrt(dt), size=(n_paths, n_steps))
    alt = rng.normal(mu2 * dt, sigma2 * np.sqrt(dt), size=(n_paths, n_steps))
    shocks[mix] = alt[mix]
    return shocks


def simulate_garch(
    omega: float = 5e-6,
    alpha: float = 0.05,
    beta: float = 0.9,
    mu: float = 0.07,
    dt: float = 1 / 252,
    n_steps: int = 252 * 10,
    n_paths: int = 1,
    seed: int | None = None,
) -> np.ndarray:
    """
    GARCH(1,1) — volatility clustering.

    σₜ² = ω + α·εₜ₋₁² + β·σₜ₋₁²

    Returns simple returns (not log).
    """
    rng = default_rng(seed)
    eps = np.zeros((n_paths, n_steps))
    var = np.full((n_paths,), omega / (1 - alpha - beta))  # unconditional variance
    for step in range(n_steps):
        z = rng.standard_normal(n_paths)
        eps_t = z * np.sqrt(var)
        eps[:, step] = eps_t + mu * dt
        var = omega + alpha * eps_t ** 2 + beta * var
    return eps


def simulate_regime_switch(
    mu_low: float = 0.05,
    sigma_low: float = 0.10,
    mu_high: float = 0.02,
    sigma_high: float = 0.30,
    p00: float = 0.97,
    p11: float = 0.94,
    dt: float = 1 / 252,
    n_steps: int = 252 * 10,
    n_paths: int = 1,
    seed: int | None = None,
) -> np.ndarray:
    """
    Two-state Markov regime-switching model.

    State 0 (calm): (μ_low, σ_low), State 1 (stress): (μ_high, σ_high).
    p00 = P(stay in calm), p11 = P(stay in stress).

    Returns simple returns.
    """
    rng = default_rng(seed)
    states = np.zeros((n_paths,), dtype=int)
    out = np.empty((n_paths, n_steps))
    for step in range(n_steps):
        probs = rng.uniform(size=n_paths)
        stay0 = (states == 0) & (probs < p00)
        stay1 = (states == 1) & (probs < p11)
        states = np.where(states == 0, (~stay0).astype(int), stay1.astype(int))
        mu = np.where(states == 0, mu_low, mu_high)
        sig = np.where(states == 0, sigma_low, sigma_high)
        out[:, step] = rng.normal(mu * dt, sig * np.sqrt(dt), size=n_paths)
    return out


def simulate_stoch_vol(
    mu: float = 0.05,
    kappa: float = 3.0,
    theta: float = 0.04,
    xi: float = 0.5,
    rho: float = -0.6,
    dt: float = 1 / 252,
    n_steps: int = 252 * 10,
    n_paths: int = 1,
    seed: int | None = None,
) -> np.ndarray:
    """
    Heston (1993) stochastic volatility — Euler discretisation.

    dS/S = μ dt + √v dW₁
    dv = κ(θ − v) dt + ξ√v dW₂,  corr(dW₁, dW₂) = ρ

    Returns simple returns.
    """
    rng = default_rng(seed)
    v = np.full((n_paths,), theta)
    eps = np.empty((n_paths, n_steps))
    for step in range(n_steps):
        z1 = rng.standard_normal(n_paths)
        z2 = rho * z1 + np.sqrt(1 - rho ** 2) * rng.standard_normal(n_paths)
        v = np.clip(
            v + kappa * (theta - v) * dt + xi * np.sqrt(np.maximum(v, 0)) * np.sqrt(dt) * z2,
            1e-10,
            None,
        )
        eps[:, step] = mu * dt + np.sqrt(v * dt) * z1
    return eps


# ─── Registry ────────────────────────────────────────────────────────
# Maps DGP name → (function, default kwargs, is_log_returns)

DGP_REGISTRY = {
    "GBM": (simulate_gbm, {}, True),
    "Student_t": (simulate_student_t, {}, True),
    "Gaussian_Mix": (simulate_mixture, {}, True),
    "GARCH": (simulate_garch, {}, False),
    "Regime_Switch": (simulate_regime_switch, {}, False),
    "Stoch_Vol": (simulate_stoch_vol, {}, False),
}
