"""
Kelly criterion variants for optimal bet-sizing under estimation risk.

Strategies:
    - classic_kelly:            Plug-in f = μ̂ / σ̂²
    - bayesian_kelly:           Normal-Inverse-Gamma conjugate shrinkage
    - robust_kelly:             Worst-case from confidence intervals
    - hybrid_kelly_convex:      Convex blend of Bayesian + Robust
    - hybrid_kelly_analytical:  Closed-form posterior-anchored ambiguity set
    - make_fractional:          Wrapper to scale any strategy by a fraction
"""

from __future__ import annotations

import numpy as np
from scipy.stats import t, chi2

from .config import (
    KAPPA_RATIO, VAR_RATIO, ROBUST_ALPHA,
    DEFAULT_DECAY_EXPONENT, WARMUP_DAYS,
)

# Precomputed critical values for the robust strategy
Z_CONST = t.ppf(1 - ROBUST_ALPHA, WARMUP_DAYS - 1)
CHI2_CONST = chi2.ppf(ROBUST_ALPHA, WARMUP_DAYS - 1)


# ─── Utility functions ───────────────────────────────────────────────

def _clip_fraction(f_raw: float, returns: np.ndarray) -> float:
    """Clip the investment fraction so that 1 + f·Rₜ > 0 for all observed returns."""
    R = np.asarray(returns).ravel()
    neg = R[R < 0]
    pos = R[R > 0]
    f_max = -1.0 / neg.min() if neg.size else np.inf
    f_min = -1.0 / pos.max() if pos.size else -np.inf
    return np.clip(f_raw, f_min, f_max)


def make_fractional(estimator, fraction: float):
    """Wrap any Kelly estimator so it returns `fraction × f`."""
    def fractional_estimator(returns):
        return fraction * estimator(returns)
    return fractional_estimator


# ─── Classic Kelly ───────────────────────────────────────────────────

def classic_kelly(returns: np.ndarray) -> float:
    """
    Classic (plug-in) Kelly fraction: f = x̄ / s².

    Parameters
    ----------
    returns : array of shape (T,) or (T, N)
        Historical excess returns.

    Returns
    -------
    float : Clipped Kelly fraction.
    """
    returns = np.asarray(returns)
    mu = np.mean(returns, axis=0)
    sigma2 = np.var(returns, axis=0, ddof=1)
    f_raw = mu / sigma2
    return _clip_fraction(f_raw, returns)


# ─── Bayesian Kelly ──────────────────────────────────────────────────

def bayesian_kelly(
    returns: np.ndarray,
    mu0: float = 0.0,
    kappa0: float = 1.0,
    sigma2: float | None = None,
    alpha0: float | None = None,
    beta0: float | None = None,
) -> float:
    """
    Bayesian Kelly fraction using Normal-Inverse-Gamma conjugacy.

    When sigma² is unknown, places an Inverse-Gamma prior on the variance
    and updates both the mean and variance posteriors. The prior strength
    scales with the sample size to maintain a fixed shrinkage ratio.

    Parameters
    ----------
    returns : array of shape (T,) or (T, N)
    mu0 : Prior mean of returns.
    kappa0 : Prior pseudo-sample-size for the mean.
    sigma2 : Known variance (if provided, skips Inv-Gamma update).
    alpha0, beta0 : Inv-Gamma prior shape/scale (auto-set if None).

    Returns
    -------
    float : Clipped Bayesian Kelly fraction.
    """
    R = np.asarray(returns)
    if R.ndim == 1:
        R = R.reshape(-1, 1)
    T, N = R.shape

    Rbar = R.mean(axis=0)
    S2 = R.var(axis=0, ddof=1)

    # Scale prior strength with sample size
    kappa0 = max(kappa0, KAPPA_RATIO * T)

    if alpha0 is None or beta0 is None:
        alpha0 = 1 + VAR_RATIO * T
        beta0 = alpha0 * S2

    # Posterior mean
    kappa_n = kappa0 + T
    mu_n = (kappa0 * mu0 + T * Rbar) / kappa_n

    # Posterior variance
    if sigma2 is not None:
        sigma2_n = sigma2
    elif alpha0 is not None and beta0 is not None:
        alpha_n = alpha0 + T / 2
        SSR = (T - 1) * S2 + (kappa0 * T) / (kappa0 + T) * (Rbar - mu0) ** 2
        beta_n = beta0 + 0.5 * SSR
        sigma2_n = beta_n / (alpha_n - 1)
    else:
        sigma2_n = S2

    f_raw = mu_n / sigma2_n
    return _clip_fraction(f_raw, R)


# ─── Robust Kelly ────────────────────────────────────────────────────

def robust_kelly(returns: np.ndarray, alpha: float = ROBUST_ALPHA) -> float:
    """
    Robust Kelly fraction using worst-case confidence intervals.

    Constructs (1−α) CIs for the mean (lower bound) and variance
    (upper bound via chi-squared), then computes f = μ_worst / σ²_worst.

    Parameters
    ----------
    returns : array of shape (T,) or (T, N)
    alpha : Significance level for the confidence intervals.

    Returns
    -------
    float : Clipped robust Kelly fraction.
    """
    R = np.asarray(returns)
    if R.ndim == 1:
        R = R.reshape(-1, 1)
    T, N = R.shape

    Rbar = R.mean(axis=0)
    S2 = R.var(axis=0, ddof=1)

    # Mean: lower bound of CI
    z = Z_CONST
    se = np.sqrt(S2 / T)
    mu_lower = Rbar - z * se

    # Variance: upper bound via chi-square
    df = T - 1
    chi2_lower = CHI2_CONST
    sigma2_upper = (df * S2) / chi2_lower

    f_raw = mu_lower / sigma2_upper
    return _clip_fraction(f_raw, R)


# ─── Hybrid Kelly (internal helper) ─────────────────────────────────

def _bayes_with_stats(
    returns: np.ndarray,
    *,
    mu0: float,
    kappa0: float,
    sigma2: float | None,
) -> tuple[np.ndarray, dict]:
    """
    Compute unclipped Bayesian Kelly fraction plus posterior statistics.

    Returns (f_bayes, {"sigma2_n": ..., "kappa_n": ...}).
    """
    R = np.asarray(returns)
    if R.ndim == 1:
        R = R.reshape(-1, 1)
    T, N = R.shape

    kappa0 = max(kappa0, KAPPA_RATIO * T)

    S2 = R.var(axis=0, ddof=1)
    alpha0 = 1.0 + VAR_RATIO * T
    beta0 = alpha0 * S2

    Rbar = R.mean(axis=0)
    kappa_n = kappa0 + T
    mu_n = (kappa0 * mu0 + T * Rbar) / kappa_n

    if sigma2 is None:
        alpha_n = alpha0 + T / 2
        SSR = (T - 1) * S2 + (kappa0 * T) / (kappa0 + T) * (Rbar - mu0) ** 2
        beta_n = beta0 + 0.5 * SSR
        sigma2_n = beta_n / (alpha_n - 1)
    else:
        sigma2_n = np.full(N, sigma2)

    f_bayes = mu_n / sigma2_n
    return f_bayes, {"sigma2_n": sigma2_n, "kappa_n": kappa_n}


# ─── Hybrid Kelly (Convex) ───────────────────────────────────────────

def hybrid_kelly_convex(
    returns: np.ndarray,
    mu0: float = 0.0,
    kappa0: float = 1.0,
    sigma2: float | None = None,
    alpha: float = 0.05,
    tau: float = 1.0,
    decay_exponent: float = DEFAULT_DECAY_EXPONENT,
) -> float:
    """
    Hybrid Bayesian-Robust Kelly via convex blending.

    Blends Bayesian and Robust fractions with weight
    δ = τ / (κₙ)^decay_exponent that decays as data accumulates,
    gradually shifting from robust caution to Bayesian confidence.

    Parameters
    ----------
    returns : array of shape (T,) or (T, N)
    mu0, kappa0, sigma2 : Bayesian prior parameters.
    alpha : Significance level for the robust component.
    tau : Scaling constant in the delta formula.
    decay_exponent : Power-law exponent for the blending weight.

    Returns
    -------
    float : Clipped hybrid Kelly fraction.
    """
    R = np.asarray(returns)
    if R.ndim == 1:
        R = R.reshape(-1, 1)

    f_bayes, stats = _bayes_with_stats(R, mu0=mu0, kappa0=kappa0, sigma2=sigma2)
    f_robust = robust_kelly(R, alpha=alpha)

    kappa_n = stats["kappa_n"]
    delta = float(np.clip(tau / (kappa_n ** decay_exponent), 0.0, 1.0))

    f_raw = (1.0 - delta) * f_bayes + delta * f_robust
    return _clip_fraction(f_raw, R)


# ─── Hybrid Kelly (Analytical) ───────────────────────────────────────

def hybrid_kelly_analytical(
    returns: np.ndarray,
    mu0: float = 0.0,
    kappa0: float = 1.0,
    sigma2: float | None = None,
    tau: float = 0.2,
) -> float:
    """
    Analytical Hybrid Bayesian-Robust Kelly fraction.

    Uses the posterior mean and variance to construct a closed-form
    fraction that penalises the numerator by a data-adaptive
    ambiguity margin δₙ = τ·σ / √κₙ.

    Parameters
    ----------
    returns : array of shape (T,) or (T, N)
    mu0, kappa0, sigma2 : Bayesian prior parameters.
    tau : Conservatism parameter.

    Returns
    -------
    float : Clipped hybrid Kelly fraction.
    """
    f_bayes, stats = _bayes_with_stats(returns, mu0=mu0, kappa0=kappa0, sigma2=sigma2)
    sigma2_n = stats["sigma2_n"]
    kappa_n = stats["kappa_n"]

    mu_n = f_bayes * sigma2_n
    sigma = np.sqrt(sigma2_n)

    delta_n = tau * sigma / np.sqrt(kappa_n)

    numer = np.maximum(0.0, mu_n - delta_n)
    denom = (1.0 + delta_n) * sigma2_n
    f_raw = numer / denom

    return _clip_fraction(f_raw, returns)
