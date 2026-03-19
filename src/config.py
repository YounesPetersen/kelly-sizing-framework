"""
Global simulation parameters.

Adjust these before running simulations to control warmup duration,
recalculation frequency, and prior hyperparameters.
"""

# ─── Time settings ───────────────────────────────────────────────────
DAYS_PER_YEAR = 252
TOTAL_YEARS = 15
WARMUP_YEARS = 10
ACTIVE_YEARS = TOTAL_YEARS - WARMUP_YEARS
WARMUP_DAYS = DAYS_PER_YEAR * WARMUP_YEARS
N_STEPS = DAYS_PER_YEAR * TOTAL_YEARS
RECALC_INTERVAL = 5  # re-estimate Kelly fraction every N trading days

# ─── Bayesian prior hyperparameters ──────────────────────────────────
KAPPA_RATIO = 0.5   # fraction of data-weight retained in the mean prior
VAR_RATIO = 0.2     # fraction of data-weight retained in the variance prior

# ─── Hybrid Kelly settings ───────────────────────────────────────────
DEFAULT_DECAY_EXPONENT = 0.25
HYBRID_DELTA_TAU = 1.0

# ─── Robust Kelly settings ───────────────────────────────────────────
ROBUST_ALPHA = 0.15  # significance level for confidence intervals

# ─── Fractional Kelly multipliers ────────────────────────────────────
FRACTIONS = [0.25, 0.50, 0.75]
