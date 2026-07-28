"""Core market-risk measures."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class MonteCarloRiskResult:
    """One-day Monte Carlo loss distribution and its tail-risk measures."""

    value_at_risk: float
    expected_shortfall: float
    simulated_losses: np.ndarray
    confidence: float
    simulations: int


def parametric_var(
    returns: Iterable[float],
    *,
    confidence: float = 0.95,
    portfolio_value: float = 1.0,
    horizon_days: int = 1,
) -> float:
    """Estimate loss VaR under an IID normal-return assumption.

    The result is a positive monetary loss. Mean return and volatility are
    scaled to the selected horizon. This simple model is intentionally used as
    a baseline for later historical, Monte Carlo, and filtered approaches.
    """
    observations = np.asarray(list(returns), dtype=float)
    if observations.ndim != 1 or observations.size < 2:
        raise ValueError("returns must contain at least two observations")
    if not np.isfinite(observations).all():
        raise ValueError("returns must contain only finite values")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if portfolio_value <= 0:
        raise ValueError("portfolio_value must be positive")
    if horizon_days < 1:
        raise ValueError("horizon_days must be at least 1")

    mean = float(observations.mean()) * horizon_days
    volatility = float(observations.std(ddof=1)) * np.sqrt(horizon_days)
    loss_quantile = -(mean + volatility * norm.ppf(1 - confidence))
    return max(0.0, portfolio_value * loss_quantile)


def parametric_expected_shortfall(
    returns: Iterable[float],
    *,
    confidence: float = 0.95,
    portfolio_value: float = 1.0,
    horizon_days: int = 1,
) -> float:
    """Estimate loss ES under the same IID normal assumption as parametric VaR."""
    observations = _validate_returns(returns)
    _validate_risk_parameters(confidence, portfolio_value)
    if horizon_days < 1:
        raise ValueError("horizon_days must be at least 1")

    mean = float(observations.mean()) * horizon_days
    volatility = float(observations.std(ddof=1)) * np.sqrt(horizon_days)
    tail_mean_loss = -mean + volatility * norm.pdf(norm.ppf(confidence)) / (1 - confidence)
    return max(0.0, portfolio_value * tail_mean_loss)


def monte_carlo_var_expected_shortfall(
    returns: Iterable[float],
    *,
    confidence: float = 0.95,
    portfolio_value: float = 1.0,
    horizon_days: int = 1,
    simulations: int = 100_000,
    random_seed: int | None = 42,
) -> MonteCarloRiskResult:
    """Simulate normally distributed returns and estimate monetary VaR and ES.

    This baseline Monte Carlo model deliberately uses the same normal-return
    assumption as parametric VaR. Its purpose is to separate simulation error
    from model-assumption error before richer distributions are introduced.
    """
    observations = _validate_returns(returns)
    _validate_risk_parameters(confidence, portfolio_value)
    if horizon_days < 1:
        raise ValueError("horizon_days must be at least 1")
    if not isinstance(simulations, int) or isinstance(simulations, bool) or simulations < 100:
        raise ValueError("simulations must be an integer of at least 100")
    if random_seed is not None and (
        not isinstance(random_seed, int) or isinstance(random_seed, bool) or random_seed < 0
    ):
        raise ValueError("random_seed must be a non-negative integer or None")

    mean = float(observations.mean()) * horizon_days
    volatility = float(observations.std(ddof=1)) * np.sqrt(horizon_days)
    generator = np.random.default_rng(random_seed)
    simulated_returns = generator.normal(mean, volatility, size=simulations)
    simulated_losses = -portfolio_value * simulated_returns
    value_at_risk = max(0.0, float(np.quantile(simulated_losses, confidence)))
    tail_losses = simulated_losses[simulated_losses >= value_at_risk]
    expected_shortfall = max(0.0, float(tail_losses.mean()))

    return MonteCarloRiskResult(
        value_at_risk=value_at_risk,
        expected_shortfall=expected_shortfall,
        simulated_losses=simulated_losses,
        confidence=confidence,
        simulations=simulations,
    )


def historical_var(
    returns: Iterable[float],
    *,
    confidence: float = 0.95,
    portfolio_value: float = 1.0,
) -> float:
    """Estimate historical VaR as a positive monetary loss.

    No distribution is assumed. Every observation receives equal weight, so
    the result depends strongly on the selected historical window.
    """
    observations = _validate_returns(returns)
    _validate_risk_parameters(confidence, portfolio_value)
    return max(0.0, -portfolio_value * float(np.quantile(observations, 1 - confidence)))


def historical_expected_shortfall(
    returns: Iterable[float],
    *,
    confidence: float = 0.95,
    portfolio_value: float = 1.0,
) -> float:
    """Estimate the mean monetary loss conditional on breaching historical VaR."""
    observations = _validate_returns(returns)
    _validate_risk_parameters(confidence, portfolio_value)
    threshold = float(np.quantile(observations, 1 - confidence))
    tail = observations[observations <= threshold]
    return max(0.0, -portfolio_value * float(tail.mean()))


def overlapping_compounded_returns(
    returns: Iterable[float],
    *,
    horizon_days: int,
) -> np.ndarray:
    """Aggregate simple returns into overlapping multi-day holding-period returns.

    A horizon of ``h`` produces every available compounded return from ``h``
    consecutive observations. The resulting observations overlap when ``h`` is
    greater than one, which increases the sample size but also introduces serial
    dependence that must be considered during statistical inference.
    """
    observations = _validate_returns(returns)
    if not isinstance(horizon_days, int) or isinstance(horizon_days, bool) or horizon_days < 1:
        raise ValueError("horizon_days must be a positive integer")
    if horizon_days > observations.size:
        raise ValueError("horizon_days cannot exceed the number of observations")
    if (observations < -1).any():
        raise ValueError("simple returns cannot be less than -1")

    windows = np.lib.stride_tricks.sliding_window_view(observations, horizon_days)
    return np.prod(1.0 + windows, axis=1) - 1.0


def _validate_returns(returns: Iterable[float]) -> np.ndarray:
    observations = np.asarray(list(returns), dtype=float)
    if observations.ndim != 1 or observations.size < 2:
        raise ValueError("returns must contain at least two observations")
    if not np.isfinite(observations).all():
        raise ValueError("returns must contain only finite values")
    return observations


def _validate_risk_parameters(confidence: float, portfolio_value: float) -> None:
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if portfolio_value <= 0:
        raise ValueError("portfolio_value must be positive")
