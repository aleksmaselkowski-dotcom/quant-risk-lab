"""Rolling forecasts and statistical backtests for market-risk models."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy.special import xlogy
from scipy.stats import chi2

from quant_risk_lab.market_risk import historical_var, parametric_var

VarMethod = Literal["historical", "parametric"]


@dataclass(frozen=True)
class KupiecResult:
    """Result of the unconditional-coverage likelihood-ratio test."""

    observations: int
    breaches: int
    expected_breaches: float
    breach_rate: float
    expected_rate: float
    likelihood_ratio: float
    p_value: float

    @property
    def reject_at_5_percent(self) -> bool:
        """Whether unconditional coverage is rejected at the 5% level."""
        return self.p_value < 0.05


@dataclass(frozen=True)
class ChristoffersenResult:
    """Result of the first-order independence likelihood-ratio test."""

    no_breach_after_no_breach: int
    breach_after_no_breach: int
    no_breach_after_breach: int
    breach_after_breach: int
    breach_probability_after_no_breach: float
    breach_probability_after_breach: float
    likelihood_ratio: float
    p_value: float

    @property
    def reject_independence_at_5_percent(self) -> bool:
        """Whether independence is rejected at the 5% level."""
        return self.p_value < 0.05


def rolling_var_forecast(
    returns: pd.Series,
    *,
    method: VarMethod,
    window: int = 252,
    confidence: float = 0.99,
    portfolio_value: float = 1.0,
) -> pd.Series:
    """Forecast one-day VaR using only observations available before each day.

    A forecast indexed by date ``t`` uses returns from ``t-window`` through
    ``t-1``. The current return is never used to forecast its own risk.
    """
    _validate_backtest_inputs(returns, window, confidence, portfolio_value)
    if method not in ("historical", "parametric"):
        raise ValueError("method must be 'historical' or 'parametric'")

    estimator = historical_var if method == "historical" else parametric_var
    forecasts = [
        estimator(
            returns.iloc[position - window : position],
            confidence=confidence,
            portfolio_value=portfolio_value,
        )
        for position in range(window, len(returns))
    ]
    return pd.Series(
        forecasts,
        index=returns.index[window:],
        name=f"{method}_var_{confidence:.3f}",
        dtype=float,
    )


def var_backtest_frame(
    returns: pd.Series,
    forecasts: pd.Series,
    *,
    portfolio_value: float = 1.0,
) -> pd.DataFrame:
    """Align realized one-day losses with forecasts and mark VaR breaches."""
    if portfolio_value <= 0:
        raise ValueError("portfolio_value must be positive")
    if forecasts.empty or forecasts.isna().any() or (forecasts < 0).any():
        raise ValueError("forecasts must be non-empty, complete, and non-negative")
    aligned_returns = returns.reindex(forecasts.index)
    if aligned_returns.isna().any():
        raise ValueError("returns do not cover all forecast dates")
    result = pd.DataFrame(
        {
            "return": aligned_returns,
            "actual_loss": -portfolio_value * aligned_returns,
            "var": forecasts,
        }
    )
    result["breach"] = result["actual_loss"] > result["var"]
    return result


def kupiec_unconditional_coverage(breaches: pd.Series, *, confidence: float = 0.99) -> KupiecResult:
    """Test whether the observed breach rate equals ``1 - confidence``.

    The null hypothesis is correct unconditional coverage. A low p-value says
    that the number of breaches is inconsistent with the selected confidence.
    It does not test whether breaches cluster over time.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if breaches.empty or breaches.isna().any():
        raise ValueError("breaches must be non-empty and complete")

    indicators = breaches.astype(bool)
    observations = len(indicators)
    count = int(indicators.sum())
    expected_rate = 1 - confidence
    observed_rate = count / observations

    null_log_likelihood = float(
        xlogy(count, expected_rate) + xlogy(observations - count, 1 - expected_rate)
    )
    alternative_log_likelihood = float(
        xlogy(count, observed_rate) + xlogy(observations - count, 1 - observed_rate)
    )
    likelihood_ratio = max(0.0, -2 * (null_log_likelihood - alternative_log_likelihood))
    p_value = float(chi2.sf(likelihood_ratio, df=1))

    return KupiecResult(
        observations=observations,
        breaches=count,
        expected_breaches=observations * expected_rate,
        breach_rate=observed_rate,
        expected_rate=expected_rate,
        likelihood_ratio=likelihood_ratio,
        p_value=p_value,
    )


def christoffersen_independence(breaches: pd.Series) -> ChristoffersenResult:
    """Test whether today's VaR breach depends on yesterday's breach."""
    if len(breaches) < 2 or breaches.isna().any():
        raise ValueError("breaches must contain at least two complete observations")

    indicators = breaches.astype(bool).to_numpy(dtype=bool)
    previous = indicators[:-1]
    current = indicators[1:]
    n00 = int((~previous & ~current).sum())
    n01 = int((~previous & current).sum())
    n10 = int((previous & ~current).sum())
    n11 = int((previous & current).sum())

    probability_after_zero = _safe_rate(n01, n00 + n01)
    probability_after_one = _safe_rate(n11, n10 + n11)
    unconditional_probability = _safe_rate(n01 + n11, n00 + n01 + n10 + n11)

    independent_log_likelihood = float(
        xlogy(n01 + n11, unconditional_probability)
        + xlogy(n00 + n10, 1 - unconditional_probability)
    )
    conditional_log_likelihood = float(
        xlogy(n01, probability_after_zero)
        + xlogy(n00, 1 - probability_after_zero)
        + xlogy(n11, probability_after_one)
        + xlogy(n10, 1 - probability_after_one)
    )
    likelihood_ratio = max(0.0, -2 * (independent_log_likelihood - conditional_log_likelihood))
    p_value = float(chi2.sf(likelihood_ratio, df=1))

    return ChristoffersenResult(
        no_breach_after_no_breach=n00,
        breach_after_no_breach=n01,
        no_breach_after_breach=n10,
        breach_after_breach=n11,
        breach_probability_after_no_breach=probability_after_zero,
        breach_probability_after_breach=probability_after_one,
        likelihood_ratio=likelihood_ratio,
        p_value=p_value,
    )


def _safe_rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _validate_backtest_inputs(
    returns: pd.Series, window: int, confidence: float, portfolio_value: float
) -> None:
    if not isinstance(returns, pd.Series) or returns.isna().any():
        raise ValueError("returns must be a complete pandas Series")
    if not np.isfinite(returns.to_numpy(dtype=float)).all():
        raise ValueError("returns must be finite")
    if window < 2 or len(returns) <= window:
        raise ValueError("window must be at least 2 and shorter than returns")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if portfolio_value <= 0:
        raise ValueError("portfolio_value must be positive")
