"""Descriptive analytics used before selecting a risk model."""

import numpy as np
import pandas as pd


def annualized_volatility(returns: pd.Series, *, periods_per_year: int = 252) -> float:
    """Calculate annualized sample volatility from periodic returns."""
    _validate_series(returns)
    if periods_per_year < 1:
        raise ValueError("periods_per_year must be positive")
    return float(returns.std(ddof=1) * np.sqrt(periods_per_year))


def rolling_annualized_volatility(
    returns: pd.Series, *, window: int = 21, periods_per_year: int = 252
) -> pd.Series:
    """Calculate annualized volatility over a rolling observation window."""
    _validate_series(returns)
    if window < 2:
        raise ValueError("window must be at least 2")
    if periods_per_year < 1:
        raise ValueError("periods_per_year must be positive")
    return returns.rolling(window).std(ddof=1) * np.sqrt(periods_per_year)


def drawdown_series(returns: pd.Series) -> pd.Series:
    """Calculate percentage drawdown from the running wealth peak."""
    _validate_series(returns)
    wealth = (1 + returns).cumprod()
    return wealth / wealth.cummax() - 1


def descriptive_statistics(returns: pd.Series) -> pd.Series:
    """Return statistics that reveal volatility and non-normal tail behavior."""
    _validate_series(returns)
    return pd.Series(
        {
            "observations": float(returns.size),
            "daily_mean": float(returns.mean()),
            "daily_volatility": float(returns.std(ddof=1)),
            "annualized_volatility": annualized_volatility(returns),
            "skewness": float(returns.skew()),
            "excess_kurtosis": float(returns.kurt()),
            "minimum_return": float(returns.min()),
            "maximum_return": float(returns.max()),
            "maximum_drawdown": float(drawdown_series(returns).min()),
        },
        name="value",
    )


def worst_returns(returns: pd.Series, *, count: int = 10) -> pd.Series:
    """Return the worst observations in ascending order."""
    _validate_series(returns)
    if count < 1:
        raise ValueError("count must be positive")
    return returns.nsmallest(count)


def _validate_series(returns: pd.Series) -> None:
    if not isinstance(returns, pd.Series) or returns.size < 2:
        raise ValueError("returns must be a pandas Series with at least two observations")
    if returns.isna().any() or not np.isfinite(returns.to_numpy(dtype=float)).all():
        raise ValueError("returns must contain only finite values")
