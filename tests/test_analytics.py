import numpy as np
import pandas as pd
import pytest

from quant_risk_lab.analytics import (
    annualized_volatility,
    descriptive_statistics,
    drawdown_series,
    rolling_annualized_volatility,
    worst_returns,
)


@pytest.fixture
def returns() -> pd.Series:
    return pd.Series([0.10, -0.20, 0.05, -0.02], index=pd.date_range("2026-01-01", periods=4))


def test_annualized_volatility_uses_sample_standard_deviation(returns: pd.Series) -> None:
    assert annualized_volatility(returns) == pytest.approx(returns.std(ddof=1) * np.sqrt(252))


def test_rolling_volatility_preserves_index(returns: pd.Series) -> None:
    result = rolling_annualized_volatility(returns, window=2)
    assert result.index.equals(returns.index)
    assert result.isna().sum() == 1


def test_drawdown_tracks_loss_from_previous_peak(returns: pd.Series) -> None:
    result = drawdown_series(returns)
    assert result.iloc[0] == pytest.approx(0.0)
    assert result.iloc[1] == pytest.approx(-0.20)


def test_descriptive_statistics_contains_tail_diagnostics(returns: pd.Series) -> None:
    result = descriptive_statistics(returns)
    assert result["observations"] == 4
    assert "skewness" in result
    assert "excess_kurtosis" in result
    assert result["maximum_drawdown"] < 0


def test_worst_returns_orders_losses(returns: pd.Series) -> None:
    result = worst_returns(returns, count=2)
    assert result.tolist() == [-0.20, -0.02]


@pytest.mark.parametrize(
    "function, kwargs",
    [
        (annualized_volatility, {"periods_per_year": 0}),
        (rolling_annualized_volatility, {"window": 1}),
        (worst_returns, {"count": 0}),
    ],
)
def test_analytics_reject_invalid_parameters(function, kwargs, returns: pd.Series) -> None:
    with pytest.raises(ValueError):
        function(returns, **kwargs)


def test_analytics_reject_invalid_return_series() -> None:
    with pytest.raises(ValueError):
        drawdown_series(pd.Series([0.01]))
    with pytest.raises(ValueError, match="finite"):
        drawdown_series(pd.Series([0.01, np.nan]))
