import numpy as np
import pandas as pd
import pytest

from quant_risk_lab.backtesting import (
    christoffersen_independence,
    kupiec_unconditional_coverage,
    rolling_var_forecast,
    var_backtest_frame,
)


@pytest.fixture
def returns() -> pd.Series:
    return pd.Series(
        [-0.01, 0.02, -0.03, 0.01, -0.02, 0.03],
        index=pd.date_range("2026-01-01", periods=6),
    )


def test_rolling_forecast_starts_after_estimation_window(returns: pd.Series) -> None:
    result = rolling_var_forecast(returns, method="historical", window=3, confidence=0.95)
    assert result.index.equals(returns.index[3:])
    assert len(result) == 3


def test_rolling_forecast_does_not_use_current_return(returns: pd.Series) -> None:
    original = rolling_var_forecast(returns, method="parametric", window=3, confidence=0.95)
    changed = returns.copy()
    changed.iloc[3] = -0.90
    changed_forecast = rolling_var_forecast(changed, method="parametric", window=3, confidence=0.95)
    assert changed_forecast.iloc[0] == pytest.approx(original.iloc[0])


def test_backtest_marks_loss_above_var_as_breach(returns: pd.Series) -> None:
    forecasts = pd.Series([0.015, 0.015, 0.015], index=returns.index[3:])
    result = var_backtest_frame(returns, forecasts, portfolio_value=100)
    assert result["breach"].tolist() == [False, True, False]


def test_kupiec_result_reports_coverage() -> None:
    breaches = pd.Series([True] * 2 + [False] * 98)
    result = kupiec_unconditional_coverage(breaches, confidence=0.99)
    assert result.observations == 100
    assert result.breaches == 2
    assert result.expected_breaches == pytest.approx(1.0)
    assert 0 <= result.p_value <= 1


def test_kupiec_handles_zero_breaches() -> None:
    result = kupiec_unconditional_coverage(pd.Series([False] * 100), confidence=0.99)
    assert np.isfinite(result.likelihood_ratio)
    assert np.isfinite(result.p_value)


def test_christoffersen_detects_clustered_breaches() -> None:
    independent_like = pd.Series(([False] * 19 + [True]) * 10)
    clustered = pd.Series([False] * 190 + [True] * 10)

    independent_result = christoffersen_independence(independent_like)
    clustered_result = christoffersen_independence(clustered)

    assert independent_result.breach_probability_after_breach == 0.0
    assert clustered_result.breach_probability_after_breach > 0.8
    assert clustered_result.p_value < independent_result.p_value
    assert clustered_result.reject_independence_at_5_percent


def test_christoffersen_transition_counts() -> None:
    result = christoffersen_independence(pd.Series([False, False, True, True, False]))
    assert result.no_breach_after_no_breach == 1
    assert result.breach_after_no_breach == 1
    assert result.breach_after_breach == 1
    assert result.no_breach_after_breach == 1


def test_christoffersen_requires_two_complete_observations() -> None:
    with pytest.raises(ValueError, match="at least two"):
        christoffersen_independence(pd.Series([False]))


@pytest.mark.parametrize("method", ["historical", "parametric"])
def test_both_supported_forecast_methods(returns: pd.Series, method: str) -> None:
    result = rolling_var_forecast(returns, method=method, window=3)
    assert (result >= 0).all()


def test_backtesting_rejects_invalid_inputs(returns: pd.Series) -> None:
    with pytest.raises(ValueError, match="method"):
        rolling_var_forecast(returns, method="monte-carlo", window=3)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="window"):
        rolling_var_forecast(returns, method="historical", window=len(returns))
    with pytest.raises(ValueError, match="forecasts"):
        var_backtest_frame(returns, pd.Series(dtype=float))
    with pytest.raises(ValueError, match="breaches"):
        kupiec_unconditional_coverage(pd.Series(dtype=bool))
