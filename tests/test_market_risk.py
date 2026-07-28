import numpy as np
import pytest

from quant_risk_lab import (
    historical_expected_shortfall,
    historical_var,
    monte_carlo_var_expected_shortfall,
    overlapping_compounded_returns,
    parametric_expected_shortfall,
    parametric_var,
)


def test_parametric_var_returns_positive_monetary_loss() -> None:
    returns = np.array([-0.02, -0.01, 0.0, 0.01, 0.02])
    result = parametric_var(returns, confidence=0.95, portfolio_value=1_000_000)
    assert result == pytest.approx(26_008.75, rel=1e-4)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"confidence": 1.0}, "confidence"),
        ({"portfolio_value": 0.0}, "portfolio_value"),
        ({"horizon_days": 0}, "horizon_days"),
    ],
)
def test_parametric_var_rejects_invalid_parameters(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parametric_var([0.01, -0.01], **kwargs)


def test_parametric_var_rejects_invalid_returns() -> None:
    with pytest.raises(ValueError, match="at least two"):
        parametric_var([0.01])
    with pytest.raises(ValueError, match="finite"):
        parametric_var([0.01, np.nan])


def test_historical_var_uses_the_lower_return_quantile() -> None:
    returns = [-0.10, -0.04, -0.02, 0.00, 0.03]
    result = historical_var(returns, confidence=0.80, portfolio_value=100_000)
    assert result == pytest.approx(5_200.0)


def test_expected_shortfall_is_at_least_as_large_as_var() -> None:
    returns = [-0.10, -0.04, -0.02, 0.00, 0.03]
    value_at_risk = historical_var(returns, confidence=0.80, portfolio_value=100_000)
    expected_shortfall = historical_expected_shortfall(
        returns, confidence=0.80, portfolio_value=100_000
    )
    assert expected_shortfall == pytest.approx(10_000.0)
    assert expected_shortfall >= value_at_risk


def test_parametric_expected_shortfall_exceeds_parametric_var() -> None:
    returns = np.array([-0.03, -0.01, 0.00, 0.01, 0.02, 0.025])
    value_at_risk = parametric_var(returns, confidence=0.99, portfolio_value=1_000_000)
    expected_shortfall = parametric_expected_shortfall(
        returns, confidence=0.99, portfolio_value=1_000_000
    )
    assert expected_shortfall > value_at_risk


def test_monte_carlo_is_reproducible_and_returns_the_loss_distribution() -> None:
    returns = np.array([-0.02, -0.01, 0.0, 0.01, 0.02])
    first = monte_carlo_var_expected_shortfall(
        returns, confidence=0.99, portfolio_value=1_000_000, simulations=10_000, random_seed=7
    )
    second = monte_carlo_var_expected_shortfall(
        returns, confidence=0.99, portfolio_value=1_000_000, simulations=10_000, random_seed=7
    )
    assert first.value_at_risk == second.value_at_risk
    assert first.expected_shortfall == second.expected_shortfall
    assert np.array_equal(first.simulated_losses, second.simulated_losses)
    assert len(first.simulated_losses) == 10_000
    assert first.expected_shortfall >= first.value_at_risk


def test_normal_monte_carlo_converges_to_parametric_risk() -> None:
    rng = np.random.default_rng(123)
    returns = rng.normal(0.0003, 0.012, size=2_000)
    parametric_value = parametric_var(returns, confidence=0.99, portfolio_value=1_000_000)
    simulation = monte_carlo_var_expected_shortfall(
        returns,
        confidence=0.99,
        portfolio_value=1_000_000,
        simulations=250_000,
        random_seed=123,
    )
    assert simulation.value_at_risk == pytest.approx(parametric_value, rel=0.02)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"simulations": 99}, "simulations"),
        ({"simulations": 1_000.0}, "simulations"),
        ({"random_seed": -1}, "random_seed"),
        ({"random_seed": 1.5}, "random_seed"),
        ({"horizon_days": 0}, "horizon_days"),
    ],
)
def test_monte_carlo_rejects_invalid_parameters(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        monte_carlo_var_expected_shortfall([0.01, -0.01], **kwargs)


def test_overlapping_compounded_returns_preserves_one_day_returns() -> None:
    returns = np.array([0.01, -0.02, 0.03])
    result = overlapping_compounded_returns(returns, horizon_days=1)
    assert result == pytest.approx(returns)


def test_overlapping_compounded_returns_compounds_each_available_window() -> None:
    result = overlapping_compounded_returns([0.10, 0.20, -0.10], horizon_days=2)
    assert result == pytest.approx([0.32, 0.08])


@pytest.mark.parametrize("horizon_days", [0, -1, 1.5, True])
def test_overlapping_compounded_returns_rejects_invalid_horizon(horizon_days: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        overlapping_compounded_returns([0.01, -0.01], horizon_days=horizon_days)  # type: ignore[arg-type]


def test_overlapping_compounded_returns_rejects_too_long_horizon() -> None:
    with pytest.raises(ValueError, match="cannot exceed"):
        overlapping_compounded_returns([0.01, -0.01], horizon_days=3)


def test_overlapping_compounded_returns_rejects_impossible_simple_return() -> None:
    with pytest.raises(ValueError, match="less than -1"):
        overlapping_compounded_returns([0.01, -1.01], horizon_days=1)
