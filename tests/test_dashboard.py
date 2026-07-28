import numpy as np
import pandas as pd
import pytest

from dashboard.app import (
    attribution_figure,
    horizon_figure,
    loss_distribution_figure,
    risk_comparison,
)
from dashboard.calculations import (
    normalize_weight_table,
    resolve_as_of_date,
    rolling_backtest_comparison,
    sensitivity_table,
)
from quant_risk_lab.portfolio import portfolio_returns


def _asset_returns() -> pd.DataFrame:
    generator = np.random.default_rng(42)
    observations = generator.multivariate_normal(
        mean=[0.0003, 0.0002, 0.0001],
        cov=[
            [0.000144, 0.000060, -0.000010],
            [0.000060, 0.000100, 0.000005],
            [-0.000010, 0.000005, 0.000064],
        ],
        size=756,
    )
    return pd.DataFrame(
        observations,
        index=pd.bdate_range("2023-01-02", periods=756),
        columns=["SPY", "QQQ", "TLT"],
    )


def test_risk_comparison_returns_all_models_and_loss_samples() -> None:
    weights = {"SPY": 0.5, "QQQ": 0.3, "TLT": 0.2}
    returns = portfolio_returns(_asset_returns(), weights)

    summary, historical_losses, simulated_losses = risk_comparison(
        returns,
        confidence=0.99,
        portfolio_value=1_000_000,
        horizon_days=10,
        simulations=10_000,
    )

    assert list(summary.index) == [
        "Historical",
        "Parametric normal",
        "Monte Carlo normal",
        "Sqrt-time shortcut",
    ]
    assert len(historical_losses) == len(returns) - 10 + 1
    assert len(simulated_losses) == 10_000
    assert summary.loc["Historical", "ES (USD)"] >= summary.loc["Historical", "VaR (USD)"]
    assert (
        summary.loc["Monte Carlo normal", "ES (USD)"]
        >= summary.loc["Monte Carlo normal", "VaR (USD)"]
    )
    assert np.isnan(summary.loc["Sqrt-time shortcut", "ES (USD)"])


def test_dashboard_figures_have_expected_outputs() -> None:
    weights = {"SPY": 0.5, "QQQ": 0.3, "TLT": 0.2}
    asset_returns = _asset_returns()
    returns = portfolio_returns(asset_returns, weights)
    summary, historical_losses, simulated_losses = risk_comparison(
        returns,
        confidence=0.99,
        portfolio_value=1_000_000,
        horizon_days=1,
        simulations=10_000,
    )

    distribution = loss_distribution_figure(historical_losses, simulated_losses, summary)
    term_structure, horizon_table = horizon_figure(
        returns,
        confidence=0.99,
        portfolio_value=1_000_000,
    )
    attribution, attribution_table, portfolio_var = attribution_figure(
        asset_returns,
        weights,
        confidence=0.99,
        portfolio_value=1_000_000,
    )

    assert len(distribution.data) == 2
    assert len(distribution.layout.shapes) == 3
    assert len(term_structure.data) == 3
    assert list(horizon_table.index) == [1, 5, 10, 20]
    assert len(attribution.data) == 2
    assert attribution_table["Risk share"].sum() == pytest.approx(1.0)
    assert attribution_table["Component VaR (USD)"].sum() == pytest.approx(portfolio_var)


def test_weight_editor_values_are_normalized() -> None:
    table = pd.DataFrame({"Ticker": ["SPY", "QQQ", "TLT"], "Weight (%)": [40.0, 40.0, 40.0]})

    weights, raw_total = normalize_weight_table(table)

    assert raw_total == pytest.approx(120.0)
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights["SPY"] == pytest.approx(1 / 3)


def test_as_of_date_resolves_to_previous_trading_day() -> None:
    index = pd.bdate_range("2026-01-01", "2026-01-09")

    result = resolve_as_of_date(index, pd.Timestamp("2026-01-04"))

    assert result == pd.Timestamp("2026-01-02")


def test_rolling_dashboard_backtest_compares_both_models() -> None:
    weights = {"SPY": 0.5, "QQQ": 0.3, "TLT": 0.2}
    returns = portfolio_returns(_asset_returns(), weights)

    frames, results = rolling_backtest_comparison(
        returns,
        confidence=0.99,
        portfolio_value=1_000_000,
        window=252,
    )

    assert set(frames) == {"Historical", "Parametric"}
    assert list(results.index) == ["Historical", "Parametric"]
    assert all(len(frame) == len(returns) - 252 for frame in frames.values())
    assert results["Kupiec p-value"].between(0, 1).all()
    assert results["Christoffersen p-value"].between(0, 1).all()


def test_sensitivity_table_changes_only_with_available_past_samples() -> None:
    weights = {"SPY": 0.5, "QQQ": 0.3, "TLT": 0.2}
    returns = portfolio_returns(_asset_returns(), weights)

    result = sensitivity_table(
        returns,
        portfolio_value=1_000_000,
        horizon_days=5,
        windows=(126, 252, 504, 756),
        confidences=(0.95, 0.99),
    )

    assert set(result["Window"]) == {126, 252, 504, 756}
    assert set(result["Confidence"]) == {0.95, 0.99}
    assert set(result["Method"]) == {"Historical", "Parametric"}
    assert (result["VaR (USD)"] > 0).all()
