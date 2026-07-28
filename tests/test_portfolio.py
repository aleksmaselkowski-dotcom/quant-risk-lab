import pandas as pd
import pytest

from quant_risk_lab.portfolio import portfolio_returns, simple_returns, validate_weights


def test_validate_weights_accepts_a_long_only_fully_invested_portfolio() -> None:
    result = validate_weights({"SPY": 0.6, "TLT": 0.4})
    assert result.to_dict() == {"SPY": 0.6, "TLT": 0.4}


@pytest.mark.parametrize(
    "weights",
    [{}, {"SPY": 0.7, "TLT": 0.4}, {"SPY": 1.1, "TLT": -0.1}],
)
def test_validate_weights_rejects_invalid_portfolios(weights: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        validate_weights(weights)


def test_prices_to_portfolio_returns() -> None:
    prices = pd.DataFrame(
        {"SPY": [100.0, 110.0, 99.0], "TLT": [100.0, 100.0, 110.0]},
        index=pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"]),
    )
    asset_returns = simple_returns(prices)
    result = portfolio_returns(asset_returns, {"SPY": 0.6, "TLT": 0.4})
    assert result.iloc[0] == pytest.approx(0.06)
    assert result.iloc[1] == pytest.approx(-0.02)


def test_portfolio_returns_rejects_ticker_mismatch() -> None:
    returns = pd.DataFrame({"SPY": [0.01], "TLT": [0.02]})
    with pytest.raises(ValueError, match="ticker mismatch"):
        portfolio_returns(returns, {"SPY": 0.5, "GLD": 0.5})


@pytest.mark.parametrize(
    "prices",
    [
        pd.DataFrame(),
        pd.DataFrame({"SPY": [100.0, float("nan")]}),
        pd.DataFrame({"SPY": [100.0, 0.0]}),
    ],
)
def test_simple_returns_rejects_invalid_prices(prices: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        simple_returns(prices)


def test_simple_returns_rejects_duplicate_dates() -> None:
    prices = pd.DataFrame({"SPY": [100.0, 101.0]}, index=["2026-01-01", "2026-01-01"])
    with pytest.raises(ValueError, match="duplicate"):
        simple_returns(prices)
