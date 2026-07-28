"""Milestone 1: calculate risk for the real-data reference portfolio."""

import json
from pathlib import Path

from quant_risk_lab import historical_expected_shortfall, historical_var, parametric_var
from quant_risk_lab.data import download_adjusted_close
from quant_risk_lab.portfolio import portfolio_returns, simple_returns

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "example_portfolio.json"


def main() -> None:
    configuration = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    weights = configuration["weights"]
    portfolio_value = float(configuration["portfolio_value"])

    prices = download_adjusted_close(list(weights), start="2015-01-01")
    returns = portfolio_returns(simple_returns(prices), weights)

    print(f"Portfolio: {configuration['name']}")
    print(f"Observations: {len(returns):,}")
    print(f"Period: {returns.index.min().date()} to {returns.index.max().date()}")
    for confidence in (0.95, 0.99):
        historical = historical_var(returns, confidence=confidence, portfolio_value=portfolio_value)
        expected_shortfall = historical_expected_shortfall(
            returns, confidence=confidence, portfolio_value=portfolio_value
        )
        parametric = parametric_var(returns, confidence=confidence, portfolio_value=portfolio_value)
        print(
            f"{confidence:.0%}: historical VaR={historical:,.2f}, "
            f"historical ES={expected_shortfall:,.2f}, parametric VaR={parametric:,.2f}"
        )


if __name__ == "__main__":
    main()
