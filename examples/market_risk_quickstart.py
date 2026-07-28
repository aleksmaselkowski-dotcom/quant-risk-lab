"""Minimal executable market-risk example."""

from quant_risk_lab import parametric_var

daily_returns = [-0.012, 0.004, -0.006, 0.009, -0.003, 0.005, -0.008, 0.011]
value_at_risk = parametric_var(daily_returns, confidence=0.99, portfolio_value=100_000)

print(f"One-day 99% parametric VaR: {value_at_risk:,.2f}")
