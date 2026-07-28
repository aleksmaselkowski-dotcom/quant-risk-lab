# Market Risk Engine

The first portfolio project measures one-day risk for a stable multi-asset ETF portfolio using real adjusted market prices.

## Milestone 1 — current

- [x] Reference portfolio and model specification
- [x] Price, weight, and return validation
- [x] Historical VaR
- [x] Historical Expected Shortfall
- [x] Parametric VaR benchmark
- [x] Deterministic unit tests
- [x] Interactive exploratory analysis notebook
- [x] Rolling one-day VaR without look-ahead bias
- [x] Breach identification and Kupiec coverage test
- [ ] Christoffersen independence test

Run the real-data example after installing the project:

```bash
python examples/market_risk_milestone_1.py
```

## Later milestones

- Volatility scaling refinements
- Monte Carlo VaR
- Marginal and component VaR
- Kupiec and Christoffersen backtesting
- Crisis-period comparison
- Streamlit dashboard and model comparison report

The formal assumptions and limitations are documented in `docs/market-risk-engine-specification.md`.
