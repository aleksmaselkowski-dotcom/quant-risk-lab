# Market Risk Engine — model specification v0.1

## Business question

How large can the one-day loss of a long-only multi-asset portfolio be under normal and stressed market conditions?

## Initial model scope

- Real adjusted daily closing prices for liquid ETFs
- USD base currency and an initial portfolio value of USD 1,000,000
- Daily-rebalanced constant weights
- One-day horizon
- Confidence levels of 95% and 99%
- 252-observation estimation window in later rolling analysis
- Historical VaR and Historical Expected Shortfall as the first models
- Parametric normal VaR retained as a benchmark

## Reference portfolio

The stable reference portfolio is stored in `config/example_portfolio.json`. It is intentionally multi-asset and is not presented as an optimal or recommended investment portfolio.

## Data policy

Production analysis uses real market observations. Automated tests use deterministic synthetic data because tests must remain fast, reproducible, and independent of an external provider. Raw downloaded data is not committed to Git.

## Key assumptions

- Historical observations are informative about near-term risk.
- Historical simulation assigns equal weight to every observation.
- The initial portfolio is rebalanced daily to constant weights.
- Liquidity, taxes, transaction costs, FX conversion, and intraday moves are excluded in v0.1.
- Parametric VaR assumes IID normally distributed portfolio returns.

## Known limitations

Historical VaR cannot generate unseen events and is highly sensitive to the estimation window. Parametric VaR tends to underestimate heavy tails and changing volatility. VaR does not describe the severity of losses beyond its threshold; Expected Shortfall is included for that reason.

## Acceptance criteria for milestone 1

- Market prices can be acquired through one isolated provider function.
- Price and weight validation fails loudly on incomplete inputs.
- Portfolio daily returns are reproducible.
- Historical VaR and Expected Shortfall return positive monetary losses.
- Core calculations have deterministic unit tests.
