# Quantitative Risk Lab

[![CI](https://github.com/aleksmaselkowski-dotcom/quant-risk-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/aleksmaselkowski-dotcom/quant-risk-lab/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An applied quantitative risk platform for measuring, explaining, and validating portfolio
risk. The project combines a reusable Python library, research notebooks, automated tests,
and an interactive Streamlit dashboard.

![Market Risk Engine overview](docs/images/dashboard/dashboard-overview.png)

## Why this project exists

A risk number is useful only when a decision-maker understands where it comes from, how it
changes under different assumptions, and when the underlying model fails. This project was
built to answer practical questions such as:

- How much could a multi-asset portfolio lose over a selected horizon?
- How sensitive is the result to the confidence level, estimation window, and model choice?
- Do Historical, Parametric, and Monte Carlo VaR tell the same risk story?
- Does a VaR model produce the expected number of breaches, and are those breaches independent?
- Which positions contribute the most to portfolio risk?
- Is the normal-distribution assumption credible for the observed return series?

The current milestone focuses on **market risk** for a reference portfolio of liquid ETFs.
The wider repository is designed to grow into an integrated quantitative risk laboratory.

## Market Risk Engine

| Capability | Decision supported |
|---|---|
| Historical, Parametric, and Monte Carlo VaR | Compare tail-loss estimates under different distribution assumptions |
| Expected Shortfall | Measure the average severity of losses beyond VaR |
| Rolling backtesting | Evaluate whether one-day VaR forecasts provide correct coverage |
| Kupiec and Christoffersen tests | Test breach frequency and independence |
| Marginal and Component VaR | Identify how positions affect total portfolio risk |
| Horizon scaling | Compare empirical multi-day risk with the square-root-of-time shortcut |
| Distribution diagnostics | Inspect skewness, excess kurtosis, drawdowns, and normal Q-Q behavior |
| As-of-date controls | Explore historical model states without look-ahead bias |

## Example findings

The included reference portfolio and dashboard illustrate why model comparison matters. In one
sample snapshot at 99% confidence, Historical VaR and ES were materially higher than their
Gaussian counterparts because the observed return distribution contained fat tails.

| Method | VaR | Expected Shortfall |
|---|---:|---:|
| Historical | $24,258 | $35,093 |
| Parametric normal | $19,934 | $22,908 |
| Monte Carlo normal | $20,085 | $23,104 |

The rolling Historical VaR backtest also produced an important validation result:

- **36 observed breaches** versus **26.53 expected breaches** at 99% confidence;
- Kupiec p-value of approximately **0.080**, so unconditional coverage was not rejected at 5%;
- Christoffersen p-value of approximately **0.001**, so breach independence was rejected.

This demonstrates a central model-risk lesson: a VaR model can have a broadly acceptable total
breach count while still failing because losses cluster during stressed periods.

> Results are illustrative and change with the portfolio, date range, market data, confidence
> level, estimation window, and modeling assumptions.

## Interactive dashboard

The Streamlit interface allows users to change assumptions and observe how the risk profile
responds. It includes editable portfolio weights, an as-of-date time machine, confidence and
horizon controls, rolling windows, and cross-model comparisons.

| Rolling VaR validation | Horizon sensitivity |
|---|---|
| ![Rolling VaR backtesting](docs/images/dashboard/dashboard-var-backtesting.png) | ![VaR horizon scaling](docs/images/dashboard/dashboard-horizon-scaling.png) |

| Risk attribution | Model diagnostics |
|---|---|
| ![Risk attribution](docs/images/dashboard/dashboard-risk-attribution.png) | ![Model diagnostics](docs/images/dashboard/dashboard-model-diagnostics.png) |

## Methodology

The engine follows a reproducible workflow:

1. Download adjusted closing prices for the selected assets.
2. Calculate daily asset returns and aggregate them using portfolio weights.
3. Estimate risk using Historical, Parametric, or Monte Carlo methods.
4. Convert returns into portfolio P&L using the selected portfolio value.
5. Backtest rolling one-day forecasts without using future information.
6. Validate coverage and independence statistically.
7. Attribute portfolio VaR to individual positions.
8. Present results together with assumptions, diagnostics, and limitations.

```mermaid
flowchart LR
    A[Market data] --> B[Return pipeline]
    B --> C[Portfolio P&L]
    C --> D[VaR and ES models]
    D --> E[Backtesting]
    D --> F[Risk attribution]
    D --> G[Horizon analysis]
    E --> H[Interactive dashboard]
    F --> H
    G --> H
```

## Quick start

### Prerequisites

- Python 3.11 or newer
- Git
- Internet access for downloading market data

### Installation

```bash
git clone https://github.com/aleksmaselkowski-dotcom/quant-risk-lab.git
cd quant-risk-lab
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS or Linux
source .venv/bin/activate
```

Install the project and dashboard:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dashboard]"
```

Run the dashboard:

```bash
python -m streamlit run dashboard/app.py
```

Run the small library example:

```bash
python examples/market_risk_quickstart.py
```

## Development and quality checks

Install all development and dashboard dependencies:

```bash
python -m pip install -e ".[dev,dashboard]"
pre-commit install
```

Run the same checks used by CI:

```bash
ruff check .
ruff format --check .
pytest --cov=quant_risk_lab --cov-report=term-missing
```

GitHub Actions runs linting, formatting, and the complete test suite on Python 3.11, 3.12,
and 3.13 for every push and pull request to `main`.

## Repository structure

```text
quant-risk-lab/
├── dashboard/                  Streamlit application and chart layer
├── docs/                       Architecture, specification, roadmap, and images
├── examples/                   Small executable examples
├── modules/                    Planned quantitative-risk learning tracks
├── notebooks/                  Reproducible analyses and interpretation exercises
├── src/quant_risk_lab/         Reusable calculation and validation library
├── tests/                      Unit and dashboard tests
├── .github/workflows/          Continuous integration
└── pyproject.toml              Package metadata and tool configuration
```

Detailed design notes are available in:

- [Market Risk Engine specification](docs/market-risk-engine-specification.md)
- [Architecture](docs/architecture.md)
- [Development guide](docs/development.md)
- [Project roadmap](docs/roadmap.md)

## Model limitations

- Market data is downloaded from Yahoo Finance through `yfinance`; it is suitable for learning
  and prototyping, not production valuation or official risk reporting.
- Gaussian Parametric VaR and the current Monte Carlo model assume normally distributed returns
  and can underestimate fat-tail and volatility-clustering risk.
- Historical estimates depend heavily on the selected sample and may omit shocks that have not
  occurred within the estimation window.
- VaR gives a loss threshold, not the magnitude of losses beyond that threshold; Expected
  Shortfall should be considered alongside it.
- Marginal VaR is a local approximation and should be recalculated after material portfolio
  changes.
- Square-root-of-time scaling assumes independent, identically distributed returns and linear
  exposure. It can be misleading for clustered volatility and nonlinear instruments.
- The reference portfolio uses liquid ETFs and does not yet model transaction costs, liquidity
  constraints, options, or intraday risk.

## Roadmap

- [x] Market Risk Engine: VaR, ES, rolling backtesting, attribution, and diagnostics
- [x] Interactive dashboard and as-of-date analysis
- [ ] Historical and hypothetical stress-testing engine
- [ ] Portfolio risk and factor decomposition
- [ ] Options risk and Greeks engine
- [ ] Yield-curve and interest-rate risk
- [ ] Credit Risk Lab
- [ ] Integrated Risk Management Platform

## Project status

**Market Risk Engine v0.1** is an educational and portfolio project under active development.
It is intended to demonstrate quantitative risk reasoning, reproducible analysis, Python
engineering, and model-validation discipline.

This software is not investment advice and must not be used as the sole basis for trading,
capital allocation, or regulatory reporting.

## License

Code is licensed under the [MIT License](LICENSE). Third-party datasets retain their original
terms and should not be committed unless redistribution is permitted.
