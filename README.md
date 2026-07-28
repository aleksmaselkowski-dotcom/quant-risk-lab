# Quantitative Risk Lab

An applied learning laboratory for quantitative finance and financial risk management. The repository connects theory, reproducible Python implementations, tests, notebooks, and portfolio-ready reports.

## Why a monorepo?

The modules share data conventions, risk metrics, testing standards, and documentation. A monorepo keeps those foundations consistent while the lab is young. A module can be extracted into its own repository later when it becomes an independent application, library, or research paper.

## Modules

| Module | Initial outcome |
|---|---|
| Foundations | Returns, compounding, data conventions |
| Statistics | Estimation, distributions, hypothesis tests |
| Time series | Stationarity, ARIMA, volatility models |
| Market risk | VaR, Expected Shortfall, stress testing |
| Portfolio risk | Diversification, factor and marginal risk |
| Credit risk | PD, LGD, EAD and structural models |
| Liquidity risk | Spreads, liquidation costs and horizons |
| Model risk | Validation, backtesting and model governance |
| Fixed income risk | Duration, convexity and curve risk |
| Derivatives risk | Pricing, Greeks and scenario analysis |
| Machine learning for risk | Leakage-safe predictive risk models |
| Regulatory risk | Basel concepts and capital measures |
| Capstone | Integrated portfolio risk platform |

See [docs/roadmap.md](docs/roadmap.md) for the sequence and deliverables.

## Quick start

Requires Python 3.11 or newer.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -e ".[dev]"
pre-commit install
pytest
```

Run the example:

```bash
python examples/market_risk_quickstart.py
```

Run the interactive dashboard:

```bash
python -m pip install -e ".[dashboard]"
python -m streamlit run dashboard/app.py
```

The dashboard includes:

- an as-of-date time machine that prevents look-ahead bias;
- editable, automatically normalized portfolio weights;
- Historical, Parametric, Monte Carlo, and sqrt-time VaR comparison;
- rolling VaR backtests with Kupiec coverage and Christoffersen independence tests;
- horizon and estimation-window sensitivity analysis;
- Marginal and Component VaR attribution with correlation diagnostics;
- distribution, drawdown, volatility-regime, and normality diagnostics.

## Quality checks

```bash
ruff check .
ruff format --check .
pytest --cov=quant_risk_lab
```

## Repository map

```text
quant-risk-lab/
├── src/quant_risk_lab/       reusable Python library
├── modules/                  learning tracks and project briefs
├── notebooks/                reproducible exploration
├── examples/                 small executable examples
├── tests/                    automated tests
├── docs/                     architecture and contribution guides
└── .github/workflows/        continuous integration
```

## Project standard

Every substantial project should include a question, mathematical assumptions, data provenance, leakage controls, implementation, tests, benchmarks, limitations, and a concise result suitable for a recruiter or risk professional.

## Status

Market Risk Engine v0.1 includes VaR/ES model comparison, rolling backtesting,
risk attribution, horizon analysis, diagnostics, and an interactive dashboard.

## License

Code is licensed under the [MIT License](LICENSE). Third-party datasets retain their original terms and should not be committed unless redistribution is permitted.
