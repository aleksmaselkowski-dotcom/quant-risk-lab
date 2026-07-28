# Development guide

1. Create a branch named `type/short-description`.
2. State the financial question and assumptions before implementation.
3. Put reusable code under `src/quant_risk_lab` and exploratory work in `notebooks`.
4. Add tests for normal cases, boundaries, and invalid data.
5. Run `ruff check .`, `ruff format --check .`, and `pytest --cov=quant_risk_lab`.
6. Keep market data and credentials out of Git.

## Notebook rules

- Restart the kernel and run all cells before committing.
- Fix random seeds and state data retrieval dates.
- Keep outputs small; export large figures to `reports/figures`.
- Explain assumptions, leakage risks, limitations, and economic interpretation.

## Commit style

Use concise imperative messages, for example `Add historical VaR baseline` or `Document yield-curve data provenance`.
