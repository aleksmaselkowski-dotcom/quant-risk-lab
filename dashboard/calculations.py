"""Pure calculation helpers for the interactive Market Risk Engine dashboard."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from quant_risk_lab.backtesting import (
    christoffersen_independence,
    kupiec_unconditional_coverage,
    rolling_var_forecast,
    var_backtest_frame,
)
from quant_risk_lab.market_risk import (
    historical_expected_shortfall,
    historical_var,
    monte_carlo_var_expected_shortfall,
    overlapping_compounded_returns,
    parametric_expected_shortfall,
    parametric_var,
)

MODEL_ORDER = (
    "Historical",
    "Parametric normal",
    "Monte Carlo normal",
    "Sqrt-time shortcut",
)


def normalize_weight_table(table: pd.DataFrame) -> tuple[dict[str, float], float]:
    """Validate and normalize a two-column ticker/weight editor table.

    The editor uses percentage points because they are easier to reason about
    than decimal weights. The returned mapping always sums to one.
    """
    required = {"Ticker", "Weight (%)"}
    if not required.issubset(table.columns):
        raise ValueError("weight table must contain Ticker and Weight (%) columns")

    tickers = table["Ticker"].astype(str).str.strip()
    weights = pd.to_numeric(table["Weight (%)"], errors="coerce")
    if tickers.eq("").any() or tickers.duplicated().any():
        raise ValueError("tickers must be non-empty and unique")
    if weights.isna().any() or not np.isfinite(weights.to_numpy(dtype=float)).all():
        raise ValueError("weights must be finite numbers")
    if (weights < 0).any():
        raise ValueError("weights cannot be negative")

    total = float(weights.sum())
    if total <= 0:
        raise ValueError("at least one portfolio weight must be positive")
    normalized = weights / total
    return dict(zip(tickers, normalized, strict=True)), total


def risk_comparison(
    daily_returns: pd.Series,
    *,
    confidence: float,
    portfolio_value: float,
    horizon_days: int,
    simulations: int,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Compare historical, parametric, Monte Carlo, and sqrt-time risk."""
    horizon_returns = overlapping_compounded_returns(daily_returns, horizon_days=horizon_days)
    historical_losses = -portfolio_value * horizon_returns
    simulation = monte_carlo_var_expected_shortfall(
        daily_returns,
        confidence=confidence,
        portfolio_value=portfolio_value,
        horizon_days=horizon_days,
        simulations=simulations,
        random_seed=42,
    )
    one_day_var = parametric_var(
        daily_returns,
        confidence=confidence,
        portfolio_value=portfolio_value,
    )

    summary = pd.DataFrame(
        {
            "VaR (USD)": [
                historical_var(
                    horizon_returns,
                    confidence=confidence,
                    portfolio_value=portfolio_value,
                ),
                parametric_var(
                    daily_returns,
                    confidence=confidence,
                    portfolio_value=portfolio_value,
                    horizon_days=horizon_days,
                ),
                simulation.value_at_risk,
                one_day_var * np.sqrt(horizon_days),
            ],
            "ES (USD)": [
                historical_expected_shortfall(
                    horizon_returns,
                    confidence=confidence,
                    portfolio_value=portfolio_value,
                ),
                parametric_expected_shortfall(
                    daily_returns,
                    confidence=confidence,
                    portfolio_value=portfolio_value,
                    horizon_days=horizon_days,
                ),
                simulation.expected_shortfall,
                np.nan,
            ],
            "Model assumption": [
                "Observed compounded returns",
                "IID normal returns",
                "Simulated IID normal returns",
                "One-day VaR multiplied by sqrt(h)",
            ],
        },
        index=MODEL_ORDER,
    )
    return summary, historical_losses, simulation.simulated_losses


def horizon_analysis_table(
    daily_returns: pd.Series,
    *,
    confidence: float,
    portfolio_value: float,
    horizons: Iterable[int] = (1, 5, 10, 20),
) -> pd.DataFrame:
    """Calculate comparable VaR term structures for selected horizons."""
    one_day_var = parametric_var(
        daily_returns, confidence=confidence, portfolio_value=portfolio_value
    )
    rows: list[dict[str, float | int]] = []
    for horizon in horizons:
        compounded = overlapping_compounded_returns(daily_returns, horizon_days=horizon)
        rows.append(
            {
                "Horizon": horizon,
                "Historical": historical_var(
                    compounded,
                    confidence=confidence,
                    portfolio_value=portfolio_value,
                ),
                "Parametric normal": parametric_var(
                    daily_returns,
                    confidence=confidence,
                    portfolio_value=portfolio_value,
                    horizon_days=horizon,
                ),
                "Sqrt-time shortcut": one_day_var * np.sqrt(horizon),
                "Historical observations": len(compounded),
                "Approx. tail observations": (1 - confidence) * len(compounded),
            }
        )
    return pd.DataFrame(rows).set_index("Horizon")


def rolling_backtest_comparison(
    daily_returns: pd.Series,
    *,
    confidence: float,
    portfolio_value: float,
    window: int,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Backtest historical and parametric one-day VaR without look-ahead bias."""
    frames: dict[str, pd.DataFrame] = {}
    rows: list[dict[str, float | int | bool | str]] = []
    for method in ("historical", "parametric"):
        forecasts = rolling_var_forecast(
            daily_returns,
            method=method,
            window=window,
            confidence=confidence,
            portfolio_value=portfolio_value,
        )
        frame = var_backtest_frame(
            daily_returns,
            forecasts,
            portfolio_value=portfolio_value,
        )
        kupiec = kupiec_unconditional_coverage(frame["breach"], confidence=confidence)
        christoffersen = christoffersen_independence(frame["breach"])
        display_name = method.title()
        frames[display_name] = frame
        rows.append(
            {
                "Model": display_name,
                "Observations": kupiec.observations,
                "Observed breaches": kupiec.breaches,
                "Expected breaches": kupiec.expected_breaches,
                "Breach rate": kupiec.breach_rate,
                "Kupiec p-value": kupiec.p_value,
                "Coverage accepted at 5%": not kupiec.reject_at_5_percent,
                "P(breach | previous no breach)": (
                    christoffersen.breach_probability_after_no_breach
                ),
                "P(breach | previous breach)": christoffersen.breach_probability_after_breach,
                "Christoffersen p-value": christoffersen.p_value,
                "Independence accepted at 5%": (
                    not christoffersen.reject_independence_at_5_percent
                ),
            }
        )
    return frames, pd.DataFrame(rows).set_index("Model")


def sensitivity_table(
    daily_returns: pd.Series,
    *,
    portfolio_value: float,
    horizon_days: int,
    windows: Iterable[int] = (126, 252, 504, 756),
    confidences: Iterable[float] = (0.95, 0.975, 0.99),
) -> pd.DataFrame:
    """Measure how VaR changes across estimation windows and confidence levels."""
    rows: list[dict[str, float | int | str]] = []
    for window in windows:
        if len(daily_returns) < window:
            continue
        sample = daily_returns.tail(window)
        compounded = overlapping_compounded_returns(sample, horizon_days=horizon_days)
        for confidence in confidences:
            rows.extend(
                [
                    {
                        "Window": window,
                        "Confidence": confidence,
                        "Method": "Historical",
                        "VaR (USD)": historical_var(
                            compounded,
                            confidence=confidence,
                            portfolio_value=portfolio_value,
                        ),
                    },
                    {
                        "Window": window,
                        "Confidence": confidence,
                        "Method": "Parametric",
                        "VaR (USD)": parametric_var(
                            sample,
                            confidence=confidence,
                            portfolio_value=portfolio_value,
                            horizon_days=horizon_days,
                        ),
                    },
                ]
            )
    if not rows:
        raise ValueError("not enough observations for any sensitivity window")
    return pd.DataFrame(rows)


def resolve_as_of_date(index: pd.DatetimeIndex, requested: pd.Timestamp) -> pd.Timestamp:
    """Return the latest trading date not later than the requested calendar date."""
    eligible = index[index <= requested]
    if eligible.empty:
        raise ValueError("requested date precedes the available market history")
    return pd.Timestamp(eligible[-1])
