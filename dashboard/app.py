"""Interactive Streamlit application for the Market Risk Engine."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.calculations import (
    normalize_weight_table,
    resolve_as_of_date,
    risk_comparison,
    rolling_backtest_comparison,
    sensitivity_table,
)
from dashboard.charts import (
    attribution_figure,
    correlation_heatmap,
    horizon_figure,
    loss_distribution_figure,
    normal_qq_figure,
    portfolio_diagnostics_figure,
    rolling_backtest_figure,
    sensitivity_heatmap,
)
from quant_risk_lab.analytics import descriptive_statistics
from quant_risk_lab.data import download_adjusted_close
from quant_risk_lab.market_risk import (
    historical_var,
    overlapping_compounded_returns,
    parametric_var,
)
from quant_risk_lab.portfolio import portfolio_returns, simple_returns

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "example_portfolio.json"
HORIZONS = (1, 5, 10, 20)
WINDOWS = (126, 252, 504, 756)
CONFIDENCES = (0.95, 0.975, 0.99)
HORIZON_HELP = "Historical returns are compounded over this horizon; normal models scale moments."
WINDOW_HELP = "Only the latest observations available on the as-of date enter current estimates."


def load_portfolio_config(path: Path) -> tuple[dict[str, float], float, str]:
    """Load portfolio weights, value, and currency from a JSON configuration."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    weights = {str(ticker): float(weight) for ticker, weight in payload["weights"].items()}
    return weights, float(payload["portfolio_value"]), str(payload.get("currency", "USD"))


@st.cache_data(ttl=3_600, show_spinner=False)
def load_market_data(tickers: tuple[str, ...], start: str) -> pd.DataFrame:
    """Download and cache one aligned adjusted-close matrix."""
    return download_adjusted_close(tickers, start=start)


@st.cache_data(show_spinner=False)
def cached_backtest(
    daily_returns: pd.Series,
    *,
    confidence: float,
    portfolio_value: float,
    window: int,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Cache the comparatively expensive rolling backtest calculations."""
    return rolling_backtest_comparison(
        daily_returns,
        confidence=confidence,
        portfolio_value=portfolio_value,
        window=window,
    )


def format_currency(value: float) -> str:
    """Format one monetary dashboard value."""
    return f"${value:,.0f}"


def _inject_style() -> None:
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.8rem; padding-bottom: 3rem; max-width: 1500px;}
        [data-testid="stMetric"] {
            background: linear-gradient(145deg, #ffffff 0%, #f6f9fd 100%);
            border: 1px solid #dce6f2;
            border-radius: 14px;
            padding: 1rem 1.1rem;
            box-shadow: 0 3px 12px rgba(16, 42, 67, 0.06);
        }
        [data-testid="stMetricLabel"] {font-weight: 650; color: #486581;}
        div[data-testid="stAlert"] {border-radius: 12px;}
        .risk-eyebrow {
            color: #2f6bff; font-size: .78rem; font-weight: 750;
            letter-spacing: .11em; text-transform: uppercase; margin-bottom: .2rem;
        }
        .risk-subtitle {color: #627d98; font-size: 1.02rem; margin-top: -.45rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _previous_risk_estimates(
    portfolio_history: pd.Series,
    *,
    estimation_window: int,
    horizon_days: int,
    confidence: float,
    portfolio_value: float,
    lag: int = 21,
) -> tuple[float | None, float | None]:
    """Return historical and parametric VaR as observed ``lag`` sessions earlier."""
    if len(portfolio_history) < estimation_window + lag:
        return None, None
    previous_sample = portfolio_history.iloc[:-lag].tail(estimation_window)
    previous_horizon_returns = overlapping_compounded_returns(
        previous_sample,
        horizon_days=horizon_days,
    )
    return (
        historical_var(
            previous_horizon_returns,
            confidence=confidence,
            portfolio_value=portfolio_value,
        ),
        parametric_var(
            previous_sample,
            confidence=confidence,
            portfolio_value=portfolio_value,
            horizon_days=horizon_days,
        ),
    )


def _risk_delta(current: float, previous: float | None) -> str | None:
    if previous is None:
        return None
    return f"{current - previous:+,.0f} vs 21 sessions earlier"


def _render_sidebar(
    default_weights: dict[str, float],
    default_portfolio_value: float,
    currency: str,
) -> tuple[dict[str, float], float, float, int, int, int]:
    """Render model and portfolio controls that do not depend on downloaded data."""
    with st.sidebar:
        st.markdown("### Control center")
        st.caption("Change an assumption and every result is recalculated.")
        confidence = st.selectbox(
            "Confidence level",
            options=CONFIDENCES,
            index=2,
            format_func=lambda value: f"{value:.1%}" if value == 0.975 else f"{value:.0%}",
            help="Higher confidence moves VaR deeper into the loss tail.",
        )
        horizon_days = st.select_slider(
            "Holding period",
            options=HORIZONS,
            value=1,
            format_func=lambda value: f"{value} session{'s' if value > 1 else ''}",
            help=HORIZON_HELP,
        )
        estimation_window = st.selectbox(
            "Estimation window",
            options=WINDOWS,
            index=1,
            format_func=lambda value: f"{value} sessions",
            help=WINDOW_HELP,
        )
        simulations = st.selectbox(
            "Monte Carlo simulations",
            options=(10_000, 50_000, 100_000),
            index=1,
            format_func=lambda value: f"{value:,}",
        )
        portfolio_value = float(
            st.number_input(
                f"Portfolio value ({currency})",
                min_value=10_000,
                max_value=100_000_000,
                value=int(default_portfolio_value),
                step=50_000,
            )
        )

        st.divider()
        left, right = st.columns([2, 1])
        left.markdown("#### Portfolio weights")
        if right.button("Reset", help="Restore weights from the JSON configuration"):
            st.session_state["weight_editor_version"] = (
                st.session_state.get("weight_editor_version", 0) + 1
            )
            st.rerun()
        editor_version = st.session_state.get("weight_editor_version", 0)
        weight_table = pd.DataFrame(
            {
                "Ticker": list(default_weights),
                "Weight (%)": [100 * value for value in default_weights.values()],
            }
        )
        edited_weights = st.data_editor(
            weight_table,
            key=f"portfolio_weights_{editor_version}",
            width="stretch",
            hide_index=True,
            disabled=["Ticker"],
            column_config={
                "Ticker": st.column_config.TextColumn("Asset"),
                "Weight (%)": st.column_config.NumberColumn(
                    "Weight (%)", min_value=0.0, max_value=100.0, step=1.0, format="%.1f"
                ),
            },
        )
        try:
            weights, raw_total = normalize_weight_table(edited_weights)
        except ValueError as error:
            st.error(str(error))
            st.stop()
        if not np.isclose(raw_total, 100.0):
            st.warning(f"Entered weights total {raw_total:.1f}%. They are normalized to 100%.")
        else:
            st.caption("Weights total 100.0%")

    return weights, portfolio_value, confidence, horizon_days, estimation_window, simulations


def _render_overview(
    summary: pd.DataFrame,
    historical_losses: np.ndarray,
    simulated_losses: np.ndarray,
    *,
    confidence: float,
    horizon_days: int,
    previous_historical: float | None,
    previous_parametric: float | None,
) -> None:
    """Render the executive risk snapshot."""
    historical_value = float(summary.loc["Historical", "VaR (USD)"])
    parametric_value = float(summary.loc["Parametric normal", "VaR (USD)"])
    model_values = summary.loc[
        ["Historical", "Parametric normal", "Monte Carlo normal"], "VaR (USD)"
    ]
    columns = st.columns(5)
    columns[0].metric(
        "Historical VaR",
        format_currency(historical_value),
        _risk_delta(historical_value, previous_historical),
        delta_color="inverse",
        help=f"Empirical {confidence:.1%} loss threshold over {horizon_days} session(s).",
    )
    columns[1].metric(
        "Historical ES",
        format_currency(float(summary.loc["Historical", "ES (USD)"])),
        help="Average loss among observations beyond Historical VaR.",
    )
    columns[2].metric(
        "Parametric VaR",
        format_currency(parametric_value),
        _risk_delta(parametric_value, previous_parametric),
        delta_color="inverse",
        help="Normal-distribution benchmark using sample mean and volatility.",
    )
    columns[3].metric(
        "Monte Carlo VaR",
        format_currency(float(summary.loc["Monte Carlo normal", "VaR (USD)"])),
        help="Simulation estimate under the same Gaussian assumption as Parametric VaR.",
    )
    columns[4].metric(
        "Model dispersion",
        format_currency(float(model_values.max() - model_values.min())),
        help="Range between the highest and lowest core VaR estimates; not a risk measure itself.",
    )

    higher_method = str(model_values.idxmax())
    st.info(
        f"**Decision readout:** {higher_method} is the most conservative core model for the "
        f"selected assumptions. Historical ES is "
        f"{float(summary.loc['Historical', 'ES (USD)']) / historical_value:.2f}x Historical VaR, "
        "which describes the severity of losses after the VaR boundary is crossed."
    )
    st.dataframe(
        summary.style.format(
            {"VaR (USD)": "${:,.0f}", "ES (USD)": "${:,.0f}"},
            na_rep="—",
        ),
        width="stretch",
    )
    st.plotly_chart(
        loss_distribution_figure(historical_losses, simulated_losses, summary),
        width="stretch",
        config={"displaylogo": False},
    )
    with st.expander("How to read this view"):
        st.markdown(
            """
            - **VaR is a threshold**, not the worst possible loss.
            - **ES describes tail severity** by averaging losses beyond VaR.
            - Historical VaR preserves empirical asymmetry and fat tails, while the parametric
              and current Monte Carlo models assume IID normal returns.
            - The distance between methods is model risk: the answer changes because the
              assumptions change, even though the portfolio is identical.
            """
        )


def _render_time_machine(
    portfolio_history: pd.Series,
    *,
    confidence: float,
    portfolio_value: float,
    estimation_window: int,
) -> None:
    """Render rolling forecasts and statistical validation through time."""
    st.subheader("Rolling one-day VaR and breaches")
    st.caption(
        "Every forecast for day t uses only the preceding estimation window through t-1. "
        "Moving the as-of date in the sidebar truncates the analysis and prevents look-ahead bias."
    )
    with st.spinner("Reconstructing historical VaR forecasts..."):
        frames, results = cached_backtest(
            portfolio_history,
            confidence=confidence,
            portfolio_value=portfolio_value,
            window=estimation_window,
        )
    st.plotly_chart(
        rolling_backtest_figure(frames),
        width="stretch",
        config={"displaylogo": False, "scrollZoom": True},
    )

    verdict_columns = st.columns(2)
    for column, model in zip(verdict_columns, results.index, strict=True):
        coverage_ok = bool(results.loc[model, "Coverage accepted at 5%"])
        independence_ok = bool(results.loc[model, "Independence accepted at 5%"])
        column.markdown(f"#### {model} model")
        column.metric(
            "Observed / expected breaches",
            f"{int(results.loc[model, 'Observed breaches'])} / "
            f"{float(results.loc[model, 'Expected breaches']):.1f}",
        )
        if coverage_ok and independence_ok:
            column.success("Passes both coverage and independence tests at 5%.")
        elif coverage_ok:
            column.warning("Coverage passes, but breaches are not independent.")
        else:
            column.error("The observed breach count is inconsistent with the VaR confidence.")

    st.dataframe(
        results.style.format(
            {
                "Expected breaches": "{:.2f}",
                "Breach rate": "{:.2%}",
                "Kupiec p-value": "{:.4f}",
                "P(breach | previous no breach)": "{:.2%}",
                "P(breach | previous breach)": "{:.2%}",
                "Christoffersen p-value": "{:.4f}",
            }
        ),
        width="stretch",
    )
    with st.expander("Coverage and independence — why both matter", expanded=True):
        st.markdown(
            """
            **Kupiec coverage test:** asks whether the total breach frequency matches the selected
            confidence level. A p-value below 0.05 is evidence against correct coverage.

            **Christoffersen independence test:** asks whether a breach is more likely after another
            breach. A p-value below 0.05 indicates clustering. A model can therefore have the right
            total number of breaches and still be unsuitable because failures arrive together
            during crises.
            """
        )


def _render_model_lab(
    portfolio_returns_sample: pd.Series,
    portfolio_history: pd.Series,
    *,
    confidence: float,
    portfolio_value: float,
    horizon_days: int,
) -> None:
    """Render horizon and parameter-sensitivity analysis."""
    st.subheader("Assumption laboratory")
    st.caption(
        "This page shows whether the conclusion is stable when the holding period, confidence "
        "level, or historical window changes. Robust decisions should not depend on one "
        "arbitrary input."
    )
    term_structure, horizon_table = horizon_figure(
        portfolio_returns_sample,
        confidence=confidence,
        portfolio_value=portfolio_value,
    )
    st.plotly_chart(term_structure, width="stretch", config={"displaylogo": False})
    st.dataframe(
        horizon_table.style.format(
            {
                "Historical": "${:,.0f}",
                "Parametric normal": "${:,.0f}",
                "Sqrt-time shortcut": "${:,.0f}",
                "Historical observations": "{:,.0f}",
                "Approx. tail observations": "{:.1f}",
            }
        ),
        width="stretch",
    )

    sensitivity = sensitivity_table(
        portfolio_history,
        portfolio_value=portfolio_value,
        horizon_days=horizon_days,
    )
    left, right = st.columns(2)
    left.plotly_chart(
        sensitivity_heatmap(sensitivity, "Historical"),
        width="stretch",
        config={"displaylogo": False},
    )
    right.plotly_chart(
        sensitivity_heatmap(sensitivity, "Parametric"),
        width="stretch",
        config={"displaylogo": False},
    )
    with st.expander("Questions a risk manager should ask"):
        st.markdown(
            """
            1. Does the most conservative model change when the estimation window changes?
            2. Is the 99% historical tail supported by enough independent observations?
            3. Does risk rise smoothly with the horizon, or do specific historical episodes
               dominate?
            4. Would a portfolio limit still be respected under the highest estimate in the grid?
            """
        )


def _render_attribution(
    asset_returns_sample: pd.DataFrame,
    weights: dict[str, float],
    *,
    confidence: float,
    portfolio_value: float,
) -> None:
    """Render risk decomposition and diversification diagnostics."""
    st.subheader("Who owns the risk?")
    st.caption(
        "One-day parametric Euler attribution separates capital allocation from risk allocation. "
        "An asset can have a small weight but a large contribution because of volatility "
        "and correlation."
    )
    attribution_chart, attribution_table, one_day_var = attribution_figure(
        asset_returns_sample,
        weights,
        confidence=confidence,
        portfolio_value=portfolio_value,
    )
    largest = str(attribution_table["Risk share"].idxmax())
    diversification_gap = (
        attribution_table.loc[largest, "Risk share"]
        - attribution_table.loc[largest, "Capital weight"]
    )
    columns = st.columns(3)
    columns[0].metric("One-day portfolio VaR", format_currency(one_day_var))
    columns[1].metric("Largest risk contributor", largest)
    columns[2].metric(
        "Risk share minus capital weight",
        f"{diversification_gap:+.1%}",
        help=f"Difference for {largest}; positive means it contributes more risk than capital.",
    )
    left, right = st.columns([1.35, 1])
    left.plotly_chart(attribution_chart, width="stretch", config={"displaylogo": False})
    right.plotly_chart(
        correlation_heatmap(asset_returns_sample),
        width="stretch",
        config={"displaylogo": False},
    )
    st.dataframe(
        attribution_table.style.format(
            {
                "Capital weight": "{:.1%}",
                "Risk share": "{:.1%}",
                "Component VaR (USD)": "${:,.0f}",
                "Approx. VaR change for +1pp (USD)": "${:,.0f}",
            }
        ),
        width="stretch",
    )
    st.info(
        "Marginal VaR is a local approximation for a small weight change. After a material "
        "rebalance, recompute the covariance matrix, portfolio VaR, Marginal VaR, and "
        "Component VaR."
    )


def _render_diagnostics(portfolio_history: pd.Series, portfolio_sample: pd.Series) -> None:
    """Render distribution and regime diagnostics behind model assumptions."""
    st.subheader("Distribution and regime diagnostics")
    st.caption(
        "VaR is only as credible as its assumptions. These diagnostics reveal fat tails, "
        "asymmetry, "
        "volatility clustering, and drawdowns that a Gaussian model may simplify away."
    )
    statistics = descriptive_statistics(portfolio_sample)
    columns = st.columns(5)
    columns[0].metric("Annualized volatility", f"{statistics['annualized_volatility']:.1%}")
    columns[1].metric("Skewness", f"{statistics['skewness']:.2f}")
    columns[2].metric("Excess kurtosis", f"{statistics['excess_kurtosis']:.2f}")
    columns[3].metric("Maximum drawdown", f"{statistics['maximum_drawdown']:.1%}")
    columns[4].metric("Worst daily return", f"{statistics['minimum_return']:.1%}")

    st.plotly_chart(
        portfolio_diagnostics_figure(portfolio_history),
        width="stretch",
        config={"displaylogo": False, "scrollZoom": True},
    )
    left, right = st.columns([1.25, 1])
    left.plotly_chart(
        normal_qq_figure(portfolio_sample),
        width="stretch",
        config={"displaylogo": False},
    )
    with right:
        st.markdown("#### Model-assumption verdict")
        if statistics["excess_kurtosis"] > 1:
            st.warning(
                "Material excess kurtosis: extreme returns occur more often than under a "
                "normal model."
            )
        else:
            st.success("Excess kurtosis is limited in the selected window.")
        if abs(statistics["skewness"]) > 0.5:
            st.warning("Meaningful skewness: the return distribution is not symmetric.")
        else:
            st.success("Skewness is modest in the selected window.")
        st.markdown(
            """
            On the Q-Q plot, deviations from the red diagonal in the far left and right corners
            show that empirical tails do not behave like a perfect normal distribution. This is
            why Gaussian VaR is a useful benchmark, but not sufficient as the only risk model.
            """
        )


def main() -> None:
    """Render the professional Market Risk Engine application."""
    st.set_page_config(page_title="Market Risk Engine", page_icon="📊", layout="wide")
    _inject_style()
    st.markdown('<div class="risk-eyebrow">Quantitative Risk Lab</div>', unsafe_allow_html=True)
    st.title("Market Risk Engine")
    st.markdown(
        '<div class="risk-subtitle">Interactive VaR, Expected Shortfall, backtesting, '
        "assumption sensitivity, and portfolio risk attribution.</div>",
        unsafe_allow_html=True,
    )

    default_weights, default_value, currency = load_portfolio_config(DEFAULT_CONFIG)
    (
        weights,
        portfolio_value,
        confidence,
        horizon_days,
        estimation_window,
        simulations,
    ) = _render_sidebar(default_weights, default_value, currency)

    with st.spinner("Loading and aligning market data..."):
        try:
            prices = load_market_data(tuple(default_weights), "2015-01-01")
        except Exception as error:  # Streamlit must present provider failures to the user.
            st.error(f"Market data could not be loaded: {error}")
            st.stop()

    all_asset_returns = simple_returns(prices)
    earliest_position = min(max(WINDOWS), len(all_asset_returns) - 1)
    earliest_as_of = pd.Timestamp(all_asset_returns.index[earliest_position])
    latest_as_of = pd.Timestamp(all_asset_returns.index[-1])
    with st.sidebar:
        st.divider()
        st.markdown("#### Time machine")
        requested_date = pd.Timestamp(
            st.date_input(
                "As-of date",
                value=latest_as_of.date(),
                min_value=earliest_as_of.date(),
                max_value=latest_as_of.date(),
                help="The dashboard ignores every observation after this date.",
            )
        )
        as_of_date = resolve_as_of_date(all_asset_returns.index, requested_date)
        if as_of_date.normalize() != requested_date.normalize():
            st.caption(f"Resolved to previous trading day: {as_of_date:%Y-%m-%d}")
        st.caption(f"Market data available through {latest_as_of:%Y-%m-%d}")

    asset_history = all_asset_returns.loc[:as_of_date]
    sample_size = min(estimation_window, len(asset_history))
    asset_sample = asset_history.tail(sample_size)
    portfolio_history = portfolio_returns(asset_history, weights).rename("portfolio_return")
    portfolio_sample = portfolio_history.tail(sample_size)

    summary, historical_losses, simulated_losses = risk_comparison(
        portfolio_sample,
        confidence=confidence,
        portfolio_value=portfolio_value,
        horizon_days=horizon_days,
        simulations=simulations,
    )
    previous_historical, previous_parametric = _previous_risk_estimates(
        portfolio_history,
        estimation_window=estimation_window,
        horizon_days=horizon_days,
        confidence=confidence,
        portfolio_value=portfolio_value,
    )

    st.markdown(
        f"**As of {as_of_date:%d %b %Y}** · estimation sample "
        f"{asset_sample.index.min():%d %b %Y} to {asset_sample.index.max():%d %b %Y} · "
        f"{sample_size:,} observations · {confidence:.1%} confidence · "
        f"{horizon_days}-session horizon · constant-weight portfolio"
    )

    page = st.radio(
        "Analysis view",
        options=(
            "Executive overview",
            "Time machine",
            "Model lab",
            "Risk attribution",
            "Diagnostics",
        ),
        horizontal=True,
        label_visibility="collapsed",
    )
    st.divider()

    if page == "Executive overview":
        _render_overview(
            summary,
            historical_losses,
            simulated_losses,
            confidence=confidence,
            horizon_days=horizon_days,
            previous_historical=previous_historical,
            previous_parametric=previous_parametric,
        )
    elif page == "Time machine":
        _render_time_machine(
            portfolio_history,
            confidence=confidence,
            portfolio_value=portfolio_value,
            estimation_window=estimation_window,
        )
    elif page == "Model lab":
        _render_model_lab(
            portfolio_sample,
            portfolio_history,
            confidence=confidence,
            portfolio_value=portfolio_value,
            horizon_days=horizon_days,
        )
    elif page == "Risk attribution":
        _render_attribution(
            asset_sample,
            weights,
            confidence=confidence,
            portfolio_value=portfolio_value,
        )
    else:
        _render_diagnostics(portfolio_history, portfolio_sample)

    with st.expander("Scope and limitations"):
        st.markdown(
            """
            - Results are estimates, not guaranteed maximum losses.
            - The portfolio is modelled as daily rebalanced to constant weights.
            - Parametric and Gaussian Monte Carlo methods assume IID normal returns.
            - Historical estimates depend on the window and may contain very few tail observations.
            - Sqrt-time scaling is a benchmark and is unsuitable for nonlinear positions
              such as options.
            - Transaction costs, liquidity, market impact, taxes, and intraday risk are
              not included.
            - The dashboard is an educational risk engine, not investment advice or a
              production limit system.
            """
        )


if __name__ == "__main__":
    main()
