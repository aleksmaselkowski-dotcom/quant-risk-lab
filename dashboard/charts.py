"""Plotly visualizations for the Market Risk Engine dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import norm

from dashboard.calculations import horizon_analysis_table
from quant_risk_lab.analytics import drawdown_series, rolling_annualized_volatility
from quant_risk_lab.risk_attribution import parametric_var_attribution

COLORS = {
    "Historical": "#C44536",
    "Parametric": "#2F6BFF",
    "Parametric normal": "#2F6BFF",
    "Monte Carlo normal": "#8B5CF6",
    "Sqrt-time shortcut": "#7A8793",
    "Realized loss": "#75808A",
    "Breach": "#E11D48",
    "Positive": "#079669",
}


def apply_professional_layout(figure: go.Figure, *, height: int = 500) -> go.Figure:
    """Apply a consistent portfolio-ready visual style to a Plotly figure."""
    figure.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=30, r=30, t=70, b=35),
        font=dict(family="Arial, sans-serif", color="#172B4D", size=13),
        title_font=dict(size=21, color="#102A43"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hoverlabel=dict(bgcolor="white", font_size=13),
    )
    figure.update_xaxes(showgrid=True, gridcolor="#E8EEF6", zeroline=False)
    figure.update_yaxes(showgrid=True, gridcolor="#E8EEF6", zeroline=False)
    return figure


def loss_distribution_figure(
    historical_losses: np.ndarray,
    simulated_losses: np.ndarray,
    summary: pd.DataFrame,
) -> go.Figure:
    """Build an overlaid historical and simulated loss distribution."""
    chart_step = max(1, len(simulated_losses) // 20_000)
    figure = go.Figure()
    figure.add_trace(
        go.Histogram(
            x=historical_losses,
            histnorm="probability density",
            nbinsx=70,
            name="Historical losses",
            marker_color=COLORS["Historical"],
            opacity=0.58,
            hovertemplate="Loss: $%{x:,.0f}<br>Density: %{y:.4f}<extra></extra>",
        )
    )
    figure.add_trace(
        go.Histogram(
            x=simulated_losses[::chart_step],
            histnorm="probability density",
            nbinsx=70,
            name="Gaussian Monte Carlo",
            marker_color=COLORS["Monte Carlo normal"],
            opacity=0.42,
            hovertemplate="Loss: $%{x:,.0f}<br>Density: %{y:.4f}<extra></extra>",
        )
    )
    for method in ("Historical", "Parametric normal", "Monte Carlo normal"):
        figure.add_vline(
            x=float(summary.loc[method, "VaR (USD)"]),
            line_width=2,
            line_color=COLORS[method],
            line_dash="dash",
        )
    figure.update_layout(
        title="Loss distribution and VaR thresholds",
        xaxis_title="Holding-period loss (USD; gains are negative)",
        yaxis_title="Probability density",
        barmode="overlay",
    )
    return apply_professional_layout(figure, height=520)


def horizon_figure(
    daily_returns: pd.Series,
    *,
    confidence: float,
    portfolio_value: float,
) -> tuple[go.Figure, pd.DataFrame]:
    """Compare VaR estimates across standard holding periods."""
    table = horizon_analysis_table(
        daily_returns,
        confidence=confidence,
        portfolio_value=portfolio_value,
    )
    figure = go.Figure()
    for method in ("Historical", "Parametric normal", "Sqrt-time shortcut"):
        figure.add_trace(
            go.Scatter(
                x=table.index,
                y=table[method],
                mode="lines+markers",
                name=method,
                line=dict(color=COLORS[method], width=3),
                marker=dict(size=9),
                hovertemplate="%{x} sessions<br>$%{y:,.0f}<extra>" + method + "</extra>",
            )
        )
    figure.update_layout(
        title="VaR term structure",
        xaxis_title="Holding period (sessions)",
        yaxis_title="VaR (USD)",
        hovermode="x unified",
    )
    return apply_professional_layout(figure), table


def attribution_figure(
    asset_returns: pd.DataFrame,
    weights: dict[str, float],
    *,
    confidence: float,
    portfolio_value: float,
) -> tuple[go.Figure, pd.DataFrame, float]:
    """Build one-day parametric Component VaR output."""
    result = parametric_var_attribution(
        asset_returns,
        weights,
        confidence=confidence,
        portfolio_value=portfolio_value,
    )
    tickers = list(result.component_var.index)
    table = pd.DataFrame(
        {
            "Capital weight": [weights[ticker] for ticker in tickers],
            "Risk share": result.component_share.loc[tickers],
            "Component VaR (USD)": result.component_var.loc[tickers],
            "Approx. VaR change for +1pp (USD)": 0.01 * result.marginal_var.loc[tickers],
        },
        index=tickers,
    )
    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            x=tickers,
            y=table["Capital weight"],
            name="Capital weight",
            marker_color="#9AA6B2",
            hovertemplate="%{x}<br>Capital: %{y:.1%}<extra></extra>",
        )
    )
    figure.add_trace(
        go.Bar(
            x=tickers,
            y=table["Risk share"],
            name="VaR contribution share",
            marker_color=COLORS["Parametric"],
            hovertemplate="%{x}<br>Risk share: %{y:.1%}<extra></extra>",
        )
    )
    figure.update_layout(
        title="Capital allocation versus one-day risk contribution",
        yaxis_tickformat=".0%",
        barmode="group",
    )
    return apply_professional_layout(figure), table, result.portfolio_var


def rolling_backtest_figure(frames: dict[str, pd.DataFrame]) -> go.Figure:
    """Plot realized losses, rolling VaR forecasts, and model breaches."""
    figure = go.Figure()
    first_frame = next(iter(frames.values()))
    figure.add_trace(
        go.Scatter(
            x=first_frame.index,
            y=first_frame["actual_loss"],
            name="Realized loss",
            line=dict(color=COLORS["Realized loss"], width=1),
            hovertemplate="%{x|%Y-%m-%d}<br>Loss: $%{y:,.0f}<extra></extra>",
        )
    )
    for name, frame in frames.items():
        color = COLORS[name]
        figure.add_trace(
            go.Scatter(
                x=frame.index,
                y=frame["var"],
                name=f"{name} VaR",
                line=dict(color=color, width=2.5),
                hovertemplate="%{x|%Y-%m-%d}<br>VaR: $%{y:,.0f}<extra></extra>",
            )
        )
        breaches = frame.loc[frame["breach"]]
        figure.add_trace(
            go.Scatter(
                x=breaches.index,
                y=breaches["actual_loss"],
                mode="markers",
                name=f"{name} breaches",
                marker=dict(color=color, size=8, symbol="x", line=dict(width=1)),
                hovertemplate="%{x|%Y-%m-%d}<br>Breach loss: $%{y:,.0f}<extra></extra>",
            )
        )
    figure.update_layout(
        title="Rolling one-day VaR backtest",
        xaxis_title="Forecast date",
        yaxis_title="Loss / VaR (USD)",
        hovermode="x unified",
        xaxis=dict(rangeslider=dict(visible=True, thickness=0.08)),
    )
    return apply_professional_layout(figure, height=620)


def portfolio_diagnostics_figure(returns: pd.Series) -> go.Figure:
    """Show portfolio wealth, drawdown, and rolling volatility through time."""
    wealth = (1 + returns).cumprod()
    drawdown = drawdown_series(returns)
    rolling_volatility = rolling_annualized_volatility(returns, window=21)
    figure = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        subplot_titles=("Growth of $1", "Drawdown", "21-session annualized volatility"),
        row_heights=(0.42, 0.28, 0.30),
    )
    figure.add_trace(
        go.Scatter(x=wealth.index, y=wealth, line=dict(color="#123B6D", width=2.5)),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=drawdown.index,
            y=drawdown,
            fill="tozeroy",
            line=dict(color=COLORS["Historical"], width=1.5),
        ),
        row=2,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=rolling_volatility.index,
            y=rolling_volatility,
            line=dict(color=COLORS["Monte Carlo normal"], width=2),
        ),
        row=3,
        col=1,
    )
    figure.update_yaxes(tickformat=".1%", row=2, col=1)
    figure.update_yaxes(tickformat=".1%", row=3, col=1)
    figure.update_layout(
        title="Portfolio regime diagnostics",
        showlegend=False,
        hovermode="x unified",
    )
    return apply_professional_layout(figure, height=760)


def correlation_heatmap(asset_returns: pd.DataFrame) -> go.Figure:
    """Visualize the current-window correlation matrix."""
    correlation = asset_returns.corr()
    figure = go.Figure(
        go.Heatmap(
            z=correlation,
            x=correlation.columns,
            y=correlation.index,
            zmin=-1,
            zmax=1,
            zmid=0,
            colorscale=[[0, "#B42318"], [0.5, "#F7F9FC"], [1, "#175CD3"]],
            text=np.round(correlation.to_numpy(), 2),
            texttemplate="%{text:.2f}",
            colorbar=dict(title="Correlation"),
            hovertemplate="%{y} vs %{x}<br>Correlation: %{z:.2f}<extra></extra>",
        )
    )
    figure.update_layout(title="Asset correlation matrix")
    return apply_professional_layout(figure, height=500)


def normal_qq_figure(returns: pd.Series) -> go.Figure:
    """Compare empirical standardized returns with theoretical normal quantiles."""
    standardized = (returns - returns.mean()) / returns.std(ddof=1)
    empirical = np.sort(standardized.to_numpy(dtype=float))
    probabilities = (np.arange(1, len(empirical) + 1) - 0.5) / len(empirical)
    theoretical = norm.ppf(probabilities)
    bounds = [
        float(min(theoretical.min(), empirical.min())),
        float(max(theoretical.max(), empirical.max())),
    ]
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=theoretical,
            y=empirical,
            mode="markers",
            name="Observed quantiles",
            marker=dict(color=COLORS["Parametric"], size=5, opacity=0.65),
            hovertemplate="Normal: %{x:.2f}<br>Observed: %{y:.2f}<extra></extra>",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=bounds,
            y=bounds,
            mode="lines",
            name="Perfect normal fit",
            line=dict(color=COLORS["Historical"], dash="dash", width=2),
        )
    )
    figure.update_layout(
        title="Normal Q-Q plot",
        xaxis_title="Theoretical normal quantile",
        yaxis_title="Observed standardized return quantile",
    )
    return apply_professional_layout(figure)


def sensitivity_heatmap(table: pd.DataFrame, method: str) -> go.Figure:
    """Visualize VaR sensitivity to window and confidence assumptions."""
    subset = table.loc[table["Method"] == method]
    pivot = subset.pivot(index="Window", columns="Confidence", values="VaR (USD)")
    labels = [[f"${value:,.0f}" for value in row] for row in pivot.to_numpy()]
    figure = go.Figure(
        go.Heatmap(
            z=pivot.to_numpy(),
            x=[f"{value:.1%}" for value in pivot.columns],
            y=[f"{value}d" for value in pivot.index],
            colorscale="Blues",
            text=labels,
            texttemplate="%{text}",
            colorbar=dict(title="VaR (USD)"),
            hovertemplate="Confidence: %{x}<br>Window: %{y}<br>VaR: $%{z:,.0f}<extra></extra>",
        )
    )
    figure.update_layout(
        title=f"{method} VaR assumption sensitivity",
        xaxis_title="Confidence level",
        yaxis_title="Estimation window",
    )
    return apply_professional_layout(figure, height=460)
