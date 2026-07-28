"""Portfolio-level attribution of parametric market risk."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from quant_risk_lab.portfolio import validate_weights


@dataclass(frozen=True)
class VarAttributionResult:
    """Euler decomposition of normal parametric VaR by portfolio position."""

    portfolio_var: float
    portfolio_volatility: float
    marginal_var: pd.Series
    component_var: pd.Series
    component_share: pd.Series


def parametric_var_attribution(
    asset_returns: pd.DataFrame,
    weights: Mapping[str, float],
    *,
    confidence: float = 0.99,
    portfolio_value: float = 1.0,
) -> VarAttributionResult:
    """Decompose one-day normal VaR into marginal and component contributions.

    Marginal VaR is the derivative of portfolio VaR with respect to an asset
    weight. Component VaR multiplies that derivative by the current weight.
    Because normal VaR is homogeneous, component values sum to portfolio VaR.
    """
    validated_weights = validate_weights(weights)
    _validate_attribution_inputs(asset_returns, validated_weights, confidence, portfolio_value)
    aligned_returns = asset_returns.loc[:, validated_weights.index].astype(float)

    means = aligned_returns.mean()
    covariance = aligned_returns.cov()
    weight_vector = validated_weights.to_numpy(dtype=float)
    covariance_matrix = covariance.to_numpy(dtype=float)
    portfolio_variance = float(weight_vector @ covariance_matrix @ weight_vector)
    if portfolio_variance <= 0:
        raise ValueError("portfolio variance must be positive")

    portfolio_volatility = float(np.sqrt(portfolio_variance))
    portfolio_mean = float(weight_vector @ means.to_numpy(dtype=float))
    normal_quantile = float(norm.ppf(confidence))
    raw_portfolio_var = portfolio_value * (-portfolio_mean + normal_quantile * portfolio_volatility)
    if raw_portfolio_var <= 0:
        raise ValueError("portfolio VaR must be positive")

    covariance_with_portfolio = covariance_matrix @ weight_vector
    marginal_values = portfolio_value * (
        -means.to_numpy(dtype=float)
        + normal_quantile * covariance_with_portfolio / portfolio_volatility
    )
    marginal_var = pd.Series(marginal_values, index=validated_weights.index, name="marginal_var")
    component_var = (validated_weights * marginal_var).rename("component_var")
    component_share = (component_var / raw_portfolio_var).rename("component_share")

    return VarAttributionResult(
        portfolio_var=raw_portfolio_var,
        portfolio_volatility=portfolio_volatility,
        marginal_var=marginal_var,
        component_var=component_var,
        component_share=component_share,
    )


def _validate_attribution_inputs(
    asset_returns: pd.DataFrame,
    weights: pd.Series,
    confidence: float,
    portfolio_value: float,
) -> None:
    if asset_returns.empty or len(asset_returns) < 2:
        raise ValueError("asset_returns must contain at least two rows")
    if asset_returns.columns.duplicated().any():
        raise ValueError("asset_returns cannot contain duplicate tickers")
    if asset_returns.isna().any().any():
        raise ValueError("asset_returns must be complete")
    if not np.isfinite(asset_returns.to_numpy(dtype=float)).all():
        raise ValueError("asset_returns must be finite")
    missing = weights.index.difference(asset_returns.columns)
    extra = asset_returns.columns.difference(weights.index)
    if len(missing) or len(extra):
        raise ValueError(f"ticker mismatch; missing={list(missing)}, extra={list(extra)}")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if portfolio_value <= 0:
        raise ValueError("portfolio_value must be positive")
