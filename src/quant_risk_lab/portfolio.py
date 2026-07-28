"""Portfolio construction and return calculations."""

from collections.abc import Mapping

import numpy as np
import pandas as pd


def validate_weights(weights: Mapping[str, float], *, tolerance: float = 1e-8) -> pd.Series:
    """Return validated long-only portfolio weights in a stable order."""
    if not weights:
        raise ValueError("weights cannot be empty")
    result = pd.Series(weights, dtype=float)
    if not np.isfinite(result).all():
        raise ValueError("weights must be finite")
    if (result < 0).any():
        raise ValueError("weights must be non-negative")
    if not np.isclose(result.sum(), 1.0, atol=tolerance):
        raise ValueError("weights must sum to 1")
    return result


def simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Calculate aligned simple returns after validating a price matrix."""
    if prices.empty or prices.shape[0] < 2:
        raise ValueError("prices must contain at least two rows")
    if prices.columns.duplicated().any() or prices.index.duplicated().any():
        raise ValueError("prices cannot contain duplicate dates or tickers")
    if prices.isna().any().any():
        raise ValueError("prices cannot contain missing values")
    if (prices <= 0).any().any():
        raise ValueError("prices must be positive")
    return prices.sort_index().pct_change(fill_method=None).dropna()


def portfolio_returns(asset_returns: pd.DataFrame, weights: Mapping[str, float]) -> pd.Series:
    """Calculate daily returns for a daily-rebalanced constant-weight portfolio."""
    validated = validate_weights(weights)
    missing = validated.index.difference(asset_returns.columns)
    extra = asset_returns.columns.difference(validated.index)
    if len(missing) or len(extra):
        raise ValueError(f"ticker mismatch; missing={list(missing)}, extra={list(extra)}")
    if asset_returns.empty or asset_returns.isna().any().any():
        raise ValueError("asset_returns must be non-empty and complete")
    return asset_returns.loc[:, validated.index].mul(validated, axis="columns").sum(axis=1)
