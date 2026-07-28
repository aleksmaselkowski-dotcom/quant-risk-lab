"""Market-data acquisition boundary."""

from collections.abc import Sequence

import pandas as pd
import yfinance as yf


def download_adjusted_close(
    tickers: Sequence[str],
    *,
    start: str,
    end: str | None = None,
    max_incomplete_fraction: float = 0.01,
) -> pd.DataFrame:
    """Download adjusted daily closes and return one complete aligned matrix.

    The explicit start/end dates make analyses reproducible. Rows with missing
    prices are rejected rather than silently forward-filled.
    """
    unique = list(dict.fromkeys(tickers))
    if not unique:
        raise ValueError("at least one ticker is required")
    raw = yf.download(unique, start=start, end=end, auto_adjust=True, progress=False)
    if raw.empty:
        raise ValueError("the data provider returned no observations")
    prices = raw["Close"] if "Close" in raw else raw
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=unique[0])
    prices = prices.reindex(columns=unique)
    unavailable = prices.columns[prices.notna().sum() == 0].tolist()
    if unavailable:
        raise ValueError(f"no price history for: {unavailable}")
    if not 0 <= max_incomplete_fraction < 1:
        raise ValueError("max_incomplete_fraction must be between 0 and 1")

    incomplete_rows = prices.isna().any(axis=1)
    incomplete_fraction = float(incomplete_rows.mean())
    if incomplete_fraction > max_incomplete_fraction:
        affected = prices.columns[prices.isna().any()].tolist()
        raise ValueError(
            "incomplete price history exceeds tolerance "
            f"({incomplete_fraction:.2%}); affected tickers: {affected}"
        )
    return prices.loc[~incomplete_rows].astype(float)
