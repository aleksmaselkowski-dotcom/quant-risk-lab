import pandas as pd
import pytest

from quant_risk_lab.data import download_adjusted_close


def test_download_adjusted_close_extracts_and_orders_tickers(monkeypatch) -> None:
    dates = pd.to_datetime(["2026-01-01", "2026-01-02"])
    columns = pd.MultiIndex.from_product([["Close"], ["SPY", "TLT"]])
    provider_result = pd.DataFrame([[100.0, 90.0], [101.0, 91.0]], index=dates, columns=columns)
    monkeypatch.setattr("quant_risk_lab.data.yf.download", lambda *args, **kwargs: provider_result)

    result = download_adjusted_close(["TLT", "SPY", "TLT"], start="2026-01-01")

    assert result.columns.tolist() == ["TLT", "SPY"]
    assert result.loc[dates[0], "SPY"] == 100.0


def test_download_adjusted_close_handles_one_ticker_series(monkeypatch) -> None:
    provider_result = pd.DataFrame({"Close": [100.0, 101.0]})
    monkeypatch.setattr("quant_risk_lab.data.yf.download", lambda *args, **kwargs: provider_result)

    result = download_adjusted_close(["SPY"], start="2026-01-01")

    assert result.columns.tolist() == ["SPY"]


def test_download_adjusted_close_rejects_empty_inputs_and_results(monkeypatch) -> None:
    with pytest.raises(ValueError, match="at least one"):
        download_adjusted_close([], start="2026-01-01")

    monkeypatch.setattr("quant_risk_lab.data.yf.download", lambda *args, **kwargs: pd.DataFrame())
    with pytest.raises(ValueError, match="no observations"):
        download_adjusted_close(["SPY"], start="2026-01-01")


def test_download_adjusted_close_drops_a_small_number_of_incomplete_rows(monkeypatch) -> None:
    columns = pd.MultiIndex.from_product([["Close"], ["SPY", "TLT"]])
    values = [[100.0 + value, 90.0 + value] for value in range(200)]
    values[-1][1] = float("nan")
    provider_result = pd.DataFrame(values, columns=columns)
    monkeypatch.setattr("quant_risk_lab.data.yf.download", lambda *args, **kwargs: provider_result)

    result = download_adjusted_close(["SPY", "TLT"], start="2026-01-01")

    assert len(result) == 199
    assert not result.isna().any().any()


def test_download_adjusted_close_rejects_excessive_missing_history(monkeypatch) -> None:
    columns = pd.MultiIndex.from_product([["Close"], ["SPY", "TLT"]])
    provider_result = pd.DataFrame([[100.0, 90.0], [101.0, float("nan")]], columns=columns)
    monkeypatch.setattr("quant_risk_lab.data.yf.download", lambda *args, **kwargs: provider_result)

    with pytest.raises(ValueError, match="exceeds tolerance"):
        download_adjusted_close(["SPY", "TLT"], start="2026-01-01")


def test_download_adjusted_close_rejects_unavailable_ticker(monkeypatch) -> None:
    columns = pd.MultiIndex.from_product([["Close"], ["SPY", "BAD"]])
    provider_result = pd.DataFrame([[100.0, float("nan")]], columns=columns)
    monkeypatch.setattr("quant_risk_lab.data.yf.download", lambda *args, **kwargs: provider_result)

    with pytest.raises(ValueError, match="no price history"):
        download_adjusted_close(["SPY", "BAD"], start="2026-01-01")
