import numpy as np
import pandas as pd
import pytest

from quant_risk_lab.risk_attribution import parametric_var_attribution


def test_component_var_sums_to_total_portfolio_var() -> None:
    returns = pd.DataFrame(
        {
            "A": [0.01, -0.02, 0.015, -0.005, 0.007],
            "B": [-0.004, 0.009, -0.006, 0.011, -0.002],
            "C": [0.003, -0.008, 0.012, -0.004, 0.006],
        }
    )
    result = parametric_var_attribution(
        returns, {"A": 0.5, "B": 0.3, "C": 0.2}, portfolio_value=1_000_000
    )
    assert result.component_var.sum() == pytest.approx(result.portfolio_var)
    assert result.component_share.sum() == pytest.approx(1.0)


def test_equal_uncorrelated_assets_have_equal_risk_contributions() -> None:
    returns = pd.DataFrame({"A": [1.0, -1.0, 0.0, 0.0], "B": [0.0, 0.0, 1.0, -1.0]})
    result = parametric_var_attribution(returns, {"A": 0.5, "B": 0.5})
    assert result.component_var["A"] == pytest.approx(result.component_var["B"])
    assert result.component_share["A"] == pytest.approx(0.5)
    assert result.component_share["B"] == pytest.approx(0.5)


def test_hedging_asset_can_have_negative_component_var() -> None:
    factor = np.array([0.02, -0.01, 0.015, -0.025, 0.01, -0.005])
    returns = pd.DataFrame({"Risk asset": factor, "Hedge": -factor})
    result = parametric_var_attribution(returns, {"Risk asset": 0.75, "Hedge": 0.25})
    assert result.component_var["Risk asset"] > 0
    assert result.component_var["Hedge"] < 0


@pytest.mark.parametrize(
    ("returns", "weights", "kwargs", "message"),
    [
        (pd.DataFrame(), {"A": 1.0}, {}, "at least two"),
        (pd.DataFrame({"A": [0.01, np.nan]}), {"A": 1.0}, {}, "complete"),
        (pd.DataFrame({"A": [0.01, -0.01]}), {"B": 1.0}, {}, "ticker mismatch"),
        (pd.DataFrame({"A": [0.01, -0.01]}), {"A": 1.0}, {"confidence": 1.0}, "confidence"),
        (
            pd.DataFrame({"A": [0.01, -0.01]}),
            {"A": 1.0},
            {"portfolio_value": 0},
            "portfolio_value",
        ),
        (pd.DataFrame({"A": [0.01, 0.01]}), {"A": 1.0}, {}, "variance"),
    ],
)
def test_attribution_rejects_invalid_inputs(
    returns: pd.DataFrame, weights: dict, kwargs: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        parametric_var_attribution(returns, weights, **kwargs)
