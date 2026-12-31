from __future__ import annotations

import pandas as pd
import pytest

from pypricing import LogLogDemandModel, PanelColumns


def _panel(periods) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sku": ["a", "b"] * len(periods),
            "period": list(periods) * 2,
        }
    ).sample(frac=1.0, random_state=0)


@pytest.mark.parametrize(
    "periods",
    [
        range(10),
        pd.date_range("2024-01-01", periods=10, freq="W"),
        pd.date_range("2024-01-01", periods=10, freq="W", tz="UTC"),
    ],
)
def test_split_holds_out_the_latest_periods(periods):
    df = _panel(periods)
    train, test = LogLogDemandModel().train_test_split(df, test_size=0.2)

    held_out = list(periods)[-2:]
    assert len(test) == 4
    assert len(train) == 16
    assert set(pd.Index(test["period"])) == set(pd.Index(held_out))


def _week_model() -> LogLogDemandModel:
    return LogLogDemandModel(panel_columns=PanelColumns(period_col="week"))


def test_split_defaults_to_the_configured_period_column():
    df = _panel(range(10)).rename(columns={"period": "week"})
    train, test = _week_model().train_test_split(df, test_size=0.2)

    assert set(test["week"]) == {8, 9}
    assert set(train["week"]) == set(range(8))


def test_split_prefers_the_configured_column_over_one_named_period():
    df = _panel(range(10))
    df["week"] = 9 - df["period"]
    _, test = _week_model().train_test_split(df, test_size=0.2)

    assert set(test["week"]) == {8, 9}


def test_split_explicit_period_col_overrides_the_configured_one():
    df = _panel(range(10))
    df["week"] = 9 - df["period"]
    _, test = _week_model().train_test_split(df, test_size=0.2, period_col="period")

    assert set(test["period"]) == {8, 9}


def test_split_missing_configured_period_column_is_named():
    with pytest.raises(ValueError, match="Missing period column: 'week'"):
        _week_model().train_test_split(_panel(range(10)))


def test_fit_train_test_defaults_to_the_configured_period_column(monkeypatch):
    df = _panel(range(10))
    df["week"] = 9 - df["period"]
    df["quantity"] = 5.0
    model = _week_model()
    fitted = []

    def predict(frame, **kwargs):
        return frame.assign(
            quantity_mean=5.0,
            log_quantity_mean=1.0,
            quantity_hdi_lower=4.0,
            quantity_hdi_upper=6.0,
        )

    monkeypatch.setattr(model, "fit", lambda frame, **kwargs: fitted.append(frame))
    monkeypatch.setattr(model, "predict", predict)
    out = model.fit_train_test(df, test_size=0.2)

    assert set(fitted[0]["week"]) == set(range(8))
    assert set(out["test_predictions"]["week"]) == {8, 9}
