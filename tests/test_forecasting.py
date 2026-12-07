import numpy as np
import pandas as pd
import pytest

from src.forecasting import (FEATURE_COLUMNS, baseline_prediction, check_forecast_readiness, chronological_split,
                             evaluate_models, fill_gaps, find_gap_months, forecast_next_month, mae, make_features,
                             monthly_expense_series, rmse)
from tests.helpers import clean_frame, monthly_rows


def series_of(n, start="2023-01-01", base=1000.0, step=50.0):
    return monthly_expense_series(clean_frame(monthly_rows(n, start, base, step)))


def test_series_net_of_refunds_and_excludes_partial_month():
    rows = [("1", "2026-01-05", "f", "Food", "expense", "400"), ("2", "2026-01-31", "r", "Food", "refund", "100"),
            ("3", "2026-02-01", "f", "Food", "expense", "50"), ("4", "2026-02-04", "f", "Food", "expense", "50")]
    s = monthly_expense_series(clean_frame(rows))
    assert list(s.values) == [300.0] and s.index[0] == pd.Timestamp("2026-01-01")      # Feb is partial


def test_gaps_are_nan_not_zero_and_can_be_filled():
    rows = [("1", "2026-01-31", "f", "Food", "expense", "100"), ("2", "2026-03-31", "f", "Food", "expense", "300")]
    s = monthly_expense_series(clean_frame(rows))
    assert len(s) == 3 and find_gap_months(s) == [pd.Timestamp("2026-02-01")]
    assert fill_gaps(s).iloc[1] == 200.0


def test_empty_series():
    assert monthly_expense_series(clean_frame([])).empty
    assert check_forecast_readiness(monthly_expense_series(clean_frame([])))["status"] == "none"


@pytest.mark.parametrize("n,status", [(1, "none"), (2, "none"), (3, "baseline_only"), (5, "baseline_only"),
                                      (11, "baseline_only"), (12, "ml_ok"), (24, "ml_ok")])
def test_readiness_gate(n, status):
    assert check_forecast_readiness(series_of(n))["status"] == status


def test_no_forecast_with_one_or_two_months():
    for n in (1, 2):
        r = forecast_next_month(series_of(n))
        assert r["status"] == "none" and r["predicted"] is None and "reliable forecast" in r["message"]


def test_baseline_forecast_for_five_months():
    s = series_of(5)                                  # 1000, 1050, 1100, 1150, 1200
    r = forecast_next_month(s)
    assert r["status"] == "baseline_only" and r["method"] in ("moving_average", "naive")
    assert r["predicted"] == pytest.approx(1150.0) or r["predicted"] == pytest.approx(1200.0)
    assert r["next_month"] == pd.Timestamp("2023-06-01") and r["evaluation"] is None and r["warnings"]


def test_three_months_has_no_error_estimate_but_no_crash():
    r = forecast_next_month(series_of(3))
    assert r["predicted"] == pytest.approx(1050.0) and r["mae"] is None and r["low"] is None


def test_ml_forecast_with_24_months():
    r = forecast_next_month(series_of(24))
    assert r["status"] == "ml_ok" and r["evaluation"] is not None and r["predicted"] > 0
    assert r["low"] <= r["predicted"] <= r["high"]
    assert set(r["evaluation"]["table"]["model"]) >= {"naive", "moving_average", "ridge", "random_forest"}


def test_baseline_predictions_use_only_past_values():
    s = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0], index=pd.date_range("2023-01-01", periods=5, freq="MS"))
    assert baseline_prediction(s, 4, "naive") == 40.0
    assert baseline_prediction(s, 4, "moving_average") == 30.0         # mean(20,30,40)
    assert baseline_prediction(s, 2, "moving_average") is None
    assert baseline_prediction(s, 4, "seasonal_naive") is None


def test_mae_and_rmse_by_hand():
    assert mae([100, 200], [110, 180]) == 15.0
    assert rmse([100, 200], [110, 180]) == pytest.approx(np.sqrt((100 + 400) / 2))


def test_features_never_use_the_current_value():
    s = pd.Series(np.arange(1, 25, dtype=float) * 100, index=pd.date_range("2023-01-01", periods=24, freq="MS"))
    base = make_features(s)
    t = base.index[10]
    changed = s.copy()
    changed.loc[t] = 999999.0                                           # change only the target month
    after = make_features(changed)
    assert (after.loc[t, FEATURE_COLUMNS] == base.loc[t, FEATURE_COLUMNS]).all()
    assert after.loc[t, "target"] != base.loc[t, "target"]


def test_lag_1_equals_previous_target():
    feats = make_features(series_of(10))
    assert (feats["lag_1"].iloc[1:].values == feats["target"].iloc[:-1].values).all()
    assert feats["roll_mean_3"].iloc[0] == pytest.approx(feats[["lag_1", "lag_2", "lag_3"]].iloc[0].mean())


def test_chronological_split_keeps_order():
    feats = make_features(series_of(24))
    train, test = chronological_split(feats)
    assert train.index.max() < test.index.min() and len(train) + len(test) == len(feats)
    assert list(train.index) == sorted(train.index)


def test_evaluation_is_reproducible():
    s = series_of(24)
    a, b = evaluate_models(s)["table"], evaluate_models(s)["table"]
    pd.testing.assert_frame_equal(a, b)


def test_evaluate_models_none_when_too_short():
    assert evaluate_models(series_of(8)) is None
