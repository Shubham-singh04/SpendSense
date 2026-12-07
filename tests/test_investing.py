import pandas as pd
import pytest

from src.investing import (INVESTMENT_OPTIONS, investable_amount, scenario_growth, scenario_summary, sip_projection)
from tests.helpers import clean_frame


def months_of(n, income, expense, start="2025-01-01"):
    """n complete months; salary on the 1st, one expense on the last day (so every month is complete)."""
    rows = []
    for i, m in enumerate(pd.date_range(start, periods=n, freq="MS")):
        rows.append((f"I{i}", m.strftime("%Y-%m-%d"), "Salary", "Salary", "income", str(income)))
        rows.append((f"E{i}", (m + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d"), "Spend", "Food", "expense", str(expense)))
    return clean_frame(rows)


def test_can_invest_when_emergency_fund_is_covered():
    r = investable_amount(months_of(6, 10000, 4000), months=6, emergency_months=6)
    assert r["status"] == "can_invest"
    assert (r["avg_savings"], r["avg_expense"], r["emergency_target"], r["saved_so_far"]) == (6000, 4000, 24000, 36000)
    assert r["surplus"] == 12000 and r["suggested_monthly"] == 3000          # half of the 6,000 average


def test_build_buffer_first_and_months_to_target():
    r = investable_amount(months_of(3, 10000, 8000), emergency_months=6)
    assert r["status"] == "build_buffer"
    assert (r["emergency_target"], r["saved_so_far"], r["shortfall"]) == (48000, 6000, 42000)
    assert r["months_to_target"] == pytest.approx(21.0) and r["suggested_monthly"] == 0


def test_negative_savings_means_nothing_to_invest():
    r = investable_amount(months_of(6, 10000, 12000))
    assert r["status"] == "negative" and r["suggested_monthly"] == 0 and "nothing free to invest" in r["message"]


def test_not_enough_data_and_empty():
    assert investable_amount(months_of(2, 10000, 4000))["status"] == "not_enough_data"
    assert investable_amount(clean_frame([]))["status"] == "not_enough_data"
    assert investable_amount(None)["status"] == "not_enough_data"


def test_partial_month_is_not_counted():
    df = months_of(4, 10000, 4000)
    partial = clean_frame([("P1", "2025-05-02", "Spend", "Food", "expense", "99999")])
    both = pd.concat([df, partial], ignore_index=True)
    r = investable_amount(both)
    assert r["n_months"] == 4 and r["avg_expense"] == 4000


def test_months_parameter_limits_the_averaging_window():
    rows = []
    for i, m in enumerate(pd.date_range("2025-01-01", periods=6, freq="MS")):
        rows.append((f"I{i}", m.strftime("%Y-%m-%d"), "Salary", "Salary", "income", "10000"))
        rows.append((f"E{i}", (m + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d"), "Spend", "Food", "expense", "2000" if i < 3 else "6000"))
    df = clean_frame(rows)
    assert investable_amount(df, months=3)["avg_savings"] == 4000          # last three months only
    assert investable_amount(df, months=6)["avg_savings"] == 6000


# ----------------------------------------------------------------------------- what-if arithmetic
def test_zero_return_is_just_the_money_paid_in():
    r = sip_projection(1000, 1, 0)
    assert r["invested"] == r["final_value"] == 12000 and r["gain"] == 0


def test_twelve_percent_for_one_year_matches_the_annuity_formula():
    r = sip_projection(1000, 1, 12)
    assert r["final_value"] == pytest.approx(12646.9, abs=0.5) and r["invested"] == 12000


def test_negative_return_finishes_below_invested():
    r = sip_projection(1000, 5, -3)
    assert r["final_value"] < r["invested"] and r["gain"] < 0


def test_inflation_adjusts_value_down_and_zero_inputs_are_safe():
    r = sip_projection(1000, 10, 8, inflation_pct=5)
    assert r["real_value"] < r["final_value"]
    assert sip_projection(0, 10, 8)["final_value"] == 0 and sip_projection(1000, 0, 8)["final_value"] == 0


def test_higher_assumed_return_gives_higher_value():
    g = scenario_growth(2000, 10, {"low": 4, "mid": 8, "high": 12})
    last = g.iloc[-1]
    assert last["low"] < last["mid"] < last["high"] and last["invested"] == 240000 and g["year"].iloc[0] == 0 and g.iloc[0]["mid"] == 0


def test_scenario_summary_table_shape():
    t = scenario_summary(5000, 10, {"A": 4, "B": 8}, 5)
    assert list(t["Scenario"]) == ["A", "B"] and t.shape[1] == 6


def test_options_table_has_no_hardcoded_rates_or_picks():
    text = INVESTMENT_OPTIONS.to_string()
    assert "%" not in text                                           # nothing that can go stale
    assert not any(n in text for n in ["Reliance", "TCS", "Infosys", "HDFC"])
