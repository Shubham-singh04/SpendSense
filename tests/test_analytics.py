import math

import pandas as pd
import pytest

from src.analytics import (average_daily_expense, average_monthly_expense, calculate_kpis, category_breakdown,
                           category_change_table, compare_with_previous_month, filter_transactions, fixed_vs_variable,
                           is_partial_month, latest_complete_month, monthly_summary, safe_pct_change,
                           spending_concentration, top_transactions, weekday_spending)
from tests.helpers import clean_frame

ROWS = [
    ("1", "2026-01-01", "Salary", "Salary", "income", "1000"),
    ("2", "2026-01-10", "Food", "Food", "expense", "300"),
    ("3", "2026-01-20", "Bus", "Travel", "expense", "100"),
    ("4", "2026-01-25", "Refund", "Food", "refund", "100"),
    ("5", "2026-02-01", "Salary", "Salary", "income", "1000"),
    ("6", "2026-02-28", "Food", "Food", "expense", "600"),
]


def test_safe_pct_change():
    assert safe_pct_change(150, 100) == 50.0
    assert safe_pct_change(50, 100) == -50.0
    assert safe_pct_change(10, 0) is None and safe_pct_change(10, None) is None
    assert safe_pct_change(float("nan"), 5) is None


def test_kpis_income_and_expenses():
    k = calculate_kpis(clean_frame([("1", "2026-01-01", "s", "Salary", "income", "1000"),
                                    ("2", "2026-01-02", "f", "Food", "expense", "400")]))
    assert k["net_savings"] == 600 and k["savings_rate"] == 60.0


def test_refund_reduces_net_expense():
    k = calculate_kpis(clean_frame([("1", "2026-01-02", "f", "Food", "expense", "400"),
                                    ("2", "2026-01-03", "r", "Food", "refund", "100")]))
    assert k["net_expense"] == 300 and k["total_income"] == 0


def test_zero_income_gives_none_savings_rate():
    k = calculate_kpis(clean_frame([("1", "2026-01-02", "f", "Food", "expense", "400")]))
    assert k["savings_rate"] is None and k["net_savings"] == -400


def test_empty_data_does_not_crash():
    empty = clean_frame([])
    assert calculate_kpis(empty)["net_expense"] == 0
    assert monthly_summary(empty).empty and category_breakdown(empty).empty
    assert average_daily_expense(empty) == 0 and average_monthly_expense(empty) == 0
    assert compare_with_previous_month(empty)["current"] is None
    assert top_transactions(empty).empty and category_change_table(empty).empty
    assert weekday_spending(empty)["total"].sum() == 0


def test_monthly_summary_values():
    s = monthly_summary(clean_frame(ROWS)).set_index("month")
    jan = s.loc[pd.Timestamp("2026-01-01")]
    assert (jan["income"], jan["expense"], jan["refunds"], jan["net_expense"], jan["savings"]) == (1000, 400, 100, 300, 700)
    assert s.loc[pd.Timestamp("2026-02-01"), "savings_rate"] == pytest.approx(40.0)


def test_category_breakdown_nets_refunds_and_sums_to_100():
    b = category_breakdown(clean_frame(ROWS))
    food = b[b["category"] == "Food"].iloc[0]
    assert food["net_expense"] == 800 and b["pct"].sum() == pytest.approx(100.0)


def test_compare_previous_month():
    df = clean_frame(ROWS)
    c = compare_with_previous_month(df, "2026-02-01", "net_expense")
    assert c["current"] == 600 and c["previous"] == 300 and c["change_pct"] == 100.0


def test_compare_previous_month_missing_or_zero():
    one_month = clean_frame(ROWS[:4])
    c = compare_with_previous_month(one_month, "2026-01-01")
    assert c["previous"] is None and c["change_pct"] is None
    zero_prev = clean_frame([("1", "2026-01-01", "s", "Salary", "income", "100"),
                             ("2", "2026-02-03", "f", "Food", "expense", "50")])
    c = compare_with_previous_month(zero_prev, "2026-02-01")
    assert c["previous"] == 0 and c["change_pct"] is None


def test_category_change_table():
    t = category_change_table(clean_frame(ROWS), "2026-02-01").set_index("category")
    assert t.loc["Food", "current"] == 600 and t.loc["Food", "previous"] == 200
    assert t.loc["Food", "change_pct"] == 200.0 and t.loc["Travel", "current"] == 0


def test_average_daily_expense_uses_calendar_days():
    df = clean_frame([("1", "2026-01-01", "f", "Food", "expense", "100"), ("2", "2026-01-10", "f", "Food", "expense", "100")])
    assert average_daily_expense(df) == pytest.approx(200 / 10)          # 10 calendar days, not 2 transaction days
    assert average_daily_expense(df, "2026-01-01", "2026-01-20") == pytest.approx(10.0)


def test_average_monthly_expense():
    assert average_monthly_expense(clean_frame(ROWS)) == pytest.approx((300 + 600) / 2)


def test_filter_transactions():
    df = clean_frame(ROWS)
    assert len(filter_transactions(df, "2026-02-01", "2026-02-28")) == 2          # end date inclusive
    assert set(filter_transactions(df, categories=["Travel"])["category"]) == {"Travel"}
    assert set(filter_transactions(df, types=["income"])["type"]) == {"income"}
    assert len(filter_transactions(df)) == len(df)


def test_top_transactions_only_expenses_sorted():
    t = top_transactions(clean_frame(ROWS), 2)
    assert list(t["amount"]) == [600, 300]


def test_partial_month_detection():
    complete = clean_frame([("1", "2026-01-01", "f", "Food", "expense", "1"), ("2", "2026-01-31", "f", "Food", "expense", "1")])
    partial = clean_frame([("1", "2026-01-01", "f", "Food", "expense", "1"), ("2", "2026-02-01", "f", "Food", "expense", "1"),
                           ("3", "2026-02-04", "f", "Food", "expense", "1")])
    assert not is_partial_month(complete) and is_partial_month(partial)
    assert latest_complete_month(partial) == pd.Timestamp("2026-01-01")


def test_weekday_and_concentration_and_fixed_variable():
    df = clean_frame(ROWS + [("7", "2026-02-02", "Rent", "Bills", "expense", "500")])
    w = weekday_spending(df)
    assert list(w["weekday"])[0] == "Monday" and w["count"].sum() == 4
    assert spending_concentration(df, 1) == pytest.approx(df.pipe(category_breakdown)["pct"].iloc[0])
    fv = fixed_vs_variable(df).set_index("month")
    assert fv.loc[pd.Timestamp("2026-02-01"), "fixed"] == 500
