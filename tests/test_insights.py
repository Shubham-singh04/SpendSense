import pandas as pd

from src.insights import generate_insights
from tests.helpers import clean_frame


def two_months(prev_food, cur_food, prev_other=1000, cur_other=1000):
    return clean_frame([
        ("1", "2026-01-01", "Salary", "Salary", "income", "10000"),
        ("2", "2026-01-10", "Swiggy", "Food", "expense", str(prev_food)),
        ("3", "2026-01-12", "Uber", "Travel", "expense", str(prev_other)),
        ("4", "2026-02-01", "Salary", "Salary", "income", "10000"),
        ("5", "2026-02-10", "Swiggy", "Food", "expense", str(cur_food)),
        ("6", "2026-02-12", "Uber", "Travel", "expense", str(cur_other)),
    ])


def kinds(insights):
    return [i.kind for i in insights]


def test_category_change_reported_above_threshold():
    ins = generate_insights(two_months(1000, 1500), "2026-02-01")
    change = [i for i in ins if i.kind == "category_change"]
    assert len(change) == 1 and "Food" in change[0].message and "50%" in change[0].message


def test_no_category_change_below_threshold():
    assert "category_change" not in kinds(generate_insights(two_months(1000, 1100), "2026-02-01"))


def test_no_category_change_when_previous_too_small():
    assert "category_change" not in kinds(generate_insights(two_months(100, 400), "2026-02-01"))


def test_single_month_has_no_comparison_insights():
    one = clean_frame([("1", "2026-01-01", "Salary", "Salary", "income", "1000"),
                       ("2", "2026-01-10", "Swiggy", "Food", "expense", "300")])
    ks = kinds(generate_insights(one, "2026-01-01"))
    assert "total_change" not in ks and "category_change" not in ks and "savings_rate" not in ks
    assert "top_category" in ks and "largest_transaction" in ks


def test_zero_previous_month_gives_no_percentage_insight():
    df = clean_frame([("1", "2026-01-01", "Salary", "Salary", "income", "1000"),
                      ("2", "2026-02-10", "Swiggy", "Food", "expense", "300")])
    assert "total_change" not in kinds(generate_insights(df, "2026-02-01"))


def test_budget_exceeded_and_not_exceeded():
    df = two_months(1000, 1000)
    assert "budget" in kinds(generate_insights(df, "2026-02-01", budget=1500))
    assert "budget" not in kinds(generate_insights(df, "2026-02-01", budget=5000))
    assert "budget" not in kinds(generate_insights(df, "2026-02-01", budget=None))


def test_text_is_built_from_data():
    a = generate_insights(two_months(1000, 1500), "2026-02-01")
    b = generate_insights(two_months(1000, 2000), "2026-02-01")
    assert [i.message for i in a] != [i.message for i in b]


def test_empty_data_and_sorting():
    assert generate_insights(clean_frame([])) == []
    ins = generate_insights(two_months(1000, 2000), "2026-02-01", budget=1000)
    assert [i.importance for i in ins] == sorted([i.importance for i in ins], reverse=True)
    assert ins[0].kind == "budget"
