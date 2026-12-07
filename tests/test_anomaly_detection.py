import pandas as pd

from src.anomaly_detection import compare_methods, detect_iqr, detect_isolation_forest, recurring_mask
from tests.helpers import clean_frame


def food_rows(n=30, outlier=None):
    rows = [(f"F{i}", f"2026-01-{(i % 28) + 1:02d}", f"Meal {i}", "Food", "expense", str(100 + (i % 7) * 10)) for i in range(n)]
    if outlier:
        rows.append(("BIG", "2026-01-15", "Huge dinner", "Food", "expense", str(outlier)))
    return rows


def test_obvious_outlier_is_flagged_with_reason():
    flags = detect_iqr(clean_frame(food_rows(outlier=5000)))
    assert list(flags["transaction_id"]) == ["BIG"]
    reason = flags.loc[0, "reason"]
    assert "5,000" in reason and "Food" in reason and "above the usual upper limit" in reason


def test_identical_values_flag_nothing():
    rows = [(f"F{i}", "2026-01-05", f"Meal {i}", "Food", "expense", "100") for i in range(20)]
    assert detect_iqr(clean_frame(rows)).empty


def test_empty_and_single_row():
    assert detect_iqr(clean_frame([])).empty and detect_iqr(clean_frame(food_rows(1))).empty


def test_income_and_refunds_are_excluded():
    rows = food_rows() + [("I1", "2026-01-01", "Salary", "Salary", "income", "900000"),
                          ("R1", "2026-01-02", "Refund", "Food", "refund", "900000")]
    assert detect_iqr(clean_frame(rows)).empty


def test_small_category_uses_overall_fence():
    rows = food_rows() + [("S1", "2026-01-03", "Gift", "Shopping", "expense", "9000")]
    flags = detect_iqr(clean_frame(rows))
    assert "S1" in set(flags["transaction_id"]) and "overall" in flags.set_index("transaction_id").loc["S1", "reason"]


def test_recurring_fixed_charges_are_not_flagged():
    rows = food_rows() + [(f"R{i}", f"2026-{i + 1:02d}-01", "House rent", "Food", "expense", "15000") for i in range(6)]
    df = clean_frame(rows)
    assert detect_iqr(df, exclude_recurring=True).empty
    assert "R0" in set(detect_iqr(df, exclude_recurring=False)["transaction_id"])
    assert recurring_mask(df[df["type"] == "expense"]).sum() == 6


def test_never_uses_forbidden_words():
    flags = detect_iqr(clean_frame(food_rows(outlier=5000)))
    assert not flags["reason"].str.contains("fraud|suspicious", case=False).any()


def test_isolation_forest_flags_outlier_and_is_reproducible():
    df = clean_frame(food_rows(60, outlier=20000))
    a, b = detect_isolation_forest(df, contamination=0.03), detect_isolation_forest(df, contamination=0.03)
    assert "BIG" in set(a["transaction_id"]) and list(a["transaction_id"]) == list(b["transaction_id"])
    assert (a["reason"].str.len() > 0).all()


def test_isolation_forest_needs_enough_rows():
    assert detect_isolation_forest(clean_frame(food_rows(5))).empty


def test_compare_methods():
    df = clean_frame(food_rows(60, outlier=20000))
    both = compare_methods(detect_iqr(df), detect_isolation_forest(df, contamination=0.03))
    assert "BIG" in both["both"] and both["n_iqr"] >= 1
