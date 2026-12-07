import pandas as pd

from src.data_cleaning import (append_transactions, clean_transactions, next_transaction_id, record_to_frame,
                               to_export_csv, validate_new_transaction)
from tests.helpers import clean_frame, raw_frame

GOOD = ("T1", "2026-01-05", "Swiggy order", "Food", "expense", "300")


def run(rows):
    return clean_transactions(raw_frame(rows))


def test_valid_row_kept():
    clean, rejected, rep = run([GOOD])
    assert len(clean) == 1 and rejected.empty and rep["rows_clean"] == 1
    assert clean.loc[0, "month"] == pd.Timestamp("2026-01-01") and clean.loc[0, "weekday"] == "Monday"


def test_invalid_date_rejected():
    _, rejected, rep = run([GOOD, ("T2", "not a date", "x", "Food", "expense", "10")])
    assert rejected.loc[0, "reject_reason"] == "invalid_date" and rep["reject_reasons"] == {"invalid_date": 1}


def test_impossible_and_wrong_format_dates_rejected():
    _, rejected, _ = run([("T2", "2026-02-30", "x", "Food", "expense", "10"), ("T3", "05/01/2026", "x", "Food", "expense", "10")])
    assert set(rejected["reject_reason"]) == {"invalid_date"} and len(rejected) == 2


def test_missing_and_text_amount_rejected():
    _, rejected, _ = run([("T2", "2026-01-05", "x", "Food", "expense", None), ("T3", "2026-01-05", "x", "Food", "expense", "abc")])
    assert list(rejected["reject_reason"]) == ["invalid_amount", "invalid_amount"]


def test_zero_and_negative_amount_rejected():
    _, rejected, _ = run([("T2", "2026-01-05", "x", "Food", "expense", "-250"), ("T3", "2026-01-05", "x", "Food", "expense", "0")])
    assert list(rejected["reject_reason"]) == ["non_positive_amount"] * 2


def test_duplicate_id_keeps_first():
    first = ("T1", "2026-01-05", "first", "Food", "expense", "100")
    second = ("T1", "2026-01-06", "second", "Food", "expense", "999")
    clean, rejected, _ = run([first, second])
    assert list(clean["description"]) == ["first"] and rejected.loc[0, "reject_reason"] == "duplicate_id"


def test_duplicate_of_invalid_row_does_not_hide_valid_row():
    bad_first = ("T1", "not a date", "bad", "Food", "expense", "100")
    good_second = ("T1", "2026-01-06", "good", "Food", "expense", "100")
    clean, rejected, _ = run([bad_first, good_second])
    assert list(clean["description"]) == ["good"] and list(rejected["reject_reason"]) == ["invalid_date"]


def test_missing_id_and_unknown_type_rejected():
    _, rejected, _ = run([(None, "2026-01-05", "x", "Food", "expense", "10"), ("T2", "2026-01-05", "x", "Food", "transfer", "10")])
    assert list(rejected["reject_reason"]) == ["missing_id", "invalid_type"]


def test_missing_category_filled_and_counted():
    clean, _, rep = run([("T1", "2026-01-05", "x", None, "expense", "10"), ("T2", "2026-01-05", "x", "  ", "expense", "10")])
    assert list(clean["category"]) == ["Other", "Other"] and rep["categories_filled"] == 2


def test_whitespace_and_case_normalised():
    clean, _, _ = run([("  T1 ", " 2026-01-05 ", "  Swiggy  ", " food ", " EXPENSE ", " 1,200 ")])
    r = clean.iloc[0]
    assert (r["transaction_id"], r["description"], r["category"], r["type"], r["amount"]) == ("T1", "Swiggy", "Food", "expense", 1200.0)


def test_empty_dataframe():
    clean, rejected, rep = clean_transactions(pd.DataFrame())
    assert clean.empty and rejected.empty and rep["rows_in"] == 0


def test_rows_in_equals_clean_plus_rejected():
    rows = [GOOD, ("T2", "bad", "x", "Food", "expense", "10"), ("T1", "2026-01-05", "dup", "Food", "expense", "5")]
    _, _, rep = run(rows)
    assert rep["rows_in"] == rep["rows_clean"] + rep["rows_rejected"] == 3


def test_rejected_keeps_original_row_number():
    _, rejected, _ = run([GOOD, ("T2", "bad", "x", "Food", "expense", "10")])
    assert rejected.loc[0, "row_number"] == 3          # header is line 1, first data row line 2


# ----------------------------------------------------------------------------- single-record validation
VALID = {"transaction_id": "U1", "date": "2026-01-05", "description": "Lunch", "category": "Food",
         "type": "expense", "amount": "250"}


def errs(**changes):
    return validate_new_transaction({**VALID, **changes}, ["T1"], today="2026-06-01")


def test_valid_record_has_no_errors():
    assert errs() == []


def test_each_invalid_field_gives_a_message():
    assert "Amount must be greater than 0." in errs(amount=0)
    assert "Amount must be a number." in errs(amount="abc")
    assert any("already exists" in e for e in errs(transaction_id="T1"))
    assert "Description cannot be empty." in errs(description="  ")
    assert any("Type must be" in e for e in errs(type="gift"))
    assert any("valid date" in e for e in errs(date="2026-13-45"))
    assert any("future" in e for e in errs(date="2026-12-01"))
    assert any("Category must be" in e for e in errs(category="Nonsense"))
    assert any("income category" in e for e in errs(type="income", category="Food"))
    assert any("expense category" in e for e in errs(category="Salary"))
    assert any("cannot exceed" in e for e in errs(amount=5_000_000))


def test_next_transaction_id():
    assert next_transaction_id([]) == "U0001"
    assert next_transaction_id(["T1", "U0004", "U0002"]) == "U0005"


def test_append_skips_existing_ids():
    existing = clean_frame([GOOD])
    new = clean_frame([GOOD, ("T9", "2026-01-06", "y", "Food", "expense", "5")])
    combined, collided = append_transactions(existing, new)
    assert len(combined) == 2 and list(collided["transaction_id"]) == ["T1"]


def test_record_to_frame_and_export_roundtrip():
    frame = record_to_frame({**VALID, "amount": "1,250.5"})
    assert frame.loc[0, "amount"] == 1250.5 and frame.loc[0, "month"] == pd.Timestamp("2026-01-01")
    assert to_export_csv(frame).decode("utf-8-sig").splitlines()[1] == "U1,2026-01-05,Lunch,Food,expense,1250.50"
