"""Cleaning, validation and merging. No Streamlit, no charts."""
import re
from datetime import date as date_cls

import pandas as pd

from src.config import (ALL_CATEGORIES, DATE_FORMAT, DEFAULT_CATEGORY, EXPENSE_CATEGORIES,
                        INCOME_CATEGORIES, MAX_AMOUNT, MISSING_DESCRIPTION, REQUIRED_COLUMNS,
                        TRANSACTION_TYPES)

CLEAN_COLUMNS = REQUIRED_COLUMNS + ["month", "year", "weekday"]
REJECT_REASONS = ["missing_id", "invalid_type", "invalid_date", "invalid_amount",
                  "non_positive_amount", "duplicate_id"]


def empty_clean_frame():
    return pd.DataFrame({
        "transaction_id": pd.Series(dtype="object"), "date": pd.Series(dtype="datetime64[ns]"),
        "description": pd.Series(dtype="object"), "category": pd.Series(dtype="object"),
        "type": pd.Series(dtype="object"), "amount": pd.Series(dtype="float64"),
        "month": pd.Series(dtype="datetime64[ns]"), "year": pd.Series(dtype="int64"),
        "weekday": pd.Series(dtype="object")})


def add_time_columns(df):
    """Add month (first day of month), year and weekday name to a frame that has a datetime `date`."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out["month"] = out["date"].dt.to_period("M").dt.to_timestamp()
    out["year"] = out["date"].dt.year.astype("int64")
    out["weekday"] = out["date"].dt.day_name()
    return out


def _text(series):
    """Strip spaces; empty strings become missing values."""
    s = series.astype("string").str.strip()
    return s.mask(s == "", pd.NA)


def clean_transactions(raw_df):
    """Clean a raw (all-text) frame.

    Returns (clean_df, rejected_df, report). Nothing is silently dropped: every rejected
    row keeps its original values plus a `reject_reason` and its file `row_number`.
    """
    raw = raw_df.copy()
    for col in REQUIRED_COLUMNS:
        if col not in raw.columns:
            raw[col] = pd.NA
    raw = raw[REQUIRED_COLUMNS].reset_index(drop=True)

    report = {"rows_in": int(len(raw)), "rows_clean": 0, "rows_rejected": 0,
              "reject_reasons": {}, "categories_filled": 0, "descriptions_filled": 0}
    if raw.empty:
        rejected = raw.copy()
        rejected["reject_reason"] = pd.Series(dtype="object")
        rejected.insert(0, "row_number", pd.Series(dtype="int64"))
        return empty_clean_frame(), rejected, report

    df = pd.DataFrame({c: _text(raw[c]) for c in REQUIRED_COLUMNS})
    df["type"] = df["type"].str.lower()
    parsed_date = pd.to_datetime(df["date"], format=DATE_FORMAT, errors="coerce")
    amount_text = df["amount"].str.replace(r"[₹,\s]", "", regex=True)
    amount = pd.to_numeric(amount_text, errors="coerce")

    reason = pd.Series([None] * len(df), dtype="object")

    def mark(mask, why):
        reason[mask.fillna(True).to_numpy() & reason.isna().to_numpy()] = why

    mark(df["transaction_id"].isna(), "missing_id")
    mark(~df["type"].isin(TRANSACTION_TYPES), "invalid_type")
    mark(parsed_date.isna(), "invalid_date")
    mark(amount.isna() | ~amount.abs().lt(float("inf")), "invalid_amount")
    mark(amount <= 0, "non_positive_amount")
    # duplicates are judged among otherwise valid rows: the first valid occurrence wins
    valid_so_far = reason.isna()
    dup = df["transaction_id"].where(valid_so_far).duplicated(keep="first") & valid_so_far
    mark(dup, "duplicate_id")

    ok = reason.isna().to_numpy()
    clean = pd.DataFrame({
        "transaction_id": df["transaction_id"][ok].astype(object),
        "date": parsed_date[ok],
        "description": df["description"][ok].astype(object),
        "category": df["category"][ok].astype(object),
        "type": df["type"][ok].astype(object),
        "amount": amount[ok].astype(float),
    })
    report["descriptions_filled"] = int(clean["description"].isna().sum())
    clean["description"] = clean["description"].where(clean["description"].notna(), MISSING_DESCRIPTION)
    clean["category"] = clean["category"].map(lambda x: x.title() if isinstance(x, str) else x)
    missing_cat = clean["category"].isna()
    report["categories_filled"] = int(missing_cat.sum())
    clean["category"] = clean["category"].where(~missing_cat, DEFAULT_CATEGORY)
    clean = add_time_columns(clean).sort_values(["date", "transaction_id"]).reset_index(drop=True)
    clean = clean[CLEAN_COLUMNS]

    rejected = raw[~ok].copy()
    rejected.insert(0, "row_number", (rejected.index + 2).astype("int64"))   # +2: header line + 1-based
    rejected["reject_reason"] = reason[~ok].to_numpy()
    rejected = rejected.reset_index(drop=True)

    report["rows_clean"] = int(len(clean))
    report["rows_rejected"] = int(len(rejected))
    report["reject_reasons"] = {k: int(v) for k, v in rejected["reject_reason"].value_counts().items()}
    return clean, rejected, report


# ----------------------------------------------------------------------------- single-record validation
def next_transaction_id(existing_ids, prefix="U"):
    """Next free id such as U0001 (user-added transactions use the U prefix)."""
    nums = [int(m.group(1)) for i in existing_ids
            if (m := re.fullmatch(rf"{prefix}(\d+)", str(i)))]
    return f"{prefix}{(max(nums) + 1 if nums else 1):04d}"


def validate_new_transaction(record, existing_ids, today=None):
    """Return a list of friendly error messages (empty list = valid).

    Rules: id present and unique; date valid and not in the future; description present;
    type allowed; category allowed for that type; amount numeric, > 0 and <= MAX_AMOUNT.
    """
    errors = []
    existing = set(map(str, existing_ids))
    today = pd.Timestamp(today or date_cls.today())

    tid = str(record.get("transaction_id") or "").strip()
    if not tid:
        errors.append("Transaction ID is required.")
    elif tid in existing:
        errors.append(f"Transaction ID {tid} already exists.")

    raw_date = record.get("date")
    parsed = pd.to_datetime(str(raw_date).strip(), format=DATE_FORMAT, errors="coerce") if raw_date is not None else pd.NaT
    if hasattr(raw_date, "strftime"):
        parsed = pd.Timestamp(raw_date)
    if pd.isna(parsed):
        errors.append("Date must be a valid date in YYYY-MM-DD format.")
    elif parsed.normalize() > today.normalize():
        errors.append("Date cannot be in the future.")

    if not str(record.get("description") or "").strip():
        errors.append("Description cannot be empty.")

    ttype = str(record.get("type") or "").strip().lower()
    if ttype not in TRANSACTION_TYPES:
        errors.append("Type must be income, expense or refund.")

    category = str(record.get("category") or "").strip().title()
    if category not in ALL_CATEGORIES:
        errors.append("Category must be one of: " + ", ".join(ALL_CATEGORIES) + ".")
    elif ttype == "income" and category not in INCOME_CATEGORIES + [DEFAULT_CATEGORY]:
        errors.append("Income must use an income category (Salary, Freelance or Other).")
    elif ttype in ("expense", "refund") and category not in EXPENSE_CATEGORIES:
        errors.append("Expenses and refunds must use an expense category, not an income one.")

    try:
        amount = float(str(record.get("amount")).replace(",", "").strip())
        if amount != amount or amount in (float("inf"), float("-inf")):
            raise ValueError
        if amount <= 0:
            errors.append("Amount must be greater than 0.")
        elif amount > MAX_AMOUNT:
            errors.append(f"Amount cannot exceed {MAX_AMOUNT:,.0f}.")
    except (TypeError, ValueError):
        errors.append("Amount must be a number.")
    return errors


def record_to_frame(record):
    """Turn a validated record dict into a one-row clean frame."""
    row = pd.DataFrame([{
        "transaction_id": str(record["transaction_id"]).strip(),
        "date": pd.Timestamp(record["date"]),
        "description": str(record["description"]).strip(),
        "category": str(record["category"]).strip().title(),
        "type": str(record["type"]).strip().lower(),
        "amount": float(str(record["amount"]).replace(",", "")),
    }])
    return add_time_columns(row)[CLEAN_COLUMNS]


def append_transactions(existing, new):
    """Append `new` to `existing`. Rows whose id already exists are returned separately.

    Returns (combined_df, collided_df).
    """
    if existing is None or existing.empty:
        return new.sort_values(["date", "transaction_id"]).reset_index(drop=True), new.iloc[0:0]
    clash = new["transaction_id"].isin(set(existing["transaction_id"]))
    combined = pd.concat([existing, new[~clash]], ignore_index=True)
    combined = combined.sort_values(["date", "transaction_id"]).reset_index(drop=True)
    return combined, new[clash].reset_index(drop=True)


def to_export_csv(clean):
    """Clean frame -> CSV bytes in the original schema (UTF-8 with BOM so Excel opens it correctly)."""
    out = clean[REQUIRED_COLUMNS].copy()
    out["date"] = pd.to_datetime(out["date"]).dt.strftime(DATE_FORMAT)
    out["amount"] = out["amount"].map(lambda v: f"{v:.2f}")
    return out.to_csv(index=False).encode("utf-8-sig")
