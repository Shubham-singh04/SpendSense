"""Tiny hand-built data for tests (answers can be calculated in your head)."""
import pandas as pd

from src.data_cleaning import clean_transactions


def raw_frame(rows):
    """rows: list of (id, date, description, category, type, amount) tuples -> raw all-text frame."""
    return pd.DataFrame(rows, columns=["transaction_id", "date", "description", "category", "type", "amount"],
                        dtype="object")


def clean_frame(rows):
    clean, _, _ = clean_transactions(raw_frame(rows))
    return clean


def monthly_rows(n_months, start="2023-01-01", base=1000.0, step=50.0, prefix="M"):
    """One salary + one expense per month; expense grows by `step` each month (complete months)."""
    rows, months = [], pd.date_range(start, periods=n_months, freq="MS")
    for i, m in enumerate(months):
        rows.append((f"{prefix}I{i}", m.strftime("%Y-%m-%d"), "Salary credit", "Salary", "income", "5000"))
        rows.append((f"{prefix}E{i}", (m + pd.Timedelta(days=m.days_in_month - 1)).strftime("%Y-%m-%d"),
                     "Spend", "Food", "expense", str(base + step * i)))
    return rows
