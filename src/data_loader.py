"""Read CSV files safely as raw text. No cleaning happens here (see data_cleaning.py)."""
import io
from pathlib import Path

import pandas as pd

from src.config import MAX_UPLOAD_MB, REQUIRED_COLUMNS

ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")


class DataLoadError(ValueError):
    """Raised with a user-friendly message when a file cannot be used."""


def _read_bytes(source):
    if isinstance(source, (str, Path)):
        return Path(source).read_bytes()
    if isinstance(source, bytes):
        return source
    if hasattr(source, "getvalue"):          # Streamlit UploadedFile / BytesIO
        return source.getvalue()
    return source.read()


def load_raw_transactions(source, max_mb=MAX_UPLOAD_MB):
    """Return every column as text (dtype=str) so pandas never guesses types.

    `source` may be a path, bytes or an uploaded file object. Tries UTF-8, then
    Windows-1252, then Latin-1. Raises DataLoadError with a friendly message.
    """
    raw = _read_bytes(source)
    if len(raw) == 0:
        raise DataLoadError("The file is empty (0 bytes).")
    if len(raw) > max_mb * 1024 * 1024:
        raise DataLoadError(f"The file is larger than the {max_mb} MB limit.")

    df, last_error = None, None
    for enc in ENCODINGS:
        try:
            df = pd.read_csv(io.BytesIO(raw), dtype=str, encoding=enc)
            break
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.EmptyDataError:
            raise DataLoadError("The file has no data or no header row.")
        except pd.errors.ParserError as exc:
            raise DataLoadError(f"The file does not look like a valid CSV ({exc}).")
    if df is None:
        raise DataLoadError(f"Could not decode the file text ({last_error}).")

    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataLoadError(
            "Missing required column(s): " + ", ".join(missing)
            + ". Expected columns: " + ", ".join(REQUIRED_COLUMNS) + ".")
    return df[REQUIRED_COLUMNS]


def inspect_raw(df):
    """Summarise what is wrong with a raw frame WITHOUT fixing it."""
    amount_num = pd.to_numeric(df["amount"], errors="coerce")
    date_ok = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce")
    return {
        "shape": df.shape,
        "missing_values": df.isna().sum().to_dict(),
        "duplicate_ids": int(df["transaction_id"].dropna().duplicated().sum()),
        "types": df["type"].dropna().str.strip().str.lower().value_counts().to_dict(),
        "unique_categories": sorted(df["category"].dropna().str.strip().unique()),
        "unparseable_dates": int(date_ok.isna().sum() - df["date"].isna().sum()),
        "non_numeric_amounts": int(amount_num.isna().sum() - df["amount"].isna().sum()),
        "non_positive_amounts": int((amount_num <= 0).sum()),
        "min_date": date_ok.min(), "max_date": date_ok.max(),
    }


def schema_example_csv():
    """A tiny valid file showing the expected schema (offered as a download)."""
    example = pd.DataFrame([
        ["E0001", "2026-10-01", "Monthly salary credit", "Salary", "income", "65000.00"],
        ["E0002", "2026-10-02", "Swiggy order", "Food", "expense", "340.00"],
        ["E0003", "2026-10-05", "Amazon refund", "Shopping", "refund", "899.00"],
    ], columns=REQUIRED_COLUMNS)
    return example.to_csv(index=False).encode("utf-8")


if __name__ == "__main__":      # python -m src.data_loader [username]
    import sys
    from src.config import DEFAULT_USER, user_data_path
    user = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_USER
    raw = load_raw_transactions(user_data_path(user))
    print(f"RAW DATA INSPECTION for user '{user}' (nothing has been fixed yet)")
    for key, value in inspect_raw(raw).items():
        print(f"{key}: {value}")
