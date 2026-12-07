"""Shared data layer: every page reads the logged-in user's transactions from st.session_state.

Session state is per browser session and is lost on refresh. Uploads are kept in memory only -
nothing the user uploads is written to disk. Only category corrections are saved (data/category_corrections.csv).
"""
import pandas as pd
import streamlit as st

from src.categorization import apply_corrections
from src.config import corrections_path, user_data_path
from src.data_cleaning import append_transactions, clean_transactions, empty_clean_frame
from src.data_loader import DataLoadError, load_raw_transactions

_KEYS = ("transactions", "rejected", "cleaning_report", "source_name", "is_demo", "demo_error")


_EMPTY_CORRECTIONS = ["transaction_id", "new_category"]


def current_username():
    user = st.session_state.get("user")
    return user["username"] if user else None


def load_corrections():
    """Corrections of the logged-in user only."""
    username = current_username()
    if not username:
        return pd.DataFrame(columns=_EMPTY_CORRECTIONS)
    try:
        path = corrections_path(username)
        return pd.read_csv(path, dtype=str) if path.exists() else pd.DataFrame(columns=_EMPTY_CORRECTIONS)
    except Exception:
        return pd.DataFrame(columns=_EMPTY_CORRECTIONS)


def _load_user_data():
    """Load and clean the logged-in user's stored transactions."""
    username = current_username()
    try:
        clean, rejected, report = clean_transactions(load_raw_transactions(user_data_path(username)))
        return clean, rejected, report, None
    except (DataLoadError, FileNotFoundError, ValueError) as exc:
        empty, rej, rep = clean_transactions(pd.DataFrame())
        return empty, rej, rep, ("No stored data found for this user. Run `python scripts/generate_synthetic_data.py` first."
                                 if isinstance(exc, (FileNotFoundError, ValueError)) else str(exc))


def set_data(clean, rejected, source_name, report=None, is_demo=False):
    st.session_state["transactions"] = apply_corrections(clean, load_corrections())
    st.session_state["rejected"] = rejected
    st.session_state["cleaning_report"] = report
    st.session_state["source_name"] = source_name
    st.session_state["is_demo"] = is_demo
    st.session_state["demo_error"] = None


def reset_to_demo():
    clean, rejected, report, error = _load_user_data()
    set_data(clean, rejected, "synthetic demo data", report, is_demo=True)
    st.session_state["demo_error"] = error


def get_data():
    """Return the current clean transactions (loads the demo data on first use)."""
    if "transactions" not in st.session_state:
        reset_to_demo()
    return st.session_state["transactions"]


def get_rejected():
    get_data()
    return st.session_state["rejected"]


def replace_data(clean, rejected, report, source_name):
    set_data(clean, rejected, source_name, report, is_demo=False)


def append_data(new_clean, source_name):
    """Append rows; returns the rows skipped because their ids already exist."""
    combined, collided = append_transactions(get_data(), new_clean)
    st.session_state["transactions"] = apply_corrections(combined, load_corrections())
    st.session_state["is_demo"] = False
    st.session_state["source_name"] = f"{st.session_state.get('source_name', 'data')} + {source_name}"
    return collided


def add_transaction(row_df):
    combined, _ = append_transactions(get_data(), row_df)
    st.session_state["transactions"] = combined


def save_corrections(new_rows):
    """Persist corrections (columns transaction_id, new_category) and apply them now."""
    merged = pd.concat([load_corrections(), new_rows], ignore_index=True).drop_duplicates("transaction_id", keep="last")
    saved = True
    try:
        path = corrections_path(current_username())
        path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(path, index=False)
    except OSError:
        saved = False                       # e.g. read-only hosting: still apply for this session
    st.session_state["transactions"] = apply_corrections(get_data(), new_rows)
    return saved
