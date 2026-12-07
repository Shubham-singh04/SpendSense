"""Transactions page: upload, cleaning report, browse/filter, add a transaction, fix categories, downloads."""
from datetime import date

import pandas as pd
import streamlit as st

from src.config import ALL_CATEGORIES, EXPENSE_CATEGORIES, MAX_UPLOAD_MB, TRANSACTION_TYPES
from src.data_cleaning import (clean_transactions, next_transaction_id, record_to_frame, to_export_csv,
                               validate_new_transaction)
from src.data_loader import DataLoadError, load_raw_transactions, schema_example_csv
from src.data_store import (add_transaction, append_data, get_data, get_rejected, replace_data, save_corrections)
from src.formatting import format_inr
from src.ui import empty_state, page_header, setup_page, sidebar_filters, source_banner

setup_page("Transactions", "🧾")
page_header("Transactions", "Upload, inspect, filter and add transactions")
df = get_data()
source_banner()
if flash := st.session_state.pop("flash", None):
    st.success(flash)

tab_browse, tab_up, tab_add, tab_fix = st.tabs(["Your transactions", "Upload another CSV (optional)", "Add transaction", "Fix categories"])

# ------------------------------------------------------------------ upload
with tab_up:
    if not df.empty:
        st.success(f"Your transactions are already loaded ({len(df):,} rows, see the first tab). "
                   "You only need to upload a file if you want to replace or add to them.")
    st.write(f"Upload a CSV with columns **transaction_id, date, description, category, type, amount** "
             f"(max {MAX_UPLOAD_MB} MB, dates as YYYY-MM-DD, amounts positive, type = income / expense / refund).")
    st.download_button("Download a sample file showing the schema", schema_example_csv(), "sample_schema.csv", "text/csv")
    up = st.file_uploader("Choose a CSV file", type=["csv"])
    if up is not None:
        try:
            raw = load_raw_transactions(up)
        except DataLoadError as exc:
            st.error(f"Could not read this file: {exc}")
            raw = None
        if raw is not None:
            clean, rejected, report = clean_transactions(raw)
            a, b, c = st.columns(3)
            a.metric("Rows read", report["rows_in"])
            b.metric("Accepted", report["rows_clean"])
            c.metric("Rejected", report["rows_rejected"])
            if report["categories_filled"]:
                st.info(f"{report['categories_filled']} row(s) had no category and were set to 'Other'.")
            if report["rows_rejected"]:
                st.warning("Some rows were rejected. Fix them in your file and upload again.")
                st.dataframe(pd.Series(report["reject_reasons"], name="rows").rename_axis("reason").reset_index(),
                             hide_index=True)
                with st.expander("Show rejected rows"):
                    st.dataframe(rejected, hide_index=True, width="stretch")
                st.download_button("Download rejected rows (CSV)", rejected.to_csv(index=False).encode("utf-8-sig"),
                                   "rejected_rows.csv", "text/csv")
            if clean.empty:
                st.error("No valid rows were found, so there is nothing to load.")
            else:
                mode = st.radio("How should this file be used?", ["Replace current data", "Append to current data"],
                                horizontal=True)
                if st.button("Load into the app", type="primary"):
                    if mode.startswith("Replace"):
                        replace_data(clean, rejected, report, up.name)
                        st.session_state["flash"] = f"Loaded {len(clean)} transactions from {up.name}."
                    else:
                        collided = append_data(clean, up.name)
                        st.session_state["flash"] = (f"Appended {len(clean) - len(collided)} transactions"
                                                     + (f"; skipped {len(collided)} whose IDs already exist." if len(collided) else "."))
                    st.rerun()

# ------------------------------------------------------------------ browse
with tab_browse:
    if df.empty:
        empty_state("📂", "No transactions yet", "Upload a CSV or add a transaction to get started.")
    else:
        filtered, _ = sidebar_filters(df, with_budget=False)
        if filtered.empty:
            empty_state("🔍", "No transactions match these filters", "Change the sidebar filters.")
        else:
            st.caption(f"{len(filtered):,} of {len(df):,} transactions. Click a column header to sort.")
            st.dataframe(filtered[["transaction_id", "date", "description", "category", "type", "amount"]],
                         hide_index=True, width="stretch",
                         column_config={"date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
                                        "amount": st.column_config.NumberColumn("Amount (₹)", format="%.2f")})
        d1, d2 = st.columns(2)
        d1.download_button("Download processed data (CSV)", to_export_csv(df), "processed_transactions.csv", "text/csv")
        rej = get_rejected()
        if rej is not None and len(rej):
            d2.download_button("Download rejected rows (CSV)", rej.to_csv(index=False).encode("utf-8-sig"),
                               "rejected_rows.csv", "text/csv", key="dl_rej2")

# ------------------------------------------------------------------ add
with tab_add:
    st.caption("New transactions live in this browser session. Download the processed CSV to keep them.")
    new_id = next_transaction_id(df["transaction_id"] if not df.empty else [])
    with st.form("add_form", clear_on_submit=False):
        c1, c2 = st.columns(2)
        f_date = c1.date_input("Date", value=date.today(), max_value=date.today())
        f_type = c2.selectbox("Type", TRANSACTION_TYPES, index=1)
        f_desc = st.text_input("Description")
        c3, c4 = st.columns(2)
        f_cat = c3.selectbox("Category", ALL_CATEGORIES)
        f_amt = c4.number_input("Amount (₹)", min_value=0.0, value=0.0, step=50.0)
        st.caption(f"This transaction will get ID **{new_id}**.")
        submitted = st.form_submit_button("Add transaction", type="primary")
    if submitted:
        record = {"transaction_id": new_id, "date": f_date, "description": f_desc, "category": f_cat,
                  "type": f_type, "amount": f_amt}
        errors = validate_new_transaction(record, df["transaction_id"] if not df.empty else [])
        if errors:
            for e in errors:
                st.error(e)
        else:
            add_transaction(record_to_frame(record))
            st.session_state["flash"] = f"Added {new_id}: {f_desc.strip()} ({format_inr(f_amt)})."
            st.rerun()

# ------------------------------------------------------------------ fix categories
with tab_fix:
    other = df[(df["type"].isin(["expense", "refund"])) & (df["category"] == "Other")] if not df.empty else df
    if other.empty:
        empty_state("✅", "Nothing to fix", "No expense is currently categorised as 'Other'.")
    else:
        st.write(f"{len(other)} transaction(s) are in **Other**. Pick the right category and press Save; "
                 "corrections are remembered and re-applied whenever data loads.")
        editor_df = other[["transaction_id", "date", "description", "amount", "category"]].copy()
        edited = st.data_editor(
            editor_df, hide_index=True, width="stretch", key="cat_editor",
            disabled=["transaction_id", "date", "description", "amount"],
            column_config={"category": st.column_config.SelectboxColumn("Category", options=EXPENSE_CATEGORIES, required=True),
                           "date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
                           "amount": st.column_config.NumberColumn("Amount (₹)", format="%.2f")})
        changed = edited[edited["category"] != "Other"]
        if st.button("Save corrections", type="primary", disabled=changed.empty):
            ok = save_corrections(changed[["transaction_id"]].assign(new_category=changed["category"].values))
            st.session_state["flash"] = f"Saved {len(changed)} correction(s)." + ("" if ok else " (Could not write the file; applied for this session only.)")
            st.rerun()
