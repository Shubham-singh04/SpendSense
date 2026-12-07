"""AI Insights page: rule-based insights and unusual-transaction review."""
import pandas as pd
import streamlit as st

from src.analytics import latest_complete_month
from src.anomaly_detection import compare_methods, detect_iqr, detect_isolation_forest
from src.config import ISO_CONTAMINATION, IQR_MULTIPLIER
from src.data_store import get_data
from src.formatting import format_inr
from src.insights import generate_insights
from src.ui import empty_state, insight_card, month_options, page_header, setup_page, sidebar_filters, source_banner

setup_page("AI Insights", "💡")
page_header("AI Insights", "Plain-English observations and transactions worth a second look")
df = get_data()
source_banner()
if df.empty:
    empty_state("📂", "No data loaded", "Open the Transactions page to upload a CSV.")
    st.stop()
filtered, settings = sidebar_filters(df)
if filtered.empty:
    empty_state("🔍", "No transactions match these filters", "Widen the date range or select more categories.")
    st.stop()

st.info("Insights describe what happened in the past using simple rules. They are not predictions, guarantees "
        "or financial advice. 'Unusual' does not mean fraudulent.")

st.subheader("Insights")
labels, months = month_options(filtered)
default = latest_complete_month(filtered)
idx = months.index(default) if default in months else len(months) - 1
chosen = st.selectbox("Month to analyse", labels, index=idx)
insights = generate_insights(filtered, months[labels.index(chosen)], settings["budget"])
if not insights:
    empty_state("🗒️", "No insights for this month", "Insights appear when there is enough data to support them "
                "(for example, a previous month to compare with).")
for ins in insights:
    insight_card(ins)

st.subheader("Unusual transactions")
c1, c2 = st.columns([1, 2])
method = c1.radio("Method", ["IQR (per category)", "Isolation Forest"])
if method.startswith("IQR"):
    mult = c2.slider("Sensitivity: IQR multiplier (lower = more flags)", 1.0, 3.0, float(IQR_MULTIPLIER), 0.25)
    flags = detect_iqr(filtered, multiplier=mult)
else:
    cont = c2.slider("Contamination: share of transactions to flag", 0.005, 0.05, float(ISO_CONTAMINATION), 0.005,
                     format="%.3f", help="A setting you choose, not something the model discovers.")
    flags = detect_isolation_forest(filtered, contamination=cont)

n_exp = int((filtered["type"] == "expense").sum())
m1, m2, m3 = st.columns(3)
m1.metric("Flagged for review", len(flags))
m2.metric("Share of expense transactions", f"{(len(flags) / n_exp * 100 if n_exp else 0):.1f}%")
m3.metric("Method", method.split(" (")[0])
st.caption("Fixed repeating charges (rent, subscriptions) are not flagged. Refunds and income are never analysed.")

if flags.empty:
    empty_state("✅", "Nothing unusual found", "No transactions were flagged with these settings.")
else:
    marks = st.session_state.setdefault("review_marks", {})
    table = flags[["transaction_id", "date", "description", "category", "amount", "reason"]].copy()
    table["review"] = table["transaction_id"].map(marks).fillna("Not reviewed")
    edited = st.data_editor(
        table, hide_index=True, width="stretch", key=f"flags_{method}",
        disabled=["transaction_id", "date", "description", "category", "amount", "reason"],
        column_config={"review": st.column_config.SelectboxColumn("Review", options=["Not reviewed", "Expected", "Needs follow-up"]),
                       "date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
                       "amount": st.column_config.NumberColumn("Amount (₹)", format="%.2f"),
                       "reason": st.column_config.TextColumn("Why it was flagged", width="large")})
    for tid, mark in zip(edited["transaction_id"], edited["review"]):
        if mark != "Not reviewed":
            marks[tid] = mark
        else:
            marks.pop(tid, None)
    st.caption("Review marks are kept for this browser session only.")

with st.expander("Compare the two methods"):
    both = compare_methods(detect_iqr(filtered), detect_isolation_forest(filtered))
    st.write(f"IQR flagged **{both['n_iqr']}**, Isolation Forest flagged **{both['n_isolation_forest']}**; "
             f"**{len(both['both'])}** were flagged by both. Disagreement is normal: the methods measure "
             "'unusual' differently, and without labelled data neither can be scored for precision or recall.")
