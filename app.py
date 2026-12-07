"""SpendSense AI - Overview page (Streamlit entry point). Run: streamlit run app.py"""
import streamlit as st

from src.analytics import (calculate_kpis, category_breakdown, compare_with_previous_month, is_partial_month,
                           latest_complete_month, monthly_summary)
from src.charts import category_donut_chart, monthly_trend_chart
from src.data_store import get_data
from src.formatting import format_inr, format_pct, month_label
from src.ui import (delta_text, empty_state, metric_card, month_options, page_header, setup_page,
                    sidebar_filters, source_banner)

setup_page("Overview", "📊")
page_header("Overview", "Your income, spending and savings at a glance")
df = get_data()
source_banner()
if df.empty:
    empty_state("📂", "No data loaded", "Open the Transactions page to upload a CSV, or generate the demo data.")
    st.stop()

filtered, settings = sidebar_filters(df)
if filtered.empty:
    empty_state("🔍", "No transactions match these filters", "Widen the date range or select more categories.")
    st.stop()

k = calculate_kpis(filtered)
cols = st.columns(4)
with cols[0]:
    metric_card("Total income", format_inr(k["total_income"]), help_text="Sum of income transactions in the selection", accent="jade")
with cols[1]:
    metric_card("Net expenses", format_inr(k["net_expense"]), help_text="Expenses minus refunds", accent="coral")
with cols[2]:
    metric_card("Net savings", format_inr(k["net_savings"]), help_text="Income minus net expenses")
with cols[3]:
    rate = k["savings_rate"]
    metric_card("Savings rate", format_pct(rate) if rate is not None else "N/A",
                help_text="Net savings / income. Shown as N/A when income is 0.", accent="lilac")

st.markdown("&nbsp;")
summary = monthly_summary(filtered)
partial = summary["month"].iloc[-1] if is_partial_month(filtered) and len(summary) else None
left, right = st.columns([3, 2])
with left:
    st.plotly_chart(monthly_trend_chart(summary, settings["budget"], partial), width="stretch")
    if partial is not None:
        st.caption(f"{month_label(partial)} is a partial month (data ends before month end), shown as a hollow marker.")
with right:
    st.plotly_chart(category_donut_chart(category_breakdown(filtered)), width="stretch")

st.subheader("Comparison with previous month")
labels, months = month_options(filtered)
default = latest_complete_month(filtered)
idx = months.index(default) if default in months else len(months) - 1
chosen = st.selectbox("Month", labels, index=idx)
month = months[labels.index(chosen)]
c = st.columns(4)
specs = [("Income", "income", True, "jade"), ("Net expenses", "net_expense", False, "coral"),
         ("Net savings", "savings", True, None), ("Savings rate", "savings_rate", True, "lilac")]
for col, (name, metric, good_up, accent) in zip(c, specs):
    cmp_ = compare_with_previous_month(filtered, month, metric)
    value = cmp_["current"]
    shown = "N/A" if value is None else (format_pct(value) if metric == "savings_rate" else format_inr(value))
    label = f"vs {month_label(cmp_['previous_month'])}" if cmp_["previous_month"] is not None else ""
    delta = delta_text(cmp_["change_pct"], cmp_["change"], label, points=(metric == "savings_rate")) \
        if cmp_["previous"] is not None else None
    with col:
        metric_card(f"{name} ({month_label(month)})", shown, delta, good_up if delta else None, accent=accent)

st.subheader("Recent transactions")
recent = filtered.sort_values(["date", "transaction_id"], ascending=False).head(10)
st.dataframe(recent[["date", "description", "category", "type", "amount"]], hide_index=True, width="stretch",
             column_config={"date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
                            "amount": st.column_config.NumberColumn("Amount (₹)", format="%.2f")})
