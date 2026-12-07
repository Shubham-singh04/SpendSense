"""Spending Analysis page: categories, trends, top transactions and patterns."""
import streamlit as st

from src.analytics import (add_cumulative_savings, average_daily_expense, average_monthly_expense,
                           calculate_kpis, category_breakdown, category_month_table, monthly_summary, rolling_average,
                           spending_concentration, top_transactions, week_of_month_spending, weekday_spending)
from src.charts import (category_bar_chart, category_donut_chart, category_heatmap, income_vs_expense_chart,
                        monthly_trend_chart, rolling_chart, savings_trend_chart, top_transactions_chart, weekday_chart)
from src.data_store import get_data
from src.formatting import format_inr, format_pct
from src.ui import empty_state, metric_card, page_header, setup_page, sidebar_filters, source_banner

setup_page("Spending Analysis", "🔎")
page_header("Spending Analysis", "Where the money goes, and how it changes over time")
df = get_data()
source_banner()
if df.empty:
    empty_state("📂", "No data loaded", "Open the Transactions page to upload a CSV.")
    st.stop()
filtered, settings = sidebar_filters(df)
if filtered.empty:
    empty_state("🔍", "No transactions match these filters", "Widen the date range or select more categories.")
    st.stop()

summary = monthly_summary(filtered)
tab_cat, tab_trend, tab_top, tab_pat = st.tabs(["Categories", "Trends", "Top transactions", "Patterns"])

with tab_cat:
    breakdown = category_breakdown(filtered)
    if breakdown.empty:
        empty_state("💸", "No expenses in this selection", "Include expense transactions in the filters.")
    else:
        a, b = st.columns(2)
        a.plotly_chart(category_donut_chart(breakdown), width="stretch")
        b.plotly_chart(category_bar_chart(breakdown), width="stretch")
        st.caption(f"The top three categories make up {format_pct(spending_concentration(filtered, 3))} of net spending.")
        h1, h2 = st.columns(2)
        show_values = h1.checkbox("Show amounts inside the cells", value=True)
        compress = h2.checkbox("Make small differences easier to see", value=True,
                               help="Colours are scaled to the typical high month, so one very large month does not wash out the rest. "
                                    "Hover and the cell labels always show the real amount.")
        st.plotly_chart(category_heatmap(category_month_table(filtered), show_values, compress), width="stretch")
        st.dataframe(breakdown.rename(columns={"net_expense": "Net expense (₹)", "pct": "Share (%)"}),
                     hide_index=True, width="stretch",
                     column_config={"Net expense (₹)": st.column_config.NumberColumn(format="%.0f"),
                                    "Share (%)": st.column_config.NumberColumn(format="%.1f")})

with tab_trend:
    st.plotly_chart(monthly_trend_chart(summary, settings["budget"]), width="stretch")
    st.plotly_chart(rolling_chart(rolling_average(summary)), width="stretch")
    st.plotly_chart(income_vs_expense_chart(summary), width="stretch")
    a, b = st.columns(2)
    a.plotly_chart(savings_trend_chart(summary), width="stretch")
    b.plotly_chart(savings_trend_chart(summary, use_rate=True), width="stretch")
    cum = add_cumulative_savings(summary)
    if len(cum):
        st.caption(f"Cumulative savings over the selection: {format_inr(cum['cumulative_savings'].iloc[-1])}.")

with tab_top:
    n = st.slider("How many transactions", 5, 25, 10)
    top = top_transactions(filtered, n)
    st.plotly_chart(top_transactions_chart(top), width="stretch")
    if not top.empty:
        st.dataframe(top[["date", "description", "category", "amount"]], hide_index=True, width="stretch")

with tab_pat:
    k = calculate_kpis(filtered)
    c = st.columns(3)
    with c[0]:
        metric_card("Average daily expense", format_inr(average_daily_expense(filtered, settings["start"], settings["end"])),
                    help_text="Net expense divided by ALL calendar days in the selected range")
    with c[1]:
        metric_card("Average monthly expense", format_inr(average_monthly_expense(filtered)),
                    help_text="Mean of monthly net expense (a partial last month lowers this)")
    with c[2]:
        metric_card("Net expenses (selection)", format_inr(k["net_expense"]))
    st.plotly_chart(weekday_chart(weekday_spending(filtered)), width="stretch")
    weeks = week_of_month_spending(filtered)
    st.caption("Expense by week of the month (days 1-7 = week 1, ..., 29+ = week 5)")
    st.bar_chart(weeks.set_index("week_of_month")["total"])
