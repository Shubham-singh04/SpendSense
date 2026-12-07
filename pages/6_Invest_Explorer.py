"""Invest Explorer: how much is free to invest, options explained, a what-if calculator and market trends.

Education only. It never recommends a security. Prices are live when the internet works, otherwise a clearly
labelled synthetic sample is shown.
"""
import pandas as pd
import streamlit as st

from src.analytics import monthly_summary, latest_complete_month
from src.charts import drawdown_chart, growth_chart, price_chart, savings_trend_chart
from src.data_store import get_data
from src.formatting import format_inr, format_pct
from src.investing import (DISCLAIMER, INVESTMENT_OPTIONS, investable_amount, scenario_growth, scenario_summary)
from src.market import (INSTRUMENTS, SYMBOL_RE, MarketDataError, add_moving_averages, drawdown_series, get_prices,
                        trend_label, trend_metrics)
from src.ui import empty_state, metric_card, page_header, setup_page, source_banner

setup_page("Invest Explorer", "💹")
page_header("Invest Explorer", "See what you could set aside, how markets have moved, and what-if scenarios")
st.warning(DISCLAIMER)
df = get_data()
source_banner()
if df.empty:
    empty_state("📂", "No data loaded", "Open the Transactions page to upload a CSV first.")
    st.stop()


@st.cache_data(ttl=600, show_spinner="Fetching prices...")
def load_prices(symbol):
    """Cached for 10 minutes so reruns do not hit the network again."""
    try:
        prices, source, note = get_prices(symbol)
        return {"prices": prices, "source": source, "note": note, "error": None}
    except MarketDataError as exc:
        return {"prices": None, "source": None, "note": "", "error": str(exc)}


tab_money, tab_options, tab_calc, tab_market = st.tabs(
    ["1. How much can I invest?", "2. Options explained", "3. What-if calculator", "4. Market trends"])

# ------------------------------------------------------------------ 1. how much is free to invest
with tab_money:
    c1, c2 = st.columns(2)
    months = c1.slider("Months of your history to average", 3, 12, 6)
    emergency = c2.slider("Emergency fund target (months of spending)", 3, 12, 6,
                          help="Money kept safe and easy to reach before taking any market risk.")
    res = investable_amount(df, months, emergency)
    if res["status"] == "not_enough_data":
        empty_state("⏳", "Not enough history yet", res["message"])
    else:
        cards = st.columns(4)
        with cards[0]:
            metric_card("Average monthly savings", format_inr(res["avg_savings"]), help_text=f"Mean of the last {res['months_used']} complete months")
        with cards[1]:
            metric_card("Lowest month", format_inr(res["lowest_savings"]), help_text="The weakest month in that period")
        with cards[2]:
            metric_card("Average monthly spending", format_inr(res["avg_expense"]))
        with cards[3]:
            metric_card(f"Emergency fund ({emergency} months)", format_inr(res["emergency_target"]))
        st.markdown("&nbsp;")
        {"negative": st.error, "build_buffer": st.warning, "can_invest": st.success}[res["status"]](res["message"])
        summary = monthly_summary(df)
        summary = summary[summary["month"] <= latest_complete_month(df)].tail(max(months, 6))
        st.plotly_chart(savings_trend_chart(summary), width="stretch")
        st.caption(f"'Saved so far' is estimated at {format_inr(res['saved_so_far'])} from your transactions "
                   f"({res['n_months']} complete months). It is not your bank balance, and it ignores money you held before the "
                   "first transaction and anything you invested elsewhere.")

# ------------------------------------------------------------------ 2. options explained
with tab_options:
    st.write("Common places savings go, described in plain language. This is a menu of ideas to read about, not a ranking "
             "and not advice. Rates and rules change, so check official sources before deciding anything.")
    st.dataframe(INVESTMENT_OPTIONS, hide_index=True, width="stretch")
    st.info("A common rule of thumb: money you may need within a few years should not sit in anything that can fall sharply. "
            "Longer horizons can tolerate more ups and downs, but returns are never guaranteed.")

# ------------------------------------------------------------------ 3. what-if calculator
with tab_calc:
    st.write("Try amounts and **assumed** yearly returns. The results are arithmetic on the numbers you enter, not predictions. "
             "Real returns vary year to year and can be negative.")
    default_monthly = int(res.get("suggested_monthly") or 5000)
    a, b, c = st.columns(3)
    monthly = a.number_input("Amount invested each month (₹)", min_value=0, value=default_monthly, step=500)
    years = b.slider("Years", 1, 30, 10)
    inflation = c.number_input("Assumed inflation (% a year)", min_value=0.0, max_value=15.0, value=5.0, step=0.5)
    r1, r2, r3 = st.columns(3)
    low = r1.number_input("Cautious return (% a year)", min_value=-10.0, max_value=30.0, value=4.0, step=0.5)
    mid = r2.number_input("Middle return (% a year)", min_value=-10.0, max_value=30.0, value=8.0, step=0.5)
    high = r3.number_input("Optimistic return (% a year)", min_value=-10.0, max_value=30.0, value=12.0, step=0.5)
    scenarios = {f"Cautious ({low:g}%)": low, f"Middle ({mid:g}%)": mid, f"Optimistic ({high:g}%)": high}
    if monthly <= 0:
        empty_state("🧮", "Enter an amount", "Put a monthly amount above zero to see the scenarios.")
    else:
        st.dataframe(scenario_summary(monthly, years, scenarios, inflation), hide_index=True, width="stretch")
        st.plotly_chart(growth_chart(scenario_growth(monthly, years, scenarios, inflation)), width="stretch")
        st.caption("Investments can finish below what you paid in. Try a return of -3% to see how that looks.")

# ------------------------------------------------------------------ 4. market trends
with tab_market:
    st.write("Pick an index or a company to see how its price has moved. These names are widely tracked examples, **not "
             "recommendations**. The tools show the past only.")
    p1, p2, p3 = st.columns([2, 1, 1])
    choice = p1.selectbox("Instrument", list(INSTRUMENTS) + ["Other (type a Yahoo Finance symbol)"])
    window = p2.selectbox("Period", ["1 year", "2 years", "5 years"], index=1)
    if p3.button("Refresh prices"):
        load_prices.clear()
        st.rerun()
    if choice.startswith("Other"):
        symbol = p1.text_input("Symbol, for example TATAMOTORS.NS or ^GSPC", value="").strip()
        if not symbol:
            st.info("Enter a symbol to load it. Custom symbols need a live internet connection.")
            st.stop()
        if not SYMBOL_RE.match(symbol):
            st.error("The symbol may only contain letters, digits and . ^ & = -")
            st.stop()
    else:
        symbol = INSTRUMENTS[choice]

    data = load_prices(symbol)
    if data["error"]:
        st.error(data["error"])
        st.stop()
    prices, sample = data["prices"], data["source"] == "sample"
    if sample:
        st.warning("Showing **SAMPLE data**: a synthetic random-walk series that starts at 100. These are not real prices. "
                   f"Reason live data was not used: {data['note']}")
    else:
        st.success(f"Live data from Yahoo Finance (through the yfinance package), latest close {prices['date'].iloc[-1]:%d %b %Y}. "
                   "It may be delayed and is not guaranteed to be accurate.")

    days = {"1 year": 252, "2 years": 504, "5 years": 1260}[window]
    shown = add_moving_averages(prices).tail(days)
    m = trend_metrics(prices)
    prefix = "₹" if symbol.upper().endswith((".NS", ".BO")) and not sample else ""
    cards = st.columns(4)
    with cards[0]:
        metric_card("Latest level" if sample else "Latest close", f"{prefix}{m['last_price']:,.2f}")
    for col, key, label in zip(cards[1:], ["1M", "3M", "1Y"], ["1 month", "3 months", "1 year"]):
        with col:
            value = m[f"return_{key}"]
            metric_card(f"Change over {label}", "N/A" if value is None else format_pct(value, signed=True))
    cards = st.columns(4)
    with cards[0]:
        metric_card("Yearly volatility", "N/A" if m["volatility"] is None else format_pct(m["volatility"]),
                    help_text="How much daily moves swing, scaled to a year. Higher means a bumpier ride.")
    with cards[1]:
        metric_card("Biggest drop (1 year)", "N/A" if m["max_drawdown"] is None else format_pct(m["max_drawdown"]),
                    help_text="Largest fall from a high to a later low within the last year")
    with cards[2]:
        metric_card("52-week high", f"{prefix}{m['high_52w']:,.2f}")
    with cards[3]:
        metric_card("Below 52-week high", format_pct(m["from_high"], signed=True))

    st.plotly_chart(price_chart(shown, choice if not choice.startswith("Other") else symbol, sample), width="stretch")
    st.info(trend_label(m))
    st.plotly_chart(drawdown_chart(drawdown_series(prices).tail(days), sample), width="stretch")
    with st.expander("How to read these numbers"):
        st.markdown("""
- **Change over a period:** how much the price moved between then and now. It says nothing certain about what comes next.
- **Volatility:** the typical size of daily swings, scaled to a year. Higher volatility means bigger ups and downs.
- **Biggest drop:** the worst fall from a peak in the last year. It shows what holding it through a bad patch felt like.
- **50- and 200-day averages:** smoothed prices. Price above both is often called an uptrend and below both a downtrend, but trends reverse without warning.
- **Why this is not a recommendation:** trend, volatility and past returns do not reliably predict future returns.
""")
