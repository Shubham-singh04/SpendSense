"""Expense Forecast page: readiness, baseline vs ML comparison, next-month estimate, limitations."""
import pandas as pd
import streamlit as st

from src.charts import forecast_chart
from src.data_store import get_data
from src.forecasting import check_forecast_readiness, forecast_next_month, monthly_expense_series
from src.formatting import format_inr, month_label
from src.ui import empty_state, metric_card, page_header, setup_page, source_banner

setup_page("Expense Forecast", "📈")
page_header("Expense Forecast", "A rough next-month estimate, compared honestly against simple baselines")
df = get_data()
source_banner()
if df.empty:
    empty_state("📂", "No data loaded", "Open the Transactions page to upload a CSV.")
    st.stop()


@st.cache_data(show_spinner="Training and evaluating models...")
def run_forecast(index_strings, values):
    series = pd.Series(list(values), index=pd.to_datetime(list(index_strings)), name="net_expense")
    return forecast_next_month(series)


series = monthly_expense_series(df)          # uses all data: the forecast ignores the sidebar filters
readiness = check_forecast_readiness(series)
st.caption("The forecast always uses your full history (sidebar filters do not apply) and excludes a partial last month.")

if readiness["status"] == "none":
    empty_state("⏳", "Not enough history to forecast", readiness["message"])
    st.stop()

result = run_forecast(tuple(series.index.strftime("%Y-%m-%d")), tuple(series.astype(float).where(series.notna(), float("nan"))))
st.info(readiness["message"])

c = st.columns(3)
with c[0]:
    metric_card(f"Estimate for {month_label(result['next_month'])}", format_inr(result["predicted"]),
                help_text="A rough estimate, not a guarantee")
with c[1]:
    rng = f"{format_inr(result['low'])} to {format_inr(result['high'])}" if result["low"] is not None else "N/A"
    metric_card("Approximate range", rng, help_text="Estimate -/+ the model's average past error (MAE). Not a confidence interval.")
with c[2]:
    metric_card("Method used", (result["method"] or "").replace("_", " ").title(),
                f"Past error (MAE): {format_inr(result['mae'])}" if result["mae"] is not None else None)

ev = result["evaluation"]
if ev is not None:
    st.subheader("Baseline vs machine learning")
    st.dataframe(ev["table"].rename(columns={"model": "Model", "mae": "MAE (₹)", "rmse": "RMSE (₹)"}),
                 hide_index=True, width="stretch",
                 column_config={"MAE (₹)": st.column_config.NumberColumn(format="%.0f"),
                                "RMSE (₹)": st.column_config.NumberColumn(format="%.0f")})
    st.caption(f"Walk-forward evaluation: {ev['n_train']} training rows, {ev['n_test']} test months. "
               "MAE = average absolute error in rupees; RMSE penalises large misses more.")
    st.plotly_chart(forecast_chart(ev["predictions"], result["next_month"], result["predicted"]), width="stretch")
else:
    st.subheader("Baseline estimate")
    st.write("With fewer than 12 months of history, a 3-month moving average (or last month's value) is used "
             "instead of a machine-learning model.")

for w in result["warnings"]:
    st.warning(w)

with st.expander("Model limitations"):
    st.markdown("""
- **Small data:** a couple of years of monthly totals is only ~24 points; a handful of test months makes rankings noisy.
- **Demo data is synthetic:** any pattern found (or not found) says nothing about real spending behaviour.
- **No outside factors:** income changes, one-off purchases, inflation and events are not modelled.
- **Estimates only:** the range is the average past error, not a statistical confidence interval.
- **Baselines matter:** if 'same as last month' or a moving average does as well as ML, the simpler method is the honest choice.
""")
