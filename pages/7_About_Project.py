"""About page: description, methodology, dataset disclosure, limitations."""
import streamlit as st

from src import config as C
from src.ui import page_header, setup_page

setup_page("About Project", "ℹ️", require_auth=False)
page_header("About SpendSense AI", "Personal expense analytics and spending-behaviour prediction")

team = "\n".join(f"- {name} ({usn})" for name, usn in C.TEAM)
st.markdown(f"""
**Project:** {C.PROJECT_NAME} - mini project, VTU 5th semester, B.E. Computer Science (Data Science)  
**College:** {C.COLLEGE}  
**Guide:** {C.GUIDE}

**Team:**
{team}
""")

st.subheader("What it does")
st.write("SpendSense AI loads personal transaction data, cleans and validates it, analyses spending, generates "
         "data-driven insights, flags unusual transactions for review, and estimates next month's expenditure "
         "using simple baselines and machine-learning models.")

st.subheader("Objectives")
st.markdown("""
- Clean and validate raw transaction files, and report every rejected row with a reason.
- Summarise income, expenses, savings and category behaviour with interactive charts.
- Generate transparent, rule-based insights from computed values.
- Flag unusual transactions with IQR and Isolation Forest, with a plain-English reason for each.
- Forecast monthly expenditure and compare machine learning against baselines honestly.
- Show how much of a user's own saving is free to invest and how markets have moved, as education and never as a recommendation.
- Let users ask questions about their own data in plain English, by typing or speaking, with answers built only from computed numbers.
""")

st.subheader("Technology")
st.write("Python, Pandas, NumPy, Plotly, Scikit-learn, Streamlit, pytest, Git. The voice features use the browser's Web Speech API; live prices use yfinance (Yahoo Finance).")

st.subheader("Methodology")
st.markdown("""
1. **Load** the CSV as raw text (no type guessing).  2. **Clean**: reject invalid rows with reasons, repair formatting,
fill missing categories with 'Other'.  3. **Analyse**: KPIs, monthly and category summaries.  4. **Insights**: rules over computed values.
5. **Unusual transactions**: per-category IQR fences and Isolation Forest.  6. **Forecast**: readiness gate, baselines,
leakage-free lag features, chronological walk-forward evaluation, Ridge and Random Forest.  7. **Present** in Streamlit.
""")

st.subheader("Dataset disclosure")
st.warning("The demo data is **synthetic** (invented by `scripts/generate_synthetic_data.py` with a fixed random seed). "
           "It contains deliberate data-quality problems, three planted large purchases and an assumed festive-season "
           "uplift. Results on it do not describe any real person. The app has not been validated on real users.")

st.subheader("Limitations and responsible use")
st.markdown("""
- Not financial advice. Insights describe the past; forecasts are rough estimates.
- The Invest Explorer is educational, not investment advice, and uses live prices only when available (otherwise a labelled synthetic sample).
- 'Unusual' means statistically different from similar transactions, never 'fraud'.
- Small monthly history makes machine-learning results noisy; a baseline can be the better choice.
- Uploaded data stays in your browser session and is not written to disk. Only category corrections are saved locally, per user.
- Login is demo-grade (salted password hashes, per-user files, no registration or password reset): enough to separate demo users, not production security.
""")
