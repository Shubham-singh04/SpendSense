"""Investing helpers for the Invest Explorer. Education only: nothing here recommends a security. No Streamlit.

* investable_amount(): how much of the user's own saving is free to invest after an emergency-fund target.
* INVESTMENT_OPTIONS: a plain-language table of common options (no rates, so nothing goes stale).
* sip_projection()/scenario_growth(): "what if" arithmetic with assumed returns. These are NOT forecasts.
"""
import pandas as pd

from src.analytics import latest_complete_month, monthly_summary
from src.formatting import format_inr

MIN_MONTHS_NEEDED = 3

DISCLAIMER = ("Educational tool, not investment advice. SpendSense does not recommend any security. Past performance does "
              "not predict future returns, and investments can lose money. For advice about your own situation, speak to a "
              "SEBI-registered investment adviser.")

INVESTMENT_OPTIONS = pd.DataFrame([
    ("Savings account / liquid fund", "Money you can reach quickly", "Very low", "Very high", "Emergency fund; needed within months",
     "Where an emergency fund usually sits. Returns are low, but the money is available."),
    ("Fixed or recurring deposit", "Bank deposit for a fixed period at a fixed rate", "Low", "Medium (early exit may cost interest)",
     "1 to 5 years", "Predictable. Check the current rate and any penalty for withdrawing early."),
    ("PPF and similar government schemes", "Government-backed long-term savings", "Low", "Low (long lock-in)", "10+ years",
     "Rules, rates and limits change. Check the official scheme page."),
    ("Index fund or ETF", "A fund that tracks a market index such as Nifty 50", "Medium to high", "High (can be sold on any trading day)",
     "5+ years", "Spreads money over many companies. Value rises and falls with the market and can stay down for years."),
    ("Direct stocks", "Shares of individual companies", "High", "High (can be sold on any trading day)", "5+ years",
     "One company can fall sharply or fail. Needs research, and a loss of most of the money is possible."),
    ("Gold (ETF or bonds)", "Gold-linked instruments", "Medium", "Medium to high", "5+ years",
     "Often moves differently from shares. Price swings can still be large."),
    ("Debt mutual funds", "Funds that lend to governments and companies", "Low to medium", "Medium to high", "1 to 3 years",
     "Not guaranteed. Value can fall when interest rates rise or a borrower defaults."),
], columns=["Option", "What it is", "Typical risk", "Liquidity", "Usual time horizon", "Things to know"])


# ----------------------------------------------------------------------------- how much is free to invest
def investable_amount(df, months=6, emergency_months=6):
    """What the user's own transactions say about money that could be set aside.

    Uses complete months only. 'Saved so far' is the sum of (income - net expenses) over those months. It is an
    ESTIMATE from transactions, not a bank balance. Status:
      not_enough_data - fewer than 3 complete months
      negative        - average monthly savings are zero or negative
      build_buffer    - saving, but estimated savings are below the emergency-fund target
      can_invest      - emergency-fund target is covered; recent average savings could go into investments
    """
    out = {"status": "not_enough_data", "message": "", "months_used": 0, "n_months": 0, "avg_savings": None,
           "lowest_savings": None, "avg_expense": None, "emergency_target": None, "saved_so_far": None,
           "shortfall": None, "surplus": None, "months_to_target": None, "suggested_monthly": 0.0,
           "emergency_months": emergency_months}
    if df is None or df.empty:
        out["message"] = "There are no transactions yet."
        return out
    summary = monthly_summary(df)
    summary = summary[summary["month"] <= latest_complete_month(df)]
    out["n_months"] = len(summary)
    if len(summary) < MIN_MONTHS_NEEDED:
        out["message"] = (f"Only {len(summary)} complete month(s) of data. At least {MIN_MONTHS_NEEDED} are needed "
                          "for a meaningful estimate of what you save.")
        return out

    recent = summary.tail(months)
    avg_savings, lowest = float(recent["savings"].mean()), float(recent["savings"].min())
    avg_expense = float(recent["net_expense"].mean())
    target = emergency_months * avg_expense
    saved = float(summary["savings"].sum())
    out.update(months_used=len(recent), avg_savings=avg_savings, lowest_savings=lowest, avg_expense=avg_expense,
               emergency_target=target, saved_so_far=saved)

    if avg_savings <= 0:
        out["status"] = "negative"
        out["message"] = (f"Over the last {len(recent)} months you saved {format_inr(avg_savings)} a month on average, "
                          "so there is nothing free to invest yet. Bringing spending below income comes first.")
    elif saved < target:
        out["status"] = "build_buffer"
        out["shortfall"] = target - saved
        out["months_to_target"] = (target - saved) / avg_savings
        out["message"] = (f"You save about {format_inr(avg_savings)} a month, but your estimated savings so far "
                          f"({format_inr(saved)}) are below an emergency fund of {emergency_months} months of spending "
                          f"({format_inr(target)}). At this pace it takes about {out['months_to_target']:.0f} more months to "
                          "build that buffer, so it usually comes before investing in anything that can fall in value.")
    else:
        out["status"] = "can_invest"
        out["surplus"] = saved - target
        out["suggested_monthly"] = float(max(0, round(0.5 * avg_savings / 500.0) * 500))
        out["message"] = (f"Your estimated savings ({format_inr(saved)}) cover an emergency fund of {emergency_months} months "
                          f"of spending ({format_inr(target)}), with about {format_inr(out['surplus'])} to spare. You have saved "
                          f"about {format_inr(avg_savings)} a month on average over the last {len(recent)} months, but your "
                          f"weakest month was {format_inr(lowest)}. A cautious starting point for the calculator is about half "
                          f"of your average, {format_inr(out['suggested_monthly'])} a month, which leaves room for months when "
                          "you save less.")
    return out


# ----------------------------------------------------------------------------- what-if arithmetic
def sip_projection(monthly, years, annual_return_pct, inflation_pct=0.0):
    """Value of investing `monthly` at the end of every month for `years` at an ASSUMED yearly return.

    Returns invested, final_value, gain and the inflation-adjusted final value. Monthly rate = (1+r)^(1/12) - 1.
    """
    months = int(round(years * 12))
    monthly = float(monthly)
    invested = monthly * months
    if months <= 0 or monthly <= 0:
        return {"invested": 0.0, "final_value": 0.0, "gain": 0.0, "real_value": 0.0}
    i = (1 + annual_return_pct / 100.0) ** (1 / 12) - 1
    final = monthly * months if abs(i) < 1e-12 else monthly * (((1 + i) ** months - 1) / i)
    real = final / ((1 + inflation_pct / 100.0) ** (months / 12))
    return {"invested": invested, "final_value": final, "gain": final - invested, "real_value": real}


def scenario_growth(monthly, years, scenarios, inflation_pct=0.0):
    """Year-by-year balances for each assumed return. scenarios: {label: annual_return_pct}.

    Columns: year, invested, then one column per scenario.
    """
    rows = []
    for year in range(0, int(years) + 1):
        row = {"year": year, "invested": float(monthly) * 12 * year}
        for label, rate in scenarios.items():
            row[label] = sip_projection(monthly, year, rate, inflation_pct)["final_value"]
        rows.append(row)
    return pd.DataFrame(rows)


def scenario_summary(monthly, years, scenarios, inflation_pct=0.0):
    rows = []
    for label, rate in scenarios.items():
        r = sip_projection(monthly, years, rate, inflation_pct)
        rows.append({"Scenario": label, "Assumed yearly return": f"{rate:.1f}%", "You invest": format_inr(r["invested"]),
                     "Value at the end": format_inr(r["final_value"]), "Gain or loss": format_inr(r["gain"]),
                     f"Value in today's money ({inflation_pct:.1f}% inflation)": format_inr(r["real_value"])})
    return pd.DataFrame(rows)
