"""Rule-based insights built ONLY from computed values (no hardcoded numbers).

Each rule returns a list of Insight objects (empty when the rule does not apply). Comparison rules
return nothing when the previous month is missing or zero, so no insight is ever invented.
Insights describe the past; they are not predictions or financial advice.
"""
from dataclasses import dataclass, field

import pandas as pd

from src import config as C
from src.analytics import (calculate_kpis, category_breakdown, category_change_table,
                           compare_with_previous_month, latest_complete_month, top_transactions)
from src.formatting import format_inr, month_label


@dataclass
class Insight:
    kind: str
    severity: str            # "positive" | "info" | "warning"
    title: str
    message: str
    importance: int = 0
    evidence: dict = field(default_factory=dict)


def _month_df(df, month):
    return df[pd.to_datetime(df["date"]).dt.to_period("M").dt.to_timestamp() == month]


def top_category_rule(df, month):
    b = category_breakdown(_month_df(df, month))
    if b.empty:
        return []
    top = b.iloc[0]
    return [Insight("top_category", "info", "Biggest spending category",
                    f"{top['category']} accounts for {top['pct']:.0f}% of your net expenditure in "
                    f"{month_label(month)} ({format_inr(top['net_expense'])}).",
                    importance=50, evidence={"category": top["category"], "pct": float(top["pct"])})]


def category_change_rule(df, month):
    table = category_change_table(df, month)
    if table.empty:
        return []
    out = []
    for _, r in table.iterrows():
        if r["previous"] is None or pd.isna(r["previous"]) or pd.isna(r["change_pct"]):
            continue
        if r["previous"] < C.CATEGORY_MIN_PREVIOUS or abs(r["change_pct"]) < C.CATEGORY_CHANGE_THRESHOLD_PCT:
            continue
        up = r["change"] > 0
        out.append(Insight(
            "category_change", "warning" if up else "positive",
            f"{r['category']} spending {'rose' if up else 'fell'}",
            f"{r['category']} spending {'increased' if up else 'decreased'} by {abs(r['change_pct']):.0f}% "
            f"compared with {month_label(month - pd.DateOffset(months=1))} "
            f"({format_inr(r['previous'])} to {format_inr(r['current'])}).",
            importance=60 + int(min(abs(r["change"]) / 1000, 30)),
            evidence={"category": r["category"], "change_pct": float(r["change_pct"])}))
    out.sort(key=lambda i: -i.importance)
    return out[:C.MAX_CATEGORY_INSIGHTS]


def total_change_rule(df, month):
    c = compare_with_previous_month(df, month, "net_expense")
    if c["change_pct"] is None or abs(c["change_pct"]) < C.TOTAL_CHANGE_THRESHOLD_PCT:
        return []
    up = c["change"] > 0
    return [Insight("total_change", "warning" if up else "positive",
                    "Total spending " + ("up" if up else "down"),
                    f"Net expenses were {format_inr(c['current'])} in {month_label(month)}, "
                    f"{abs(c['change_pct']):.0f}% {'higher' if up else 'lower'} than "
                    f"{month_label(c['previous_month'])} ({format_inr(c['previous'])}).",
                    importance=80, evidence={"change_pct": c["change_pct"]})]


def savings_rate_rule(df, month):
    c = compare_with_previous_month(df, month, "savings_rate")
    if c["change"] is None:
        return []
    if abs(c["change"]) < C.SAVINGS_RATE_THRESHOLD_POINTS:
        return []
    up = c["change"] > 0
    return [Insight("savings_rate", "positive" if up else "warning",
                    "Savings rate " + ("improved" if up else "dropped"),
                    f"Your savings rate was {c['current']:.0f}% in {month_label(month)}, "
                    f"{abs(c['change']):.0f} percentage points {'higher' if up else 'lower'} than "
                    f"{month_label(c['previous_month'])} ({c['previous']:.0f}%).",
                    importance=70, evidence={"change_points": c["change"]})]


def budget_rule(df, month, budget):
    if not budget or budget <= 0:
        return []
    spent = calculate_kpis(_month_df(df, month))["net_expense"]
    if spent <= budget:
        return []
    over = spent - budget
    return [Insight("budget", "warning", "Monthly budget exceeded",
                    f"Net expenses of {format_inr(spent)} in {month_label(month)} are {format_inr(over)} "
                    f"({over / budget * 100:.0f}%) above your budget of {format_inr(budget)}.",
                    importance=100, evidence={"over_by": over})]


def largest_transaction_rule(df, month):
    top = top_transactions(_month_df(df, month), 1)
    if top.empty:
        return []
    r = top.iloc[0]
    return [Insight("largest_transaction", "info", "Largest single expense",
                    f"The largest expense in {month_label(month)} was {format_inr(r['amount'])} "
                    f"({r['description']}, {r['category']}) on {pd.Timestamp(r['date']).strftime('%d %b %Y')}.",
                    importance=40, evidence={"amount": float(r["amount"])})]


def generate_insights(df, month=None, budget=None):
    """Collect every applicable insight for `month` (default: latest complete month), most important first."""
    if df is None or df.empty:
        return []
    month = pd.Timestamp(month) if month is not None else latest_complete_month(df)
    insights = []
    for rule in (top_category_rule, category_change_rule, total_change_rule, savings_rate_rule,
                 largest_transaction_rule):
        insights += rule(df, month)
    insights += budget_rule(df, month, budget)
    return sorted(insights, key=lambda i: -i.importance)
