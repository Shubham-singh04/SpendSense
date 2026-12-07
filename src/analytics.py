"""Pure analytics: functions take DataFrames and return numbers / DataFrames. No plotting, no Streamlit.

Conventions (see docs/data_rules.md):
  * amounts are positive; `type` decides direction (income / expense / refund)
  * net expense = expenses - refunds;  net savings = income - net expense
  * savings rate is a PERCENTAGE (60.0 means 60%) and is None when income is 0
  * percentage changes are None when the previous value is missing or 0
"""
import math

import numpy as np
import pandas as pd

from src.config import FIXED_CATEGORIES

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# ----------------------------------------------------------------------------- helpers
def _is_missing(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


def safe_pct_change(new, old):
    """Percentage change from old to new, or None when it cannot be defined."""
    if _is_missing(new) or _is_missing(old) or old == 0:
        return None
    return (new - old) / abs(old) * 100.0


def _with_month(df):
    if df.empty or "month" in df.columns:
        return df
    out = df.copy()
    out["month"] = pd.to_datetime(out["date"]).dt.to_period("M").dt.to_timestamp()
    return out


def _sum_type(df, ttype):
    return float(df.loc[df["type"] == ttype, "amount"].sum()) if not df.empty else 0.0


def filter_transactions(df, start=None, end=None, categories=None, types=None):
    """Return a filtered copy. None / empty list for categories or types means 'no filter'."""
    out = df.copy()
    if out.empty:
        return out
    if start is not None:
        out = out[out["date"] >= pd.Timestamp(start)]
    if end is not None:
        out = out[out["date"] < pd.Timestamp(end) + pd.Timedelta(days=1)]   # `end` is inclusive
    if categories:
        out = out[out["category"].isin(categories)]
    if types:
        out = out[out["type"].isin(types)]
    return out.reset_index(drop=True)


# ----------------------------------------------------------------------------- headline numbers
def calculate_kpis(df):
    income = _sum_type(df, "income")
    expense = _sum_type(df, "expense")
    refunds = _sum_type(df, "refund")
    net_expense = expense - refunds
    savings = income - net_expense
    return {"total_income": income, "total_expense": expense, "total_refunds": refunds,
            "net_expense": net_expense, "net_savings": savings,
            "savings_rate": (savings / income * 100.0) if income > 0 else None}


def monthly_summary(df):
    """One row per month that has data: income, expense, refunds, net_expense, savings, savings_rate."""
    cols = ["month", "income", "expense", "refunds", "net_expense", "savings", "savings_rate"]
    if df.empty:
        return pd.DataFrame(columns=cols)
    d = _with_month(df)
    pivot = d.pivot_table(index="month", columns="type", values="amount", aggfunc="sum", fill_value=0.0)
    for t in ("income", "expense", "refund"):
        if t not in pivot.columns:
            pivot[t] = 0.0
    out = pd.DataFrame({"income": pivot["income"], "expense": pivot["expense"], "refunds": pivot["refund"]})
    out["net_expense"] = out["expense"] - out["refunds"]
    out["savings"] = out["income"] - out["net_expense"]
    out["savings_rate"] = np.where(out["income"] > 0, out["savings"] / out["income"].replace(0, np.nan) * 100.0, np.nan)
    out = out.reset_index().sort_values("month").reset_index(drop=True)
    return out[cols]


def add_cumulative_savings(summary):
    out = summary.copy()
    out["cumulative_savings"] = out["savings"].cumsum()
    return out


def category_breakdown(df):
    """Net expense per category (expenses - refunds, floored at 0) with percentage of the total."""
    cols = ["category", "net_expense", "pct"]
    if df.empty:
        return pd.DataFrame(columns=cols)
    exp = df[df["type"] == "expense"].groupby("category")["amount"].sum()
    ref = df[df["type"] == "refund"].groupby("category")["amount"].sum()
    net = exp.sub(ref, fill_value=0.0).clip(lower=0.0)
    net = net[net > 0].sort_values(ascending=False)
    total = net.sum()
    out = pd.DataFrame({"category": net.index, "net_expense": net.values})
    out["pct"] = out["net_expense"] / total * 100.0 if total > 0 else 0.0
    return out[cols]


def category_month_table(df):
    """Rows = category, columns = month, values = net expense (for the heat table)."""
    if df.empty:
        return pd.DataFrame()
    d = _with_month(df[df["type"].isin(["expense", "refund"])]).copy()
    d["signed"] = np.where(d["type"] == "refund", -d["amount"], d["amount"])
    table = d.pivot_table(index="category", columns="month", values="signed", aggfunc="sum", fill_value=0.0)
    return table.clip(lower=0.0)


# ----------------------------------------------------------------------------- partial months & comparison
def is_partial_month(df):
    """True when the latest month in the data ends before its last calendar day."""
    if df.empty:
        return False
    last = pd.to_datetime(df["date"]).max()
    return last.normalize() < (last + pd.offsets.MonthEnd(0)).normalize()


def latest_complete_month(df):
    """Latest month that is not a partial month (falls back to the latest month when it is the only one)."""
    if df.empty:
        return None
    months = sorted(_with_month(df)["month"].unique())
    if is_partial_month(df) and len(months) > 1:
        return pd.Timestamp(months[-2])
    return pd.Timestamp(months[-1])


def compare_with_previous_month(df, month=None, metric="net_expense"):
    """Compare one metric of `month` with the previous CALENDAR month.

    metric: income | net_expense | savings | savings_rate.  `previous` is None when the previous
    month has no data; `change_pct` is None when the previous value is None or 0.
    """
    summary = monthly_summary(df)
    result = {"month": None, "previous_month": None, "current": None, "previous": None,
              "change": None, "change_pct": None}
    if summary.empty:
        return result
    month = pd.Timestamp(month) if month is not None else latest_complete_month(df)
    prev_month = month - pd.DateOffset(months=1)
    lookup = summary.set_index("month")[metric]
    current = lookup.get(month)
    previous = lookup.get(prev_month)
    current = None if _is_missing(current) else float(current)
    previous = None if _is_missing(previous) else float(previous)
    result.update(month=month, previous_month=prev_month, current=current, previous=previous)
    if current is not None and previous is not None:
        result["change"] = current - previous
        if metric != "savings_rate":
            result["change_pct"] = safe_pct_change(current, previous)
    return result


def category_change_table(df, month=None):
    """Per category: current, previous, change, change_pct versus the previous calendar month."""
    cols = ["category", "current", "previous", "change", "change_pct"]
    if df.empty:
        return pd.DataFrame(columns=cols)
    month = pd.Timestamp(month) if month is not None else latest_complete_month(df)
    prev = month - pd.DateOffset(months=1)
    d = _with_month(df)
    cur = category_breakdown(d[d["month"] == month]).set_index("category")["net_expense"]
    pre = category_breakdown(d[d["month"] == prev]).set_index("category")["net_expense"]
    has_prev = (d["month"] == prev).any()
    rows = []
    for cat in cur.index.union(pre.index):
        c, p = float(cur.get(cat, 0.0)), (float(pre.get(cat, 0.0)) if has_prev else None)
        rows.append({"category": cat, "current": c, "previous": p,
                     "change": (c - p) if p is not None else None,
                     "change_pct": safe_pct_change(c, p) if p is not None else None})
    return pd.DataFrame(rows, columns=cols).sort_values("current", ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------------- averages and rankings
def average_daily_expense(df, start=None, end=None):
    """Net expense / calendar days in the range (NOT only days that have transactions)."""
    if df.empty:
        return 0.0
    start = pd.Timestamp(start) if start is not None else df["date"].min()
    end = pd.Timestamp(end) if end is not None else df["date"].max()
    days = (end.normalize() - start.normalize()).days + 1
    sel = filter_transactions(df, start, end)
    return calculate_kpis(sel)["net_expense"] / days if days > 0 else 0.0


def average_monthly_expense(df):
    summary = monthly_summary(df)
    return float(summary["net_expense"].mean()) if not summary.empty else 0.0


def top_transactions(df, n=10):
    exp = df[df["type"] == "expense"] if not df.empty else df
    return exp.sort_values("amount", ascending=False).head(n).reset_index(drop=True)


def weekday_spending(df):
    """Total, average and count of expense transactions per weekday (Mon..Sun)."""
    exp = df[df["type"] == "expense"] if not df.empty else df
    base = pd.DataFrame({"weekday": WEEKDAYS})
    if exp.empty:
        return base.assign(total=0.0, average=0.0, count=0)
    g = exp.groupby(exp["date"].dt.day_name())["amount"].agg(total="sum", average="mean", count="count")
    out = base.merge(g, left_on="weekday", right_index=True, how="left").fillna(0.0)
    out["count"] = out["count"].astype(int)
    return out


def week_of_month_spending(df):
    exp = df[df["type"] == "expense"] if not df.empty else df
    if exp.empty:
        return pd.DataFrame({"week_of_month": [1, 2, 3, 4, 5], "total": 0.0})
    week = ((exp["date"].dt.day - 1) // 7 + 1).clip(upper=5)
    g = exp.groupby(week)["amount"].sum().reindex(range(1, 6), fill_value=0.0)
    return pd.DataFrame({"week_of_month": g.index, "total": g.values})


def rolling_average(summary, column="net_expense", window=3):
    out = summary.copy()
    out[f"rolling_{window}m"] = out[column].rolling(window, min_periods=window).mean()
    return out


def spending_concentration(df, top_n=3):
    """Share (%) of net expense that comes from the `top_n` largest categories."""
    b = category_breakdown(df)
    return float(b.head(top_n)["pct"].sum()) if not b.empty else 0.0


def fixed_vs_variable(df):
    """Monthly net expense split into fixed (FIXED_CATEGORIES) and variable parts."""
    cols = ["month", "fixed", "variable"]
    if df.empty:
        return pd.DataFrame(columns=cols)
    d = _with_month(df[df["type"].isin(["expense", "refund"])]).copy()
    d["signed"] = np.where(d["type"] == "refund", -d["amount"], d["amount"])
    d["is_fixed"] = d["category"].isin(FIXED_CATEGORIES)
    pv = d.pivot_table(index="month", columns="is_fixed", values="signed", aggfunc="sum", fill_value=0.0)
    out = pd.DataFrame({"fixed": pv.get(True, 0.0), "variable": pv.get(False, 0.0)}, index=pv.index)
    return out.reset_index()[cols]
