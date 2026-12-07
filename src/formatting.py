"""Small display helpers shared by insights, charts and the UI (no Streamlit here)."""
import math

import pandas as pd

from src.config import CURRENCY


def format_inr(value, decimals=0):
    """Format a number in Indian digit grouping, e.g. 1234567 -> ₹12,34,567."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "N/A"
    sign = "-" if value < 0 else ""
    value = abs(float(value))
    whole, _, frac = f"{value:.{decimals}f}".partition(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        whole = ",".join(parts + [tail])
    return f"{sign}{CURRENCY}{whole}" + (f".{frac}" if decimals else "")


def format_pct(value, decimals=1, signed=False):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "N/A"
    return f"{value:+.{decimals}f}%" if signed else f"{value:.{decimals}f}%"


def month_label(month):
    """Timestamp / Period / str -> 'Oct 2026'."""
    return pd.Timestamp(month).strftime("%b %Y")
