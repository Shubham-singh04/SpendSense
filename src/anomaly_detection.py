"""Unusual-transaction detection: per-category IQR (transparent) and Isolation Forest (second opinion).

A flag means "unusual - needs review". It is never a verdict: we cannot know intent from an amount,
so the words fraud / suspicious are deliberately not used.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src import config as C
from src.formatting import format_inr

OUTPUT_COLUMNS = ["transaction_id", "date", "description", "category", "amount", "method", "detail", "reason"]


def _empty():
    return pd.DataFrame(columns=OUTPUT_COLUMNS)


def recurring_mask(expenses, min_count=C.RECURRING_MIN_COUNT, max_cv=C.RECURRING_MAX_CV):
    """True for fixed, repeating charges (rent, subscriptions): same description, near-identical amounts."""
    if expenses.empty:
        return pd.Series(False, index=expenses.index)
    stats = expenses.groupby("description")["amount"].agg(["count", "mean", "std"])
    stats["cv"] = (stats["std"].fillna(0) / stats["mean"]).fillna(0)
    recurring = stats[(stats["count"] >= min_count) & (stats["cv"] <= max_cv)].index
    return expenses["description"].isin(recurring)


def _prepare(df, exclude_recurring):
    exp = df[df["type"] == "expense"].copy() if not df.empty else df
    if exp.empty:
        return exp
    if exclude_recurring:
        exp = exp[~recurring_mask(exp)]
    return exp


def _fences(values, multiplier):
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    iqr = q3 - q1
    return q1, q3, iqr, q3 + multiplier * iqr


def detect_iqr(df, multiplier=C.IQR_MULTIPLIER, min_category_rows=C.IQR_MIN_CATEGORY_ROWS,
               exclude_recurring=True):
    """Flag expenses above Q3 + multiplier * IQR, computed per category.

    Categories with fewer than `min_category_rows` rows use the overall expense fence instead.
    Refunds and income are never analysed. Returns a frame with a plain-English `reason` per row.
    """
    exp = _prepare(df, exclude_recurring)
    if exp.empty or len(exp) < 2:
        return _empty()
    overall_fence = _fences(exp["amount"], multiplier)[3]
    rows = []
    for cat, group in exp.groupby("category"):
        if len(group) >= min_category_rows:
            fence, scope = _fences(group["amount"], multiplier)[3], f"for {cat}"
        else:
            fence, scope = overall_fence, f"for expenses overall ({cat} has too few transactions for its own limit)"
        for _, r in group[group["amount"] > fence].iterrows():
            rows.append({**{k: r[k] for k in ("transaction_id", "date", "description", "category", "amount")},
                         "method": "IQR", "detail": float(fence),
                         "reason": f"Amount {format_inr(r['amount'])} is above the usual upper limit "
                                   f"{format_inr(fence)} {scope}."})
    if not rows:
        return _empty()
    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS).sort_values("amount", ascending=False).reset_index(drop=True)


def detect_isolation_forest(df, contamination=C.ISO_CONTAMINATION, min_rows=C.ISO_MIN_ROWS,
                            exclude_recurring=True, random_state=C.RANDOM_STATE):
    """Isolation Forest on [log amount, amount relative to the category median, weekday].

    `contamination` is the share of rows we ASK it to flag; it is a setting, not something it discovers.
    """
    exp = _prepare(df, exclude_recurring)
    if len(exp) < min_rows:
        return _empty()
    exp = exp.copy()
    exp["log_amount"] = np.log1p(exp["amount"])
    median = exp.groupby("category")["amount"].transform("median")
    exp["rel_amount"] = np.log1p(exp["amount"]) - np.log1p(median)
    exp["weekday_num"] = pd.to_datetime(exp["date"]).dt.weekday
    X = exp[["log_amount", "rel_amount", "weekday_num"]].to_numpy()
    model = IsolationForest(n_estimators=200, contamination=contamination, random_state=random_state)
    pred = model.fit_predict(X)
    exp["score"] = model.score_samples(X)
    flagged = exp[pred == -1].copy()
    if flagged.empty:
        return _empty()
    rows = []
    for _, r in flagged.iterrows():
        typical = float(median.loc[r.name])
        ratio = r["amount"] / typical if typical > 0 else float("nan")
        how = f"{ratio:.1f}x the typical {r['category']} amount ({format_inr(typical)})" if ratio >= 1 \
            else f"only {ratio:.2f}x the typical {r['category']} amount ({format_inr(typical)})"
        rows.append({**{k: r[k] for k in ("transaction_id", "date", "description", "category", "amount")},
                     "method": "Isolation Forest", "detail": float(r["score"]),
                     "reason": f"Isolation Forest found this transaction easy to isolate (score {r['score']:.2f}): "
                               f"{format_inr(r['amount'])} is {how}."})
    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS).sort_values("detail").reset_index(drop=True)


def compare_methods(iqr_flags, iso_flags):
    """Overlap between the two detectors (counts and ids)."""
    a, b = set(iqr_flags["transaction_id"]), set(iso_flags["transaction_id"])
    return {"both": sorted(a & b), "iqr_only": sorted(a - b), "isolation_forest_only": sorted(b - a),
            "n_iqr": len(a), "n_isolation_forest": len(b)}
