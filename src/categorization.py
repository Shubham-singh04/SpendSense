"""Transparent keyword categoriser, user corrections, and an optional ML text classifier."""
import re

import pandas as pd

from src.config import DEFAULT_CATEGORY, RANDOM_STATE

# Checked in this order; the first category with a matching keyword wins.
KEYWORDS = {
    "Healthcare": ["pharmacy", "apollo", "medplus", "practo", "clinic", "hospital", "dental", "diagnostic",
                   "lab test", "doctor", "medicine"],
    "Education": ["udemy", "coursera", "books", "stationery", "exam", "course", "tuition", "college fee"],
    "Entertainment": ["netflix", "spotify", "bookmyshow", "pvr", "movie", "steam", "concert", "prime video"],
    "Travel": ["uber", "ola", "rapido", "metro", "petrol", "irctc", "redbus", "flight", "indigo", "bus",
               "train", "fuel"],
    "Bills": ["rent", "electricity", "bescom", "broadband", "airtel", "jio", "recharge", "gas", "water bill",
              "internet"],
    "Food": ["swiggy", "zomato", "restaurant", "cafe", "café", "grocer", "bigbasket", "dmart", "pizza",
             "chai", "bakery", "snacks", "dinner", "lunch"],
    "Shopping": ["amazon", "flipkart", "myntra", "ajio", "decathlon", "croma", "mall", "electronics"],
}
_PATTERNS = [(cat, kw, re.compile(rf"\b{re.escape(kw)}\b" if len(kw) <= 4 else rf"\b{re.escape(kw)}"))
             for cat, kws in KEYWORDS.items() for kw in kws]


def categorize(description):
    """Return (category, matched_keyword). Unknown or empty text -> ('Other', None)."""
    text = re.sub(r"\s+", " ", str(description or "").lower()).strip()
    if not text or text == "nan":
        return DEFAULT_CATEGORY, None
    for cat, kw, pattern in _PATTERNS:
        if pattern.search(text):
            return cat, kw
    return DEFAULT_CATEGORY, None


def apply_rules(df):
    """Re-categorise ONLY expense/refund rows currently labelled Other (or missing). Returns (df, n_changed)."""
    out = df.copy()
    if out.empty:
        return out, 0
    mask = out["type"].isin(["expense", "refund"]) & (out["category"].isna() | (out["category"] == DEFAULT_CATEGORY))
    changed = 0
    for idx in out.index[mask]:
        cat, kw = categorize(out.at[idx, "description"])
        if cat != DEFAULT_CATEGORY:
            out.at[idx, "category"] = cat
            changed += 1
    return out, changed


def apply_corrections(df, corrections):
    """Apply user corrections (columns: transaction_id, new_category). Later rows win."""
    if df.empty or corrections is None or corrections.empty:
        return df
    mapping = corrections.drop_duplicates("transaction_id", keep="last").set_index("transaction_id")["new_category"]
    out = df.copy()
    fix = out["transaction_id"].map(mapping)
    out["category"] = fix.where(fix.notna(), out["category"])
    return out


# ----------------------------------------------------------------------------- optional ML categoriser
def train_text_classifier(df, test_size=0.25):
    """TF-IDF (character n-grams) + Logistic Regression on expense descriptions.

    WARNING: synthetic descriptions repeat, so accuracy here looks near perfect and overstates real
    performance. Test on hand-written, unseen descriptions before believing it.
    Returns (pipeline, report_dict) or (None, {"error": ...}).
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline

    data = df[(df["type"] == "expense") & (df["category"] != DEFAULT_CATEGORY)]
    counts = data["category"].value_counts()
    data = data[data["category"].isin(counts[counts >= 5].index)]
    if data["category"].nunique() < 2:
        return None, {"error": "Need at least two categories with 5+ labelled rows."}
    x_tr, x_te, y_tr, y_te = train_test_split(data["description"].str.lower(), data["category"],
                                              test_size=test_size, stratify=data["category"],
                                              random_state=RANDOM_STATE)
    model = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)),
                          LogisticRegression(max_iter=1000))
    model.fit(x_tr, y_tr)
    pred = model.predict(x_te)
    return model, {"accuracy": float(accuracy_score(y_te, pred)), "n_train": int(len(x_tr)), "n_test": int(len(x_te)),
                   "report": classification_report(y_te, pred, zero_division=0)}
