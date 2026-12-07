import pandas as pd
import pytest

from src.categorization import apply_corrections, apply_rules, categorize, train_text_classifier
from tests.helpers import clean_frame


@pytest.mark.parametrize("text,expected", [
    ("Swiggy order", "Food"), ("ZOMATO ORDER", "Food"), ("  Local grocery store ", "Food"),
    ("Uber ride", "Travel"), ("Namma Metro recharge", "Travel"), ("IndiGo flight ticket", "Travel"),
    ("Amazon order", "Shopping"), ("Myntra order", "Shopping"),
    ("Amazon books", "Education"), ("Udemy course", "Education"),
    ("BESCOM electricity bill", "Bills"), ("House rent", "Bills"), ("Jio mobile recharge", "Bills"),
    ("Netflix subscription", "Entertainment"), ("PVR Cinemas", "Entertainment"),
    ("Apollo Pharmacy", "Healthcare"), ("Dental surgery - Manipal Hospital", "Healthcare"),
])
def test_known_merchants(text, expected):
    assert categorize(text)[0] == expected


def test_matched_keyword_is_returned():
    assert categorize("Zomato order") == ("Food", "zomato")


@pytest.mark.parametrize("text", ["", None, "   ", "Random unknown shop", "ATM cash withdrawal", "Coca-Cola stall"])
def test_unknown_or_empty_goes_to_other(text):
    assert categorize(text) == ("Other", None)


def test_short_keywords_need_whole_words():
    assert categorize("Pholadevi store")[0] == "Other"       # contains 'ola' inside a word
    assert categorize("Ola ride")[0] == "Travel"


def test_apply_rules_only_touches_other_expenses():
    df = clean_frame([("1", "2026-01-01", "Zomato order", "Other", "expense", "100"),
                      ("2", "2026-01-01", "Zomato order", "Shopping", "expense", "100"),
                      ("3", "2026-01-01", "Mystery", "Other", "expense", "100")])
    out, n = apply_rules(df)
    assert n == 1 and list(out["category"]) == ["Food", "Shopping", "Other"]


def test_apply_corrections_overrides_and_later_wins():
    df = clean_frame([("1", "2026-01-01", "Mystery", "Other", "expense", "100"),
                      ("2", "2026-01-01", "Mystery", "Other", "expense", "100")])
    corr = pd.DataFrame({"transaction_id": ["1", "1"], "new_category": ["Food", "Travel"]})
    assert list(apply_corrections(df, corr)["category"]) == ["Travel", "Other"]
    assert apply_corrections(df, pd.DataFrame(columns=["transaction_id", "new_category"])).equals(df)


def test_text_classifier_runs_and_handles_too_little_data():
    rows, i = [], 0
    for cat, names in {"Food": ["swiggy order", "zomato order", "cafe"], "Travel": ["uber ride", "ola ride", "metro"]}.items():
        for _ in range(12):
            for nme in names:
                i += 1
                rows.append((str(i), "2026-01-01", nme, cat, "expense", "10"))
    model, report = train_text_classifier(clean_frame(rows))
    assert model is not None and 0 <= report["accuracy"] <= 1
    assert train_text_classifier(clean_frame(rows[:3]))[0] is None
