"""The assistant must answer from computed numbers, understand time words, and refuse what it can't do."""
import pandas as pd
import pytest

from src.analytics import calculate_kpis, compare_with_previous_month
from src.assistant import (SUGGESTED_QUESTIONS, ask, detect_intent, find_categories, resolve_period, _normalise)
from tests.helpers import clean_frame, monthly_rows

# Jan: salary 10000, food 300, travel 100, food refund 100       -> net expense 300
# Feb: salary 10000, food 600, bills 1000                         -> net expense 1600
# Mar: salary 10000, food 400, shopping 5000, travel 50 (Mar 31)  -> net expense 5450 (latest complete month)
ROWS = [
    ("1", "2026-01-01", "Salary", "Salary", "income", "10000"), ("2", "2026-01-10", "Swiggy order", "Food", "expense", "300"),
    ("3", "2026-01-20", "Uber ride", "Travel", "expense", "100"), ("4", "2026-01-25", "Swiggy refund", "Food", "refund", "100"),
    ("5", "2026-02-01", "Salary", "Salary", "income", "10000"), ("6", "2026-02-10", "Zomato order", "Food", "expense", "600"),
    ("7", "2026-02-15", "House rent", "Bills", "expense", "1000"),
    ("8", "2026-03-01", "Salary", "Salary", "income", "10000"), ("9", "2026-03-05", "Swiggy order", "Food", "expense", "400"),
    ("10", "2026-03-20", "Amazon order", "Shopping", "expense", "5000"), ("11", "2026-03-31", "Uber ride", "Travel", "expense", "50"),
]
DF = clean_frame(ROWS)


def text(q, df=DF):
    return ask(q, df).text


# ----------------------------------------------------------------------------- numbers come from the data
def test_spend_in_a_named_month():
    assert "₹1,600" in text("How much did I spend in February?")


def test_last_month_is_relative_to_latest_complete_month():
    assert "Feb 2026" in text("How much did I spend last month?") and "₹1,600" in text("how much did i spend last month")


def test_default_period_is_latest_complete_month_and_says_so():
    a = ask("How much did I spend?", DF)
    assert "₹5,450" in a.text and "latest complete month" in a.text


def test_category_spend_nets_refunds_and_shows_share():
    t = text("What did I spend on food in January?")
    assert "₹200" in t and "66.7%" in t              # 300 - 100 refund, of 300 net spending


def test_category_synonyms():
    assert find_categories(_normalise("my swiggy and uber spending")) == ["Food", "Travel"]
    assert find_categories(_normalise("how much on groceries")) == ["Food"]
    assert find_categories(_normalise("spending other than rent")) == ["Bills"]


def test_savings_and_savings_rate():
    t = text("What is my savings rate?")
    assert "₹4,550" in t and "45.5%" in t
    assert ask("how much did I save in january", DF).intent == "savings"


def test_zero_income_savings_rate_is_na():
    no_income = clean_frame([("1", "2026-01-05", "Swiggy", "Food", "expense", "100"), ("2", "2026-01-31", "Uber", "Travel", "expense", "50")])
    assert "N/A" in text("what is my savings rate", no_income)


def test_income_last_three_months():
    assert "₹30,000" in text("What was my income in the last 3 months?")


def test_compare_with_previous_month_pairs_latest_with_the_one_before():
    t = text("Compare my spending with the previous month")
    c = compare_with_previous_month(DF, "2026-03-01", "net_expense")
    assert "₹5,450" in t and "₹1,600" in t and "Mar 2026" in t and f"{c['change_pct']:.1f}%" in t


def test_compare_named_month_and_category():
    assert "Feb 2026" in text("compare February with January") and "₹1,600" in text("compare February with January")
    t = text("Did my food spending go up?")
    assert "Food" in t and "₹400" in t and "₹600" in t and "down" in t


def test_compare_without_previous_month_is_refused_honestly():
    only_one = clean_frame(monthly_rows(1))
    a = ask("compare my spending with last month", only_one)
    assert not a.ok and "can't compare" in a.text


def test_top_expenses_with_count_and_default_history():
    a = ask("Show my 2 biggest expenses", DF)
    assert a.intent == "top_transactions" and len(a.table) == 2 and "₹5,000" in a.text
    assert a.table.iloc[0]["Category"] == "Shopping"
    assert len(ask("top three expenses", DF).table) == 3


def test_top_category_and_breakdown():
    assert "Shopping" in text("Which category do I spend the most on?")
    a = ask("show my spending breakdown", DF)
    assert a.intent == "breakdown" and a.table is not None and a.chart is not None


def test_count_and_refund_use_whole_history():
    assert "11 transactions" in text("how many transactions do I have")
    assert "₹100" in text("how much was refunded") and "1 refund" in text("how much was refunded")


def test_average_daily_uses_calendar_days():
    t = text("average daily spending in march")
    assert "₹176 per day" in t and "31 calendar days" in t          # 5450 / 31 = 175.8


def test_trend_excludes_partial_month():
    partial = clean_frame(ROWS + [("12", "2026-04-02", "Swiggy", "Food", "expense", "9")])
    t = text("show my monthly trend", partial)
    assert "Apr 2026" not in t and "3 months" in t


def test_weekday_answer():
    a = ask("which weekday do I spend the most", DF)
    assert a.intent == "weekday" and a.chart is not None


# ----------------------------------------------------------------------------- forecast and anomalies
def test_forecast_refused_with_two_months():
    a = ask("what will I spend next month?", clean_frame(monthly_rows(2)))
    assert not a.ok and "reliable forecast" in a.text


def test_forecast_with_three_months_is_baseline_average():
    a = ask("forecast next month", DF)
    assert a.ok and "₹2,450" in a.text and "estimate, not a guarantee" in a.text      # mean(300, 1600, 5450)


def test_forecast_with_two_years_mentions_range_and_warnings():
    a = ask("what will I spend next month", clean_frame(monthly_rows(24)))
    assert a.ok and "rough range" in a.text and a.table is not None


def test_unusual_transactions_found_and_explained():
    rows = [(f"F{i}", f"2026-01-{(i % 28) + 1:02d}", f"Meal {i}", "Food", "expense", str(100 + (i % 7) * 10)) for i in range(30)]
    rows.append(("BIG", "2026-01-15", "Huge dinner", "Food", "expense", "9000"))
    a = ask("Are there any unusual transactions?", clean_frame(rows))
    assert a.intent == "unusual" and "1 unusual expense" in a.text and "₹9,000" in a.text and "not a conclusion" in a.text
    assert "Why" in a.table.columns and not a.table["Why"].str.contains("fraud", case=False).any()


def test_unusual_none_found():
    rows = [(f"F{i}", "2026-01-05", f"Meal {i}", "Food", "expense", "100") for i in range(20)]
    assert "didn't find any unusual" in text("any unusual spending?", clean_frame(rows))


# ----------------------------------------------------------------------------- definitions, help, refusals
def test_definitions():
    assert "net savings ÷ income" in text("How is the savings rate calculated?")
    assert "not a verdict" in text("what does unusual mean")
    assert "excluded" in text("what is a partial month")
    assert ask("how does the forecast work", DF).intent == "definition"


def test_my_savings_rate_is_a_value_not_a_definition():
    q = _normalise("what is my savings rate")
    assert detect_intent(q, []) == "savings_rate"
    assert ask("what is my savings rate", DF).intent == "savings"          # answered with a number, not a definition


def test_help_and_greeting_work_even_without_data():
    assert ask("help", DF.iloc[0:0]).intent == "help" and ask("hello", DF).intent == "help"


def test_unrelated_questions_are_refused_not_guessed():
    for q in ["what is the weather", "who won the match", "tell me a joke"]:
        a = ask(q, DF)
        assert not a.ok and a.intent == "unknown" and "can't answer" in a.text


def test_no_data_and_empty_input():
    assert ask("how much did I spend", DF.iloc[0:0]).intent == "no_data"
    assert ask("   ", DF).intent == "empty" and ask(None, DF).intent == "empty"


def test_period_with_no_data_is_reported_not_invented():
    a = ask("how much did I spend in december 2030", DF)
    assert not a.ok and "couldn't find any transactions" in a.text and "Dec 2030" in a.text


def test_never_raises_on_odd_input():
    for q in ["???", "₹₹₹", "spend " * 200, "1 2 3", "top 99999 expenses", "last 0 months spend", "DROP TABLE users;"]:
        assert ask(q, DF).text


def test_every_suggested_question_gets_a_real_answer():
    df = clean_frame(monthly_rows(24))
    for q in SUGGESTED_QUESTIONS:
        a = ask(q, df)
        assert a.ok and a.intent != "unknown", q


# ----------------------------------------------------------------------------- period parsing
@pytest.fixture
def ref_df():
    return clean_frame(monthly_rows(24, start="2024-11-01"))


def period(q, df):
    return resolve_period(_normalise(q), df, pd.Timestamp("2026-10-01"))


def test_period_relative_words(ref_df):
    assert period("last month", ref_df).month == pd.Timestamp("2026-09-01")
    assert period("this month", ref_df).month == pd.Timestamp("2026-10-01")
    p = period("last 3 months", ref_df)
    assert (p.start, p.end) == (pd.Timestamp("2026-08-01"), pd.Timestamp("2026-10-31"))
    assert period("last six months", ref_df).start == pd.Timestamp("2026-05-01")
    assert period("last year", ref_df).start == pd.Timestamp("2025-01-01")
    assert period("this year", ref_df).start == pd.Timestamp("2026-01-01")


def test_period_named_month_picks_latest_year_in_data(ref_df):
    assert period("in november", ref_df).month == pd.Timestamp("2025-11-01")      # Nov 2024 and Nov 2025 exist; latest wins
    assert period("in october", ref_df).month == pd.Timestamp("2026-10-01")
    assert period("oct 2025", ref_df).month == pd.Timestamp("2025-10-01")
    assert period("sept 2025", ref_df).month == pd.Timestamp("2025-09-01")


def test_period_year_and_all(ref_df):
    p = period("in 2025", ref_df)
    assert (p.start, p.end, p.kind) == (pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31"), "year")
    assert period("overall", ref_df).kind == "all" and period("spending", ref_df) is None


def test_may_is_only_a_month_in_month_contexts(ref_df):
    assert period("may i see my spending", ref_df) is None
    assert period("spending in may", ref_df).month == pd.Timestamp("2026-05-01")
    assert period("may 2025", ref_df).month == pd.Timestamp("2025-05-01")


def test_intent_priorities():
    cases = {"compare my food spending with last month": "compare", "which category increased the most": "compare",
             "what is the largest expense": "top_transactions", "where does my money go": "top_category",
             "how many transactions": "count", "how much did I earn": "income", "my freelance income": "income",
             "average monthly spending": "average"}
    for q, intent in cases.items():
        assert detect_intent(_normalise(q), find_categories(_normalise(q))) == intent, q


def test_assistant_agrees_with_analytics_functions():
    k = calculate_kpis(DF[DF["month"] == pd.Timestamp("2026-03-01")])
    assert f"₹{k['net_expense']:,.0f}" in text("how much did I spend in march")


def test_monthly_average_defaults_to_all_complete_months():
    a = ask("average monthly spending", DF)
    assert "₹2,450 per month" in a.text and "3 months" in a.text           # mean(300, 1600, 5450)


# ----------------------------------------------------------------------------- investing questions
def test_invest_question_gives_the_users_own_numbers_and_a_pointer():
    df = clean_frame(monthly_rows(8, base=1000.0, step=0.0))                     # salary 5000, spend 1000 -> save 4000 a month
    a = ask("How much can I invest each month?", df)
    assert a.intent == "invest" and "₹4,000" in a.text and "Invest Explorer" in a.text and a.table is not None


def test_stock_picking_requests_are_declined_but_still_helpful():
    df = clean_frame(monthly_rows(8, base=1000.0, step=0.0))
    for q in ["which stock should I buy?", "best mutual funds to pick", "recommend shares to invest in"]:
        a = ask(q, df)
        assert a.intent == "invest" and "can't recommend" in a.text
        assert "Reliance" not in a.text and "TCS" not in a.text


def test_invest_with_too_little_history_is_honest():
    a = ask("can I invest?", clean_frame(monthly_rows(2)))
    assert a.intent == "invest" and "complete month" in a.text


def test_investing_words_are_not_confused_with_spending():
    assert detect_intent(_normalise("how much did I spend last month"), []) == "spend"
    assert detect_intent(_normalise("how much should I invest in stocks"), []) == "invest"
