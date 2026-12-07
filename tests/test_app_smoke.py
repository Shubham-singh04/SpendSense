"""Headless smoke tests: every page renders without an exception, using small in-memory data."""
import pytest
from streamlit.testing.v1 import AppTest

from src.config import ROOT
from tests.helpers import clean_frame, monthly_rows

PAGES = [str(ROOT / "app.py")] + sorted(str(p) for p in (ROOT / "pages").glob("*.py"))


def loaded_app(path, rows):
    at = AppTest.from_file(path, default_timeout=120)
    at.session_state["user"] = {"username": "tester", "display_name": "Test User", "profile": ""}
    at.session_state["transactions"] = clean_frame(rows)
    at.session_state["rejected"] = None
    at.session_state["cleaning_report"] = None
    at.session_state["source_name"] = "test data"
    at.session_state["is_demo"] = False
    at.session_state["demo_error"] = None
    return at


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_with_two_years_of_data(page):
    at = loaded_app(page, monthly_rows(24)).run()
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_with_no_data(page):
    at = loaded_app(page, []).run()
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_with_one_month(page):
    at = loaded_app(page, monthly_rows(1)).run()
    assert not at.exception, [e.value for e in at.exception]


def test_forecast_page_refuses_with_two_months():
    at = loaded_app(str(ROOT / "pages" / "4_Expense_Forecast.py"), monthly_rows(2) + [("X", "2023-03-01", "x", "Food", "expense", "5")]).run()
    assert not at.exception
    assert any("Not enough history" in m.value for m in at.markdown)


def test_add_transaction_form_validates_and_adds():
    at = loaded_app(str(ROOT / "pages" / "1_Transactions.py"), monthly_rows(2)).run()
    submit = next(b for b in at.button if b.label == "Add transaction")
    submit.click().run()                                                   # empty description, amount 0
    messages = [e.value for e in at.error]
    assert "Description cannot be empty." in messages and "Amount must be greater than 0." in messages

    at.text_input[0].input("Test lunch")
    at.number_input[0].set_value(250.0)
    next(b for b in at.button if b.label == "Add transaction").click().run()
    assert not at.exception
    assert "Test lunch" in set(at.session_state["transactions"]["description"])


def test_chat_page_answers_a_typed_question_from_the_users_own_data():
    at = loaded_app(str(ROOT / "pages" / "5_Ask_SpendSense.py"), monthly_rows(3)).run()
    assert not at.exception
    at.chat_input[0].set_value("How much did I spend last month?").run()
    assert not at.exception and [m.name for m in at.chat_message] == ["user", "assistant"]
    assert "₹1,050" in at.chat_message[1].markdown[0].value                 # Feb: base 1000 + 50 step


def test_chat_page_unrelated_question_and_clear():
    at = loaded_app(str(ROOT / "pages" / "5_Ask_SpendSense.py"), monthly_rows(3)).run()
    at.chat_input[0].set_value("what is the weather").run()
    assert "can't answer" in at.chat_message[1].markdown[0].value
    next(b for b in at.button if b.label == "Clear chat").click().run()
    assert len(at.chat_message) == 0


def test_chat_page_read_aloud_toggle_does_not_break():
    at = loaded_app(str(ROOT / "pages" / "5_Ask_SpendSense.py"), monthly_rows(3)).run()
    at.toggle[0].set_value(True).run()
    at.chat_input[0].set_value("show my monthly trend").run()
    assert not at.exception and at.session_state["speak_nonce"] == 1


def test_invest_explorer_works_offline_with_labelled_sample_data():
    at = loaded_app(str(ROOT / "pages" / "6_Invest_Explorer.py"), monthly_rows(24)).run()
    assert not at.exception
    assert any("Educational tool, not investment advice" in w.value for w in at.warning)
    assert any("SAMPLE data" in w.value for w in at.warning)                  # network is disabled in tests


def test_invest_explorer_calculator_and_empty_states():
    at = loaded_app(str(ROOT / "pages" / "6_Invest_Explorer.py"), monthly_rows(24)).run()
    at.number_input[0].set_value(0).run()
    assert not at.exception and any("Enter an amount" in m.value for m in at.markdown)
    too_short = loaded_app(str(ROOT / "pages" / "6_Invest_Explorer.py"), monthly_rows(2)).run()
    assert not too_short.exception and any("Not enough history yet" in m.value for m in too_short.markdown)
