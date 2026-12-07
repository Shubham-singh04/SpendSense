"""Each logged-in user must see only their own data."""
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import config
from src.auth import hash_password
from src.config import ROOT
from tests.helpers import monthly_rows

HEADER = "transaction_id,date,description,category,type,amount\n"


def write_user_csv(folder, rows):
    folder.mkdir(parents=True, exist_ok=True)
    lines = [HEADER] + [",".join(r) + "\n" for r in rows]
    (folder / "transactions.csv").write_text("".join(lines))


@pytest.fixture
def two_users(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "USERS_DIR", tmp_path / "users")
    monkeypatch.setattr(config, "USERS_FILE", tmp_path / "users.csv")
    users = []
    for name, base in [("alice", 1000.0), ("bob", 9000.0)]:
        write_user_csv(tmp_path / "users" / name, monthly_rows(6, prefix=name[0].upper(), base=base))
        salt, digest = hash_password(f"{name}@123")
        users.append({"username": name, "display_name": name.title(), "salt": salt, "password_hash": digest, "profile": "t"})
    pd.DataFrame(users).to_csv(tmp_path / "users.csv", index=False)
    return tmp_path


def app(page="app.py"):
    return AppTest.from_file(str(ROOT / page), default_timeout=120)


def test_not_logged_in_shows_login_form_and_no_data(two_users):
    at = app().run()
    assert not at.exception
    assert [t.label for t in at.text_input] == ["Username", "Password"]
    assert "transactions" not in at.session_state


@pytest.mark.parametrize("page", ["pages/1_Transactions.py", "pages/2_Spending_Analysis.py",
                                  "pages/3_AI_Insights.py", "pages/4_Expense_Forecast.py",
                                  "pages/5_Ask_SpendSense.py", "pages/6_Invest_Explorer.py"])
def test_every_data_page_is_gated(two_users, page):
    at = app(page).run()
    assert not at.exception and "transactions" not in at.session_state
    assert any(t.label == "Username" for t in at.text_input)


def test_about_page_is_public(two_users):
    at = app("pages/7_About_Project.py").run()
    assert not at.exception and not at.text_input


def log_in(at, name, password):
    at.text_input[0].input(name)
    at.text_input[1].input(password)
    next(b for b in at.button if b.label == "Log in").click().run()
    return at


def test_login_success_loads_that_users_data(two_users):
    at = log_in(app().run(), "alice", "alice@123")
    assert not at.exception and at.session_state["user"]["username"] == "alice"
    assert at.session_state["transactions"]["transaction_id"].str.startswith("A").all()


def test_wrong_password_is_rejected_without_revealing_which_part(two_users):
    at = log_in(app().run(), "alice", "wrong")
    assert "user" not in at.session_state and "Incorrect username or password." in [e.value for e in at.error]


def test_lockout_after_repeated_failures(two_users):
    at = app().run()
    for _ in range(config.LOGIN_MAX_ATTEMPTS):
        log_in(at, "alice", "wrong")
    log_in(at, "alice", "alice@123")                   # right password, but locked
    assert "user" not in at.session_state and any("Too many failed attempts" in e.value for e in at.error)


def test_users_see_different_data(two_users):
    a = app().run(); a.session_state["user"] = {"username": "alice", "display_name": "Alice", "profile": ""}; a.run()
    b = app().run(); b.session_state["user"] = {"username": "bob", "display_name": "Bob", "profile": ""}; b.run()
    ta, tb = a.session_state["transactions"], b.session_state["transactions"]
    assert set(ta["transaction_id"]).isdisjoint(tb["transaction_id"])
    assert ta[ta["type"] == "expense"]["amount"].mean() < tb[tb["type"] == "expense"]["amount"].mean()


def test_logout_clears_everything(two_users):
    at = log_in(app().run(), "alice", "alice@123")
    next(b for b in at.sidebar.button if b.label == "Log out").click().run()
    assert "user" not in at.session_state and "transactions" not in at.session_state


def test_corrections_are_saved_per_user(two_users):
    from src.data_store import corrections_path
    at = log_in(app().run(), "alice", "alice@123")
    assert corrections_path("alice") != corrections_path("bob")
    assert corrections_path("alice").parent.name == "alice"
