import pandas as pd
import pytest

from src import config
from src.auth import authenticate, hash_password


@pytest.fixture
def users_file(tmp_path, monkeypatch):
    rows = []
    for name, display in [("alice", "Alice A"), ("bob", "Bob B")]:
        salt, digest = hash_password(f"{name}@123")
        rows.append({"username": name, "display_name": display, "salt": salt, "password_hash": digest, "profile": "test"})
    path = tmp_path / "users.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    monkeypatch.setattr(config, "USERS_FILE", path)
    return path


def test_hash_is_salted_and_deterministic_for_same_salt():
    s1, h1 = hash_password("secret")
    s2, h2 = hash_password("secret")
    assert s1 != s2 and h1 != h2                      # random salt each time
    assert hash_password("secret", s1)[1] == h1       # same salt + password -> same hash
    assert hash_password("Secret", s1)[1] != h1       # case matters


def test_correct_login(users_file):
    user = authenticate("alice", "alice@123")
    assert user["username"] == "alice" and user["display_name"] == "Alice A"


def test_username_is_trimmed_and_case_insensitive(users_file):
    assert authenticate("  ALICE ", "alice@123")["username"] == "alice"


def test_wrong_password_unknown_user_and_empty_input(users_file):
    assert authenticate("alice", "bob@123") is None
    assert authenticate("alice", "") is None
    assert authenticate("nobody", "alice@123") is None
    assert authenticate("", "") is None and authenticate(None, None) is None


def test_missing_users_file_means_nobody_can_log_in(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "USERS_FILE", tmp_path / "missing.csv")
    assert authenticate("alice", "alice@123") is None


def test_plain_password_is_not_stored(users_file):
    assert "alice@123" not in users_file.read_text()


@pytest.mark.parametrize("bad", ["../x", "a/b", "", "a b", None])
def test_unsafe_usernames_cannot_build_paths(bad):
    with pytest.raises(ValueError):
        config.user_data_path(bad)
