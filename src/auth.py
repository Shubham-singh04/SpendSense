"""Demo-grade authentication: salted PBKDF2 password hashes in data/users.csv. No Streamlit here.

This is enough to give each demo user their own data. It is NOT production security: no registration,
no password reset, no HTTPS handling, and the attempt limit lives in the browser session only.
"""
import hashlib
import hmac
import os

import pandas as pd

from src import config as C

USER_COLUMNS = ["username", "display_name", "salt", "password_hash", "profile"]


def hash_password(password, salt_hex=None):
    """Return (salt_hex, hash_hex). A random salt is used unless one is supplied."""
    salt = bytes.fromhex(salt_hex) if salt_hex else os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", str(password).encode("utf-8"), salt, C.PBKDF2_ITERATIONS)
    return salt.hex(), digest.hex()


def load_users():
    path = C.USERS_FILE
    if not path.exists():
        return pd.DataFrame(columns=USER_COLUMNS)
    return pd.read_csv(path, dtype=str).fillna("")


def authenticate(username, password):
    """Return {'username','display_name','profile'} when the credentials are right, else None."""
    name = str(username or "").strip().lower()
    users = load_users()
    row = users[users["username"] == name]
    if row.empty:                                   # do the same work so timing does not reveal valid usernames
        hash_password(password or "", "00" * 16)
        return None
    r = row.iloc[0]
    _, candidate = hash_password(password or "", r["salt"])
    if not hmac.compare_digest(candidate, r["password_hash"]):
        return None
    return {"username": r["username"], "display_name": r["display_name"], "profile": r["profile"]}
