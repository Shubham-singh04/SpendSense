"""Project-wide constants. Change thresholds here, not inside functions."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
USERS_DIR = DATA_DIR / "users"          # data/users/<username>/transactions.csv
USERS_FILE = DATA_DIR / "users.csv"     # username, display_name, salt, password_hash, profile
DEFAULT_USER = "arjun"                  # used by scripts/notebook that need one dataset


def _safe_username(username):
    name = str(username or "").strip().lower()
    if not name or not all(c.isalnum() or c == "_" for c in name):
        raise ValueError("Invalid username")
    return name


def user_data_path(username):
    return USERS_DIR / _safe_username(username) / "transactions.csv"


def corrections_path(username):
    return USERS_DIR / _safe_username(username) / "category_corrections.csv"


# ---- login (demo-grade, see README) ---------------------------------------
PBKDF2_ITERATIONS = 120_000
LOGIN_MAX_ATTEMPTS = 5                  # failed attempts per browser session before a short lock
LOGIN_LOCK_SECONDS = 30
SHOW_DEMO_ACCOUNTS = True               # set False for any real deployment

# ---- schema ---------------------------------------------------------------
REQUIRED_COLUMNS = ["transaction_id", "date", "description", "category", "type", "amount"]
TRANSACTION_TYPES = ["income", "expense", "refund"]
EXPENSE_CATEGORIES = ["Food", "Travel", "Shopping", "Bills", "Education",
                      "Entertainment", "Healthcare", "Other"]
INCOME_CATEGORIES = ["Salary", "Freelance"]
ALL_CATEGORIES = EXPENSE_CATEGORIES + INCOME_CATEGORIES
FIXED_CATEGORIES = ["Bills"]          # proxy for "fixed" spending in the EDA / forecasting notes
DEFAULT_CATEGORY = "Other"
MISSING_DESCRIPTION = "(no description)"

# ---- validation -----------------------------------------------------------
DATE_FORMAT = "%Y-%m-%d"
MAX_AMOUNT = 1_000_000.0
MAX_UPLOAD_MB = 5

# ---- insights -------------------------------------------------------------
CATEGORY_CHANGE_THRESHOLD_PCT = 20.0   # report a category change only above this
CATEGORY_MIN_PREVIOUS = 500.0          # ...and only if last month's amount was at least this (avoids noise)
TOTAL_CHANGE_THRESHOLD_PCT = 5.0
SAVINGS_RATE_THRESHOLD_POINTS = 5.0
MAX_CATEGORY_INSIGHTS = 3

# ---- forecasting ----------------------------------------------------------
MIN_MONTHS_BASELINE = 3                # under this: no forecast
MIN_MONTHS_ML = 12                     # at or above this: ML models are allowed
TRAIN_FRACTION = 0.75                  # chronological split
MIN_TRAIN_ROWS = 6
RANDOM_STATE = 42

# ---- anomaly detection ----------------------------------------------------
IQR_MULTIPLIER = 1.5
IQR_MIN_CATEGORY_ROWS = 8
RECURRING_MIN_COUNT = 3                # same description >= N times ...
RECURRING_MAX_CV = 0.05                # ...with amounts within 5% => fixed/recurring, not "unusual"
ISO_CONTAMINATION = 0.02
ISO_MIN_ROWS = 30

# ---- presentation ---------------------------------------------------------
CURRENCY = "₹"
# Palette "banknote at night": petrol-green ink, warm paper text, saffron for actions,
# jade for income and good news, coral for spending and warnings. Change the look here and in .streamlit/config.toml.
COLOR_BG = "#081A1F"          # ink
COLOR_PANEL = "#0F2A31"       # cards and panels
COLOR_RAISED = "#153640"      # hover and raised surfaces
COLOR_TEXT = "#F2EFE6"        # warm paper white
COLOR_MUTED = "#93A9AD"
COLOR_PRIMARY = "#F6A21E"     # saffron: actions and the main data series
COLOR_TEAL = "#2EC4A0"        # jade: income, savings, positive change
COLOR_AMBER = "#FFD166"       # caution
COLOR_ROSE = "#FF6B5E"        # coral: spending, negative change
COLOR_LILAC = "#8F9BFF"
COLOR_SKY = "#5CC8FF"
COLOR_SEQUENCE = ["#F6A21E", "#2EC4A0", "#8F9BFF", "#FF6B5E", "#5CC8FF", "#C98BFF", "#B6D957", "#93A9AD"]
# One fixed colour per category so "Food" looks the same in every chart. Jade is kept for income and good news.
CATEGORY_COLORS = {"Food": "#F6A21E", "Travel": "#8F9BFF", "Shopping": "#C98BFF", "Bills": "#5CC8FF",
                   "Education": "#B6D957", "Entertainment": "#FF8FB1", "Healthcare": "#FF6B5E", "Other": "#93A9AD",
                   "Salary": "#2EC4A0", "Freelance": "#7FE0C4"}

# ---- about page (edit these) ---------------------------------------------
PROJECT_NAME = "SpendSense AI"
TEAM = [("Shubham Kumar", "1MV24CD049"), ("Abhijeet Kumar Nirala", "1MV24CD001"),
        ("Arpita Kumari", "1MV24CD006"), ("Harshvardhan", "1MV24CD017")]
AUTHOR = ", ".join(f"{name} ({usn})" for name, usn in TEAM)
COLLEGE = "Sir M. Visvesvaraya Institute of Technology"
GUIDE = "Dr. Suhas"
