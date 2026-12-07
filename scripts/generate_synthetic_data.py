"""
SpendSense AI - synthetic data generator.

*** ALL DATA PRODUCED HERE IS SYNTHETIC (invented). Not real transactions. ***

Run from the project root:
    python scripts/generate_synthetic_data.py              # standard files
    python scripts/generate_synthetic_data.py --with-large # also a >5 MB file (do not commit it)

Files written
    data/users.csv                              demo logins (salted PBKDF2 hashes; password = <username>@123)
    data/users/<username>/transactions.csv      one dataset per demo user (5 users, different profiles)
    data/users/<username>/category_corrections.csv   header only; the app appends that user's corrections
    data/sample_upload.csv          small CLEAN file for live demos (3 months, ids start with S)
    data/test_uploads/edge_*.csv    files for the manual QA / error-handling tasks (4.6, 4.12, 5.2)

Users: arjun (24 months, deliberately dirty file), priya (high earner), rahul (student, tight budget),
ananya (family, big bills), kiran (8 months: baseline forecast only), meera (2 months: no forecast).

ASSUMPTIONS (state these in your report):
    * Fixed seed (42): running the script twice gives identical files.
    * Salary is constant: 65,000 on the 1st. Freelance income appears in ~35% of full months.
    * Rent 15,000 on the 1st. Other bills are fixed amounts, except electricity (random) and gas.
    * FESTIVE UPLIFT: Shopping and Entertainment transaction counts are multiplied in October (x1.5) and
      December (x1.3). This is an ASSUMPTION built into the generator, not a discovery. If a model "finds"
      this seasonality, it only found what was put there.
    * There is no long-term trend in spending.
    * Weekend days are 1.5x more likely for Food, Shopping and Entertainment.
    * Amounts per merchant are log-normal, so a few larger-than-usual purchases occur naturally.
      These produce some false positives in the anomaly detectors (useful for Task 3.9).
"""
import argparse
import copy
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.auth import hash_password  # noqa: E402

# ----------------------------------------------------------------------------- settings
SEED = 42
END = pd.Timestamp("2026-11-04")        # Nov 2026 is a PARTIAL month on purpose (forecast must exclude it)
FESTIVE = {10: 1.5, 12: 1.3}            # month -> count multiplier for Shopping / Entertainment
COLUMNS = ["transaction_id", "date", "description", "category", "type", "amount"]

DATA = ROOT / "data"
USERS_DIR = DATA / "users"
TEST_DIR = DATA / "test_uploads"

DEFAULTS = dict(income_desc="Monthly salary credit", bill_scale=1.0, amount_scale=1.0, rate_mult={},
                freelance_prob=0.35, freelance_units=(16, 41), seed_offset=0, dirty=False, planted=[],
                guaranteed_refund=False, start="2024-11-01")
# Each profile changes salary, rent, bills, how many transactions per category and how large they are.
PROFILES = [
    dict(username="arjun", display_name="Arjun Mehta", salary=65000, rent=15000, dirty=True, guaranteed_refund=True,
         profile="Software engineer, steady salary. 24 months. Deliberately dirty file (rejected rows, planted purchases)",
         planted=[("T9001", "2025-08-18", "Croma laptop purchase", "Shopping", 48000.00),
                  ("T9002", "2026-01-09", "Emirates international flight booking", "Travel", 36500.00),
                  ("T9003", "2026-06-22", "Dental surgery - Manipal Hospital", "Healthcare", 27500.00)]),
    dict(username="priya", display_name="Priya Nair", salary=90000, rent=24000, bill_scale=1.3, amount_scale=1.4,
         freelance_prob=0.2, seed_offset=1,
         rate_mult={"Food": 1.2, "Travel": 1.3, "Shopping": 1.3, "Entertainment": 1.4},
         profile="Senior analyst, high income, high dining and travel. 24 months",
         planted=[("T9001", "2025-09-20", "Goa trip - hotel booking", "Travel", 58000.00),
                  ("T9002", "2026-02-14", "Apple MacBook - Croma", "Shopping", 135000.00)]),
    dict(username="rahul", display_name="Rahul Verma", salary=18000, rent=6500, bill_scale=0.5, amount_scale=0.5,
         freelance_prob=0.6, freelance_units=(4, 17), seed_offset=2, income_desc="Monthly stipend",
         rate_mult={"Food": 1.1, "Shopping": 0.6, "Healthcare": 0.5, "Entertainment": 0.8, "Education": 1.8},
         profile="Student on a stipend plus freelance gigs, tight budget, savings often near zero. 24 months",
         planted=[("T9001", "2026-04-05", "Gaming laptop down payment", "Shopping", 32000.00)]),
    dict(username="ananya", display_name="Ananya Iyer", salary=140000, rent=35000, bill_scale=1.8, amount_scale=1.6,
         freelance_prob=0.1, seed_offset=3,
         rate_mult={"Healthcare": 2.5, "Education": 2.5, "Shopping": 1.5, "Food": 1.3},
         profile="Family household, high income, big bills, healthcare and education. 24 months",
         planted=[("T9001", "2025-12-22", "School annual fees - DPS", "Education", 85000.00),
                  ("T9002", "2026-05-10", "Hospital admission - Manipal", "Healthcare", 96000.00)]),
    dict(username="kiran", display_name="Kiran Rao", salary=52000, rent=12000, start="2026-03-01", seed_offset=4,
         profile="Recently joined: 8 complete months, so only a baseline forecast is allowed"),
    dict(username="meera", display_name="Meera Das", salary=45000, rent=10000, start="2026-09-01", seed_offset=5,
         profile="Brand-new user: 2 complete months, so the forecast page refuses to forecast"),
]

# category -> (average transactions per full month, [(description, median amount, sigma, weight), ...])
VARIABLE = {
    "Food": (16, [
        ("Swiggy order", 320, 0.45, 3), ("Zomato order", 340, 0.45, 3),
        ("BigBasket grocery", 1100, 0.50, 1.5), ("DMart grocery", 1500, 0.50, 1.2),
        ("Restaurant dinner", 650, 0.50, 2), ("Cafe Coffee Day", 240, 0.40, 2),
        ("Local grocery store", 450, 0.50, 2), ("Chai and snacks", 80, 0.40, 2),
        ("Dominos Pizza", 520, 0.35, 1)]),
    "Travel": (10, [
        ("Uber ride", 260, 0.50, 3), ("Ola ride", 220, 0.50, 2), ("Rapido bike taxi", 90, 0.40, 3),
        ("Namma Metro recharge", 500, 0.30, 1), ("HP petrol pump", 1200, 0.35, 2),
        ("IRCTC train ticket", 900, 0.60, 0.6), ("RedBus ticket", 1100, 0.50, 0.5),
        ("IndiGo flight ticket", 6200, 0.45, 0.25)]),
    "Shopping": (3.5, [
        ("Amazon order", 1400, 0.70, 3), ("Flipkart order", 1300, 0.70, 2), ("Myntra order", 1800, 0.50, 1.5),
        ("Ajio order", 1500, 0.50, 1), ("Decathlon sports store", 2200, 0.50, 0.5),
        ("Croma electronics", 4500, 0.60, 0.4)]),
    "Entertainment": (1.8, [
        ("BookMyShow movie tickets", 600, 0.30, 2), ("PVR Cinemas", 700, 0.30, 1),
        ("Steam game purchase", 899, 0.50, 0.5), ("Concert ticket", 2500, 0.40, 0.2)]),
    "Education": (0.8, [
        ("Udemy course", 499, 0.40, 2), ("Amazon books", 450, 0.50, 2), ("Stationery shop", 180, 0.40, 2),
        ("Coursera subscription", 3000, 0.30, 0.3), ("Exam registration fee", 1500, 0.30, 0.3)]),
    "Healthcare": (1.0, [
        ("Apollo Pharmacy", 450, 0.60, 3), ("MedPlus pharmacy", 380, 0.50, 2), ("Practo consultation", 600, 0.30, 1),
        ("Diagnostic lab test", 1400, 0.40, 1), ("Dental clinic", 1800, 0.50, 0.4)]),
    "Other": (1.5, [
        ("ATM cash withdrawal", 2000, 0.50, 3), ("Gift for friend", 1500, 0.60, 1),
        ("Temple donation", 501, 0.40, 0.5), ("Courier charges", 150, 0.40, 1),
        ("Laundry service", 350, 0.30, 1.5), ("Salon haircut", 400, 0.30, 1.5)]),
}
WEEKEND_BIAS = {"Food", "Shopping", "Entertainment"}

REFUNDS = [("Myntra refund", "Shopping"), ("Amazon refund", "Shopping"), ("Flipkart refund", "Shopping"),
           ("Swiggy refund", "Food"), ("Uber refund", "Travel"), ("IRCTC refund", "Travel")]


# ----------------------------------------------------------------------------- generation
def generate_clean(rng, p):
    """Return a list of clean transaction dicts (no ids yet) for profile `p`."""
    rows = []

    def add(date, desc, cat, typ, amt):
        rows.append(dict(id=None, date=pd.Timestamp(date), description=desc, category=cat,
                         type=typ, amount=round(float(amt), 2)))

    for period in pd.period_range(pd.Timestamp(p["start"]), END, freq="M"):
        first = period.start_time
        last = min(period.end_time.normalize(), END)
        days = pd.date_range(first, last)
        n_days = len(days)
        frac = n_days / period.days_in_month          # < 1 only for the partial month
        wk = np.array([1.5 if d.weekday() >= 5 else 1.0 for d in days])

        def pick_day(bias=False):
            return days[rng.choice(n_days, p=(wk / wk.sum()) if bias else None)]

        # fixed monthly items: (day of month, description, category, type, amount)
        fixed = [(1, p["income_desc"], "Salary", "income", p["salary"]),
                 (1, "House rent", "Bills", "expense", p["rent"]),
                 (5, "Airtel broadband bill", "Bills", "expense", 799),
                 (8, "Jio mobile recharge", "Bills", "expense", 349),
                 (15, "Netflix subscription", "Entertainment", "expense", 199),
                 (20, "Spotify subscription", "Entertainment", "expense", 119)]
        if period.month % 2 == 0:
            fixed.append((18, "Indane gas cylinder", "Bills", "expense", 950 * p["bill_scale"]))
        for day, desc, cat, typ, amt in fixed:
            if day <= n_days:
                add(days[day - 1], desc, cat, typ, amt)

        eb_day = int(rng.integers(10, 15))              # electricity bill: variable amount
        bs = p["bill_scale"]
        eb_amt = float(np.clip(rng.normal(1400 * bs, 350 * bs), 700 * bs, 2600 * bs))
        if eb_day <= n_days:
            add(days[eb_day - 1], "BESCOM electricity bill", "Bills", "expense", eb_amt)

        if frac == 1 and rng.random() < p["freelance_prob"]:           # occasional freelance income
            add(pick_day(), "Freelance project payment", "Freelance", "income", int(rng.integers(*p["freelance_units"])) * 500)

        for cat, (rate, items) in VARIABLE.items():
            mult = FESTIVE.get(period.month, 1.0) if cat in ("Shopping", "Entertainment") else 1.0
            weights = np.array([it[3] for it in items], dtype=float)
            for _ in range(rng.poisson(rate * frac * mult * p["rate_mult"].get(cat, 1.0))):
                desc, median, sigma, _w = items[rng.choice(len(items), p=weights / weights.sum())]
                amt = max(10.0, median * p["amount_scale"] * rng.lognormal(0, sigma))
                add(pick_day(cat in WEEKEND_BIAS), desc, cat, "expense", amt)

        for _ in range(rng.poisson(0.8 * frac)):        # refunds (positive amount, type = refund)
            desc, cat = REFUNDS[rng.integers(len(REFUNDS))]
            add(pick_day(), desc, cat, "refund", max(50.0, 700 * rng.lognormal(0, 0.6)))

    if p["guaranteed_refund"]:                      # refund named in the roadmap
        add("2025-03-12", "Myntra refund", "Shopping", "refund", 1650.00)
    for tid, d, desc, cat, amt in p["planted"]:     # planted large purchases (sanity check for detectors)
        add(d, desc, cat, "expense", amt)
        rows[-1]["id"] = tid
    return rows


def assign_ids_and_format(rows):
    """Sort by date (income first on a tie), give T0001.. ids, convert to string records."""
    order = {"income": 0, "expense": 1, "refund": 2}
    rows = sorted(rows, key=lambda r: (r["date"], order[r["type"]]))
    n, out = 0, []
    for r in rows:
        if r["id"] is None:
            n += 1
            r["id"] = f"T{n:04d}"
        out.append(dict(transaction_id=r["id"], date=r["date"].strftime("%Y-%m-%d"),
                        description=r["description"], category=r["category"], type=r["type"],
                        amount=f"{r['amount']:.2f}"))
    return out


def make_dirty(clean, rng):
    """Inject data-quality problems into a copy of the clean records.

    Rejected by the cleaner (exactly 4): invalid date, missing amount, negative amount, duplicate id.
    Repaired by the cleaner: missing expense category (-> Other), whitespace / mixed case.
    Left as-is (miscategorised on purpose, for the categoriser and correction editor): 12 rows labelled Other.
    """
    dirty = copy.deepcopy(clean)
    pool = [i for i, r in enumerate(dirty)
            if r["type"] == "expense" and r["category"] in ("Food", "Travel")
            and not r["transaction_id"].startswith("T9") and "2025-01-01" <= r["date"] <= "2026-09-30"]
    pick = [int(x) for x in rng.choice(pool, 24, replace=False)]
    i_date, i_amt, i_neg, i_cat, i_dup = pick[:5]
    ws, other = pick[5:13], pick[13:25]

    dirty[i_date]["date"] = "not a date"
    dirty[i_amt]["amount"] = ""
    dirty[i_neg]["amount"] = "-250"
    dirty[i_cat]["category"] = ""
    for k, i in enumerate(ws):                                    # repairable formatting problems
        r = dirty[i]
        if k % 4 == 0:
            r["description"] = f"  {r['description']}  "
        elif k % 4 == 1:
            r["type"] = "EXPENSE"
        elif k % 4 == 2:
            r["category"] = r["category"].lower()
        else:
            r["type"], r["category"] = " Expense ", r["category"] + " "
    for i in other:                                               # keyword descriptions labelled Other
        dirty[i]["category"] = "Other"
    dirty.insert(i_dup + 3, dict(dirty[i_dup]))                   # double-posted transaction: same id again
    return dirty


# ----------------------------------------------------------------------------- output helpers
def write_csv(rows, path, encoding="utf-8"):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=COLUMNS).to_csv(path, index=False, encoding=encoding)


def subset(rows, start, end, prefix=None, types=None):
    out = [copy.deepcopy(r) for r in rows if start <= r["date"] <= end and not r["transaction_id"].startswith("T9")
           and (types is None or r["type"] in types)]
    if prefix:
        for n, r in enumerate(out, 1):
            r["transaction_id"] = f"{prefix}{n:04d}"
    return out


def write_test_uploads(clean, with_large):
    # clean, different sizes (forecast readiness gate)
    write_csv(subset(clean, "2026-09-01", "2026-10-31"), TEST_DIR / "edge_2_months_same_ids.csv")  # ids collide on append
    write_csv(subset(clean, "2026-05-01", "2026-10-31", "M"), TEST_DIR / "edge_6_months.csv")
    write_csv(subset(clean, "2026-10-01", "2026-10-31", "O"), TEST_DIR / "edge_single_month.csv")
    write_csv(subset(clean, "2026-08-01", "2026-10-31", "N", {"expense"}), TEST_DIR / "edge_no_income.csv")
    write_csv(subset(clean, "2024-11-01", "2026-10-31", "R", {"refund"})[:12], TEST_DIR / "edge_only_refunds.csv")

    # structurally wrong files
    few = subset(clean, "2026-10-01", "2026-10-31", "C")[:30]
    pd.DataFrame(few)[["date", "description", "amount"]].to_csv(TEST_DIR / "edge_missing_columns.csv", index=False)
    renamed = pd.DataFrame(few).rename(columns={"transaction_id": "Txn Ref", "date": "Txn Date",
                                                "description": "Narration", "category": "Group",
                                                "type": "Dr/Cr", "amount": "Amount (INR)"})
    renamed.to_csv(TEST_DIR / "edge_wrong_column_names.csv", index=False)
    pd.DataFrame(columns=COLUMNS).to_csv(TEST_DIR / "edge_header_only.csv", index=False)
    (TEST_DIR / "edge_zero_bytes.csv").write_bytes(b"")

    # every row invalid -> everything rejected
    bad = [("X001", "not a date", "Bad date", "Food", "expense", "100"),
           ("X002", "2026-02-30", "Impossible date", "Food", "expense", "100"),
           ("X003", "2026-10-02", "Text amount", "Food", "expense", "abc"),
           ("X004", "2026-10-03", "Zero amount", "Food", "expense", "0"),
           ("X005", "2026-10-04", "Negative amount", "Food", "expense", "-100"),
           ("X006", "2026-10-05", "Unknown type", "Food", "transfer", "100"),
           ("", "2026-10-06", "Missing id", "Food", "expense", "100")]
    pd.DataFrame(bad, columns=COLUMNS).to_csv(TEST_DIR / "edge_all_invalid.csv", index=False)

    # non-UTF-8 file (Windows-1252) to exercise the encoding fallback
    latin = [("L001", "2026-10-03", "Café Coffee Day", "Food", "expense", "240.00"),
             ("L002", "2026-10-04", "Crêpe house dinner", "Food", "expense", "780.00"),
             ("L003", "2026-10-01", "Monthly salary credit", "Salary", "income", "65000.00")]
    pd.DataFrame(latin, columns=COLUMNS).to_csv(TEST_DIR / "edge_latin1_encoding.csv", index=False, encoding="cp1252")

    if with_large:                                                  # for the 5 MB upload-limit test
        base, rows, k = [r for r in clean if r["type"] != "income"], [], 0
        while len(rows) < 110_000:
            for r in base:
                k += 1
                rows.append({**r, "transaction_id": f"L{k:06d}"})
        write_csv(rows, TEST_DIR / "edge_too_large.csv")


def user_salt(username):
    """Deterministic salt so the demo files are reproducible. Real systems must use a random salt per user."""
    return hashlib.sha256(f"spendsense-demo-salt-{username}".encode()).hexdigest()[:32]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-large", action="store_true", help="also write a >5 MB test file")
    args = ap.parse_args()

    user_rows, first_clean = [], None
    for prof in PROFILES:
        p = {**DEFAULTS, **prof}
        rng = np.random.default_rng(SEED + p["seed_offset"])
        clean = assign_ids_and_format(generate_clean(rng, p))
        rows = make_dirty(clean, rng) if p["dirty"] else clean
        folder = USERS_DIR / p["username"]
        write_csv(rows, folder / "transactions.csv")
        pd.DataFrame(columns=["transaction_id", "new_category"]).to_csv(folder / "category_corrections.csv", index=False)
        salt, digest = hash_password(f"{p['username']}@123", user_salt(p["username"]))
        user_rows.append(dict(username=p["username"], display_name=p["display_name"], salt=salt,
                              password_hash=digest, profile=p["profile"]))
        if first_clean is None:
            first_clean = clean                         # upload demo/test files are built from the first user
        print(f"{p['username']:<8} {len(rows):>5} SYNTHETIC rows -> {folder / 'transactions.csv'}")

    pd.DataFrame(user_rows).to_csv(DATA / "users.csv", index=False)
    write_csv(subset(first_clean, "2026-08-01", "2026-10-31", "S"), DATA / "sample_upload.csv")
    write_test_uploads(first_clean, args.with_large)
    print(f"Logins written to {DATA / 'users.csv'} (password = <username>@123)")
    print(f"Test-upload files written to {TEST_DIR}")


if __name__ == "__main__":
    main()
