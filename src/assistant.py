"""Ask SpendSense: a rule-based assistant that answers questions about the logged-in user's OWN transactions.

How it works (no network, no language model, nothing leaves the machine):
    question text -> find a time period, categories and an intent with simple rules
                  -> call the existing analytics / forecasting / anomaly functions
                  -> build the answer sentence from the computed numbers.

It only understands the question types listed in HELP_TEXT. Anything else gets an honest "I can't answer that"
plus examples, never a guess. Every number in an answer comes from a function in src/ (no hardcoded values).
"""
import re
from dataclasses import dataclass

import pandas as pd

from src import charts
from src.analytics import (average_daily_expense, average_monthly_expense, calculate_kpis, category_breakdown,
                           category_change_table, compare_with_previous_month, filter_transactions,
                           latest_complete_month, monthly_summary, top_transactions, weekday_spending)
from src.anomaly_detection import detect_iqr, recurring_mask
from src.forecasting import forecast_next_month, monthly_expense_series
from src.investing import investable_amount
from src.formatting import format_inr, format_pct, month_label

SUGGESTED_QUESTIONS = [
    "How much did I spend last month?",
    "What is my savings rate?",
    "Which category do I spend the most on?",
    "Compare my spending with the previous month",
    "Show my 5 biggest expenses",
    "Are there any unusual transactions?",
    "What will I spend next month?",
    "Show my monthly trend",
    "How much can I invest each month?",
]

HELP_TEXT = """I answer questions about **your own transactions**. I'm rule-based, not a general chatbot, so I only know these question types:

- **Spending:** "How much did I spend in October?", "How much did I spend on food last month?"
- **Income and savings:** "What was my income last month?", "What is my savings rate?", "How much did I save in 2026?"
- **Categories:** "Which category do I spend the most on?", "Show my spending breakdown"
- **Comparison:** "Compare my spending with the previous month", "Did my food spending go up?"
- **Biggest items:** "Show my 5 biggest expenses", "What was my largest purchase in September?"
- **Averages and counts:** "What is my average daily spending?", "How many transactions do I have?", "How much was refunded?"
- **Patterns:** "Show my monthly trend", "Which weekday do I spend the most on?"
- **Unusual transactions:** "Are there any unusual transactions?"
- **Forecast:** "What will I spend next month?"
- **Investing:** "How much can I invest each month?" (I can show what you could set aside, but I can't recommend stocks or other securities.)
- **Explanations:** "How is the savings rate calculated?", "What does unusual mean?"

If you don't name a time, I use your **latest complete month** (your whole history for biggest expenses, trends, forecasts,
unusual transactions, counts, refunds and weekdays). Time words I understand: *last month, this month, last 3 months, this year, last year,
October, October 2026, 2025, overall*."""


@dataclass
class Answer:
    text: str
    intent: str = "unknown"
    table: pd.DataFrame | None = None
    chart: object | None = None
    ok: bool = True


@dataclass
class Period:
    label: str
    start: pd.Timestamp
    end: pd.Timestamp                 # inclusive
    kind: str                         # month | range | year | all
    month: pd.Timestamp | None = None
    defaulted: bool = False


@dataclass
class Ctx:
    df: pd.DataFrame
    q: str
    cats: list
    period: Period | None
    ref: pd.Timestamp


# ----------------------------------------------------------------------------- vocabulary
MONTH_NUMBERS = {"january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7, "august": 8,
                 "september": 9, "october": 10, "november": 11, "december": 12, "jan": 1, "feb": 2, "mar": 3,
                 "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12}
NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
                "ten": 10, "eleven": 11, "twelve": 12}
CATEGORY_WORDS = {
    "Food": ["food", "eating", "eat", "restaurant", "restaurants", "dining", "groceries", "grocery", "swiggy",
             "zomato", "meals", "lunch", "dinner", "snacks"],
    "Travel": ["travel", "transport", "transportation", "cab", "cabs", "taxi", "uber", "ola", "commute", "fuel",
               "petrol", "flight", "flights", "trip", "trips"],
    "Shopping": ["shopping", "shop", "clothes", "clothing", "amazon", "flipkart", "myntra", "purchases"],
    "Bills": ["bills", "bill", "rent", "electricity", "utilities", "recharge", "internet", "broadband"],
    "Education": ["education", "course", "courses", "books", "tuition", "study", "learning"],
    "Entertainment": ["entertainment", "movie", "movies", "netflix", "spotify", "subscriptions", "games", "gaming"],
    "Healthcare": ["healthcare", "health", "medical", "medicine", "medicines", "doctor", "pharmacy", "hospital"],
    "Other": ["misc", "miscellaneous", "uncategorised", "uncategorized", "other category", "other expenses",
              "other spending"],
}
INCOME_WORDS = {"Salary": ["salary"], "Freelance": ["freelance", "freelancing"]}

DEFINITIONS = {
    "savings rate": "**Savings rate** = net savings ÷ income × 100. Net savings = income − net expenses. "
                    "If there is no income in the period, the rate is undefined and shown as N/A.",
    "net expense": "**Net expense** = expenses − refunds. A refund reduces spending in the same category and month; "
                   "it is never counted as income.",
    "net savings": "**Net savings** = income − net expenses (expenses minus refunds).",
    "refund": "A **refund** is stored as a positive amount with type 'refund'. It reduces the net expense of its "
              "category, and is never treated as income.",
    "isolation forest": "**Isolation Forest** is a second way to flag unusual transactions. It builds many random "
                        "trees; points that are easy to isolate (short paths) are flagged. The share it flags is a "
                        "setting (contamination) we choose, not something it discovers.",
    "iqr": "**IQR method:** for each category, Q1 and Q3 are the 25th and 75th percentiles and IQR = Q3 − Q1. A "
           "transaction above Q3 + 1.5 × IQR is flagged as unusual. Fixed repeating charges such as rent are not flagged.",
    "unusual": "**Unusual** means a transaction is much larger than similar ones in its category. It is a prompt to "
               "take a second look, not a verdict: it does not mean wrong or fraudulent, because intent cannot be "
               "known from an amount.",
    "forecast": "The **forecast** estimates next month's net expense from your complete months only (a partial month "
                "is excluded). With fewer than 3 months there is no forecast; with 3 to 11 a simple baseline is used; "
                "with 12+ Ridge and Random Forest are compared with baselines on past months, and the lowest-error "
                "method is used. The range is the method's average past error, not a statistical confidence interval.",
    "mae": "**MAE** (mean absolute error) is the average size of a forecast miss in rupees. A **baseline** is a simple "
           "rule such as 'same as last month' that every model has to beat to be worth using.",
    "partial month": "A **partial month** is a latest month whose data ends before the month's last day. It is "
                     "excluded from forecasts and from 'latest complete month' because half a month looks like a "
                     "spending drop.",
}
DEFINITION_TERMS = [("savings rate", r"saving'?s? rate"), ("net savings", r"net savings?"), ("net expense", r"net expenses?"),
                    ("isolation forest", r"isolation forest"), ("iqr", r"\biqr\b"), ("unusual", r"unusual|anomal\w+|outlier"),
                    ("forecast", r"forecast\w*|predict\w*"), ("mae", r"\bmae\b|\brmse\b|baseline"),
                    ("partial month", r"partial month"), ("refund", r"refunds?")]


# ----------------------------------------------------------------------------- parsing helpers
def _normalise(text):
    text = str(text or "").lower().replace("₹", " ")
    text = re.sub(r"[^\w\s\-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _has(pattern, q):
    return re.search(pattern, q) is not None


def find_categories(q):
    found = []
    for cat, words in CATEGORY_WORDS.items():
        if any(_has(rf"\b{re.escape(w)}\b", q) for w in words):
            found.append(cat)
    return found


def _extract_n(q, default=5, cap=20):
    word = "|".join(NUMBER_WORDS)
    m = (re.search(rf"\b(?:top|largest|biggest|highest|costliest|first)\s+(\d+|{word})\b", q)
         or re.search(rf"\b(\d+|{word})\s+(?:biggest|largest|highest|top|costliest)\b", q))
    if not m:
        return default
    raw = m.group(1)
    n = int(raw) if raw.isdigit() else NUMBER_WORDS[raw]
    return max(1, min(cap, n))


def _month_end(ts):
    return ts + pd.offsets.MonthEnd(0)


def _month_period(ts, suffix=""):
    ts = pd.Timestamp(ts).to_period("M").to_timestamp()
    return Period(month_label(ts) + suffix, ts, _month_end(ts), "month", month=ts)


def resolve_period(q, df, ref):
    """Return the time period named in the question, or None when none is named."""
    months = sorted(pd.to_datetime(df["date"]).dt.to_period("M").dt.to_timestamp().unique())
    word = "|".join(NUMBER_WORDS)

    m = re.search(rf"\b(?:last|past|previous)\s+(\d+|{word})\s+months?\b", q)
    if m:
        n = max(1, int(m.group(1)) if m.group(1).isdigit() else NUMBER_WORDS[m.group(1)])
        start = ref - pd.DateOffset(months=n - 1)
        return Period(f"the last {n} month{'s' if n > 1 else ''} ({month_label(start)} to {month_label(ref)})",
                      start, _month_end(ref), "range")
    if _has(r"\b(?:last|previous|prior|preceding)\s+month\b", q):
        return _month_period(ref - pd.DateOffset(months=1))
    if _has(r"\b(?:this|current)\s+month\b", q):
        return _month_period(ref)
    if _has(r"\bthis\s+year\b", q):
        return Period(f"{ref.year} so far (through {month_label(ref)})", pd.Timestamp(ref.year, 1, 1), _month_end(ref), "year")
    if _has(r"\blast\s+year\b", q):
        y = ref.year - 1
        return Period(str(y), pd.Timestamp(y, 1, 1), pd.Timestamp(y, 12, 31), "year")

    names = [n for n in MONTH_NUMBERS if n != "may"]
    pattern = rf"\b({'|'.join(names)})\b(?:\s+(20\d\d))?"
    m = re.search(pattern, q)
    may = re.search(r"\b(?:in|for|during|of|on|since|from|and)\s+may\b(?:\s+(20\d\d))?|\bmay\s+(20\d\d)\b", q)
    if m or may:
        if may and not m:
            number, year = 5, (may.group(1) or may.group(2))
        else:
            number, year = MONTH_NUMBERS[m.group(1)], m.group(2)
        if year:
            y = int(year)
        else:
            years = [t.year for t in months if t.month == number]
            y = max(years) if years else ref.year
        return _month_period(pd.Timestamp(y, number, 1))

    m = re.search(r"\b(20\d\d)\b", q)
    if m:
        y = int(m.group(1))
        return Period(str(y), pd.Timestamp(y, 1, 1), pd.Timestamp(y, 12, 31), "year")

    if _has(r"\b(overall|all time|all-time|ever|in total|altogether|so far|entire|whole|till date|to date|history)\b", q):
        return _all_period(df)
    return None


def _all_period(df):
    start, end = df["date"].min().normalize(), df["date"].max().normalize()
    return Period(f"all your data ({start:%d %b %Y} to {end:%d %b %Y})", start, end, "all")


def _default_month(ctx):
    return Period(f"{month_label(ctx.ref)} (latest complete month)", ctx.ref, _month_end(ctx.ref), "month",
                  month=ctx.ref, defaulted=True)


def _period(ctx, default="month"):
    if ctx.period is not None:
        return ctx.period
    return _all_period(ctx.df) if default == "all" else _default_month(ctx)


def _scope(ctx, period):
    return filter_transactions(ctx.df, period.start, period.end)


def _no_data(ctx, period, intent):
    lo, hi = ctx.df["date"].min(), ctx.df["date"].max()
    return Answer(f"I couldn't find any transactions for **{period.label}**. Your data covers "
                  f"{lo:%d %b %Y} to {hi:%d %b %Y}.", intent=intent, ok=False)


# ----------------------------------------------------------------------------- intent detection
def detect_intent(q, cats):
    if _has(r"^(hi|hello|hey|namaste|hola)\b", q) or _has(r"\b(help|what can you|what can i ask|capabilities|examples?)\b", q):
        return "help"
    term = next((key for key, pat in DEFINITION_TERMS if _has(pat, q)), None)
    if term and (_has(r"\b(explain|define|definition|meaning|mean|calculated|calculate|works?|how is|how are|how does|how do)\b", q)
                 or _has(r"\bwhat (is|are) (a |an |the )?(" + "|".join(p for _, p in DEFINITION_TERMS) + r")\b", q)) \
            and not _has(r"\bhow (much|many)\b", q):
        return "definition"
    if _has(r"\b(invest\w*|stocks?|shares?|mutual funds?|sip|nifty|sensex|equity|equities|portfolio|trading|demat)\b", q):
        return "invest"
    if _has(r"\b(forecast\w*|predict\w*|projection|next month|expect|going to spend|will i spend)\b", q):
        return "forecast"
    if _has(r"\b(unusual|anomal\w+|outliers?|suspicious|fraud\w*|odd|strange|weird|flagged|irregular|needs? review)\b", q):
        return "unusual"
    if _has(r"\b(average|avg|per day|daily|per month|monthly average|a day|each day)\b", q) \
            and not _has(r"\b(trend|over time|month by month|history)\b", q):
        return "average"
    if _has(r"\b(trend|over time|month by month|each month|history|monthly (spending|expenses|breakdown))\b", q):
        return "trend"
    if _has(r"\b(weekday|weekdays|weekend|day of (the )?week|which day)\b", q):
        return "weekday"
    if _has(r"\b(compare|compared|comparison|versus|vs|than|change|changed|increase\w*|decrease\w*|higher|lower|rose|fell|"
            r"up|down|grow\w*|drop\w*)\b", q):
        return "compare"
    if (_has(r"categor", q) and _has(r"\b(most|biggest|highest|top|largest)\b", q)) \
            or _has(r"\bspend(ing)? (the )?most\b|\bmost (money )?on\b|where (does|did|is) (my )?money (go|went)", q):
        return "top_category"
    if _has(r"\b(largest|biggest|highest|top|costliest|most expensive)\b", q) \
            and _has(r"\b(expenses?|transactions?|purchases?|payments?|buys?|spend\w*)\b", q):
        return "top_transactions"
    if _has(r"\b(breakdown|break down|split|by category|categories|distribution|share)\b", q):
        return "breakdown"
    if _has(r"\bsaving'?s? rate\b|\brate of saving\b", q):
        return "savings_rate"
    if _has(r"\b(save|saved|saving|savings)\b", q):
        return "savings"
    if _has(r"\b(income|earn|earned|earning|earnings|salary|freelance|received|credited)\b", q):
        return "income"
    if _has(r"\b(how many|number of|count of)\b.*\b(transactions?|purchases|payments|entries)\b|\btransactions? (count|number)\b", q):
        return "count"
    if _has(r"\brefund(s|ed)?\b|\bmoney back\b", q):
        return "refund"
    if _has(r"\b(average|avg|per day|daily|per month|a day|each day)\b", q):
        return "average"
    if cats or _has(r"\b(spend|spent|spending|expenses?|cost|costs|paid|pay)\b", q):
        return "spend"
    return "unknown"


# ----------------------------------------------------------------------------- answer builders
def _spend_table(breakdown, limit=6):
    t = breakdown.head(limit).copy()
    return pd.DataFrame({"Category": t["category"], "Net expense": t["net_expense"].map(format_inr),
                         "Share": t["pct"].map(format_pct)})


def _answer_help(ctx):
    return Answer(HELP_TEXT, intent="help")


def _answer_definition(ctx):
    for key, pat in DEFINITION_TERMS:
        if _has(pat, ctx.q):
            return Answer(DEFINITIONS[key], intent="definition")
    return Answer(HELP_TEXT, intent="help")


def _answer_spend(ctx):
    p = _period(ctx)
    scope = _scope(ctx, p)
    if scope.empty:
        return _no_data(ctx, p, "spend")
    breakdown = category_breakdown(scope)
    if ctx.cats:
        rows = []
        for cat in ctx.cats:
            row = breakdown[breakdown["category"] == cat]
            amount = float(row["net_expense"].iloc[0]) if not row.empty else 0.0
            share = float(row["pct"].iloc[0]) if not row.empty else 0.0
            n = int(((scope["category"] == cat) & (scope["type"] == "expense")).sum())
            rows.append((cat, amount, share, n))
        lines = [f"**{c}** in {p.label}: {format_inr(a)} net ({format_pct(s)} of your spending, {n} transaction{'s' if n != 1 else ''})."
                 if a > 0 else f"You had no net spending on **{c}** in {p.label}." for c, a, s, n in rows]
        table = pd.DataFrame({"Category": [r[0] for r in rows], "Net expense": [format_inr(r[1]) for r in rows],
                              "Share of spending": [format_pct(r[2]) for r in rows], "Transactions": [r[3] for r in rows]})
        return Answer("\n\n".join(lines), intent="spend", table=table)
    k = calculate_kpis(scope)
    text = (f"Your net spending in **{p.label}** was **{format_inr(k['net_expense'])}** "
            f"({format_inr(k['total_expense'])} of expenses minus {format_inr(k['total_refunds'])} of refunds).")
    if not breakdown.empty:
        top = breakdown.iloc[0]
        text += f" The biggest category was {top['category']} at {format_inr(top['net_expense'])} ({format_pct(top['pct'])})."
    return Answer(text, intent="spend", table=_spend_table(breakdown), chart=charts.category_donut_chart(breakdown))


def _answer_savings(ctx):
    p = _period(ctx)
    scope = _scope(ctx, p)
    if scope.empty:
        return _no_data(ctx, p, "savings")
    k = calculate_kpis(scope)
    table = pd.DataFrame({"Measure": ["Income", "Net expenses", "Net savings", "Savings rate"],
                          "Value": [format_inr(k["total_income"]), format_inr(k["net_expense"]), format_inr(k["net_savings"]),
                                    format_pct(k["savings_rate"]) if k["savings_rate"] is not None else "N/A"]})
    if k["savings_rate"] is None:
        text = (f"In **{p.label}** you recorded no income, so the savings rate can't be calculated (N/A). "
                f"Net expenses were {format_inr(k['net_expense'])}.")
    elif k["net_savings"] >= 0:
        text = (f"In **{p.label}** you earned {format_inr(k['total_income'])} and spent {format_inr(k['net_expense'])} net, "
                f"so net savings were **{format_inr(k['net_savings'])}**: a savings rate of **{format_pct(k['savings_rate'])}**.")
    else:
        text = (f"In **{p.label}** you spent {format_inr(k['net_expense'])} net against income of {format_inr(k['total_income'])}, "
                f"a shortfall of **{format_inr(-k['net_savings'])}** (savings rate {format_pct(k['savings_rate'])}).")
    return Answer(text, intent="savings", table=table)


def _answer_income(ctx):
    p = _period(ctx)
    scope = _scope(ctx, p)
    if scope.empty:
        return _no_data(ctx, p, "income")
    income = scope[scope["type"] == "income"]
    total = float(income["amount"].sum())
    if total == 0:
        return Answer(f"No income was recorded in **{p.label}**.", intent="income")
    by_cat = income.groupby("category")["amount"].sum().sort_values(ascending=False)
    table = pd.DataFrame({"Source": by_cat.index, "Amount": by_cat.map(format_inr).values})
    return Answer(f"Your income in **{p.label}** was **{format_inr(total)}**.", intent="income", table=table)


def _answer_compare(ctx):
    pair_with_previous = _has(r"\b(?:with|to|than|vs|versus|against)\s+(?:the\s+)?(?:last|previous|prior|preceding)\s+month\b", ctx.q)
    explicit = ctx.period is not None and ctx.period.kind == "month" and not pair_with_previous
    month = ctx.period.month if explicit else ctx.ref
    prev = month - pd.DateOffset(months=1)
    if explicit or pair_with_previous:
        note = ""
    elif ctx.period is None:
        note = f" (I compare month on month, so I used {month_label(month)}, your latest complete month.)"
    else:
        note = f" (Comparisons are month on month, so I used {month_label(month)}.)"
    cmp_total = compare_with_previous_month(ctx.df, month, "net_expense")
    if cmp_total["current"] is None:
        return _no_data(ctx, _month_period(month), "compare")
    if cmp_total["previous"] is None:
        return Answer(f"I can't compare: there is no data for {month_label(prev)}, the month before {month_label(month)}.",
                      intent="compare", ok=False)

    def arrow(pct):
        if pct is None:
            return "no percentage (previous value was zero)"
        if abs(pct) < 0.05:
            return "unchanged"
        return f"{'up' if pct >= 0 else 'down'} {format_pct(abs(pct))}"

    table_all = category_change_table(ctx.df, month)
    table_all = table_all[(table_all["current"] > 0) | (table_all["previous"].fillna(0) > 0)]
    if ctx.cats:
        lines = []
        for cat in ctx.cats:
            row = table_all[table_all["category"] == cat]
            if row.empty:
                lines.append(f"No net spending on **{cat}** in either {month_label(month)} or {month_label(prev)}.")
                continue
            r = row.iloc[0]
            lines.append(f"**{cat}**: {format_inr(r['current'])} in {month_label(month)} vs {format_inr(r['previous'])} "
                         f"in {month_label(prev)} ({arrow(r['change_pct'])}).")
        shown = table_all[table_all["category"].isin(ctx.cats)]
        return Answer("\n\n".join(lines) + note, intent="compare", table=_change_table(shown))

    lines = [f"**Net expenses:** {format_inr(cmp_total['current'])} in {month_label(month)} vs {format_inr(cmp_total['previous'])} "
             f"in {month_label(prev)} ({arrow(cmp_total['change_pct'])})."]
    for metric, name in (("income", "Income"), ("savings", "Net savings")):
        c = compare_with_previous_month(ctx.df, month, metric)
        if c["current"] is not None and c["previous"] is not None:
            lines.append(f"**{name}:** {format_inr(c['current'])} vs {format_inr(c['previous'])} ({arrow(c['change_pct'])}).")
    rate = compare_with_previous_month(ctx.df, month, "savings_rate")
    if rate["current"] is not None and rate["previous"] is not None:
        lines.append(f"**Savings rate:** {format_pct(rate['current'])} vs {format_pct(rate['previous'])} "
                     f"({'up' if rate['change'] >= 0 else 'down'} {abs(rate['change']):.1f} percentage points).")
    movers = table_all.dropna(subset=["change"])
    if not movers.empty:
        up, down = movers.sort_values("change").iloc[-1], movers.sort_values("change").iloc[0]
        if up["change"] > 0:
            lines.append(f"Biggest rise: **{up['category']}** (+{format_inr(up['change'])}).")
        if down["change"] < 0:
            lines.append(f"Biggest fall: **{down['category']}** (−{format_inr(-down['change'])}).")
    return Answer("\n\n".join(lines) + note, intent="compare", table=_change_table(movers))


def _change_table(t):
    t = t.copy()
    t["_abs"] = t["change"].abs()
    t = t.sort_values("_abs", ascending=False).head(8)
    return pd.DataFrame({"Category": t["category"], "This month": t["current"].map(format_inr),
                         "Previous month": t["previous"].map(lambda v: "N/A" if pd.isna(v) else format_inr(v)),
                         "Change": t["change"].map(lambda v: "N/A" if pd.isna(v) else format_inr(v)),
                         "Change %": t["change_pct"].map(lambda v: "N/A" if pd.isna(v) else format_pct(v, signed=True))})


def _answer_top_category(ctx, intent="top_category"):
    p = _period(ctx)
    scope = _scope(ctx, p)
    b = category_breakdown(scope) if not scope.empty else scope
    if b.empty:
        return _no_data(ctx, p, intent)
    top = b.iloc[0]
    if intent == "breakdown":
        text = (f"Here is how your net spending in **{p.label}** splits across categories. "
                f"**{top['category']}** is the largest at {format_inr(top['net_expense'])} ({format_pct(top['pct'])}).")
    else:
        text = (f"In **{p.label}** you spent the most on **{top['category']}**: {format_inr(top['net_expense'])}, "
                f"{format_pct(top['pct'])} of your net spending.")
        if len(b) > 1:
            second = b.iloc[1]
            text += f" Next is {second['category']} at {format_inr(second['net_expense'])} ({format_pct(second['pct'])})."
    return Answer(text, intent=intent, table=_spend_table(b, 8), chart=charts.category_donut_chart(b))


def _answer_breakdown(ctx):
    return _answer_top_category(ctx, "breakdown")


def _answer_top_transactions(ctx):
    p = _period(ctx, "all")
    scope = _scope(ctx, p)
    if ctx.cats:
        scope = scope[scope["category"].isin(ctx.cats)]
    top = top_transactions(scope, _extract_n(ctx.q))
    if top.empty:
        return _no_data(ctx, p, "top_transactions")
    first = top.iloc[0]
    where = f" in {', '.join(ctx.cats)}" if ctx.cats else ""
    text = (f"Your largest expense{where} in **{p.label}** was **{format_inr(first['amount'])}** "
            f"({first['description']}, {first['date']:%d %b %Y}). Here are the top {len(top)}.")
    table = pd.DataFrame({"Date": top["date"].dt.strftime("%Y-%m-%d"), "Description": top["description"],
                          "Category": top["category"], "Amount": top["amount"].map(format_inr)})
    return Answer(text, intent="top_transactions", table=table, chart=charts.top_transactions_chart(top))


def _answer_average(ctx):
    monthly = _has(r"\b(per month|monthly)\b", ctx.q) and not _has(r"\b(per day|daily|a day|each day)\b", ctx.q)
    if monthly and ctx.period is None:                  # a monthly average over one month is meaningless
        start = ctx.df["date"].min().normalize()
        p = Period(f"all your complete months ({month_label(start)} to {month_label(ctx.ref)})", start, _month_end(ctx.ref), "range")
    else:
        p = _period(ctx)
    scope = _scope(ctx, p)
    if scope.empty:
        return _no_data(ctx, p, "average")
    days = (p.end.normalize() - p.start.normalize()).days + 1
    if p.kind == "all" or p.end > ctx.df["date"].max():
        days = (min(p.end, ctx.df["date"].max()).normalize() - max(p.start, ctx.df["date"].min()).normalize()).days + 1
    if monthly:
        avg = average_monthly_expense(scope)
        n = scope["month"].nunique() if "month" in scope else 1
        return Answer(f"Your average net spending is **{format_inr(avg)} per month** across {n} month{'s' if n != 1 else ''} "
                      f"in {p.label}.", intent="average")
    avg = average_daily_expense(ctx.df, max(p.start, ctx.df["date"].min()), min(p.end, ctx.df["date"].max()))
    return Answer(f"Your average net spending is **{format_inr(avg)} per day** in {p.label}. That is net expense divided by "
                  f"all {days} calendar days, not just the days that have transactions.", intent="average")


def _answer_count(ctx):
    p = _period(ctx, "all")
    scope = _scope(ctx, p)
    if scope.empty:
        return _no_data(ctx, p, "count")
    counts = scope["type"].value_counts()
    table = pd.DataFrame({"Type": counts.index, "Transactions": counts.values})
    return Answer(f"You have **{len(scope):,} transactions** in {p.label}.", intent="count", table=table)


def _answer_refund(ctx):
    p = _period(ctx, "all")
    scope = _scope(ctx, p)
    if scope.empty:
        return _no_data(ctx, p, "refund")
    ref = scope[scope["type"] == "refund"]
    if ref.empty:
        return Answer(f"There were no refunds in **{p.label}**.", intent="refund")
    top = ref.sort_values("amount", ascending=False).head(5)
    table = pd.DataFrame({"Date": top["date"].dt.strftime("%Y-%m-%d"), "Description": top["description"],
                          "Category": top["category"], "Amount": top["amount"].map(format_inr)})
    return Answer(f"**{len(ref)} refund{'s' if len(ref) != 1 else ''}** worth **{format_inr(ref['amount'].sum())}** in "
                  f"{p.label}. Refunds reduce spending in their category; they are not counted as income.",
                  intent="refund", table=table)


def _answer_trend(ctx):
    if ctx.period is not None:
        p, scope = ctx.period, _scope(ctx, ctx.period)
    else:
        p = Period("your latest 12 complete months", ctx.ref - pd.DateOffset(months=11), _month_end(ctx.ref), "range")
        scope = filter_transactions(ctx.df, p.start, p.end)
    s = monthly_summary(scope)
    if s.empty:
        return _no_data(ctx, p, "trend")
    hi, lo = s.loc[s["net_expense"].idxmax()], s.loc[s["net_expense"].idxmin()]
    text = (f"Over **{len(s)} month{'s' if len(s) != 1 else ''}** ({month_label(s['month'].iloc[0])} to {month_label(s['month'].iloc[-1])}) "
            f"your highest net spending was {format_inr(hi['net_expense'])} in {month_label(hi['month'])} and your lowest was "
            f"{format_inr(lo['net_expense'])} in {month_label(lo['month'])}.")
    table = pd.DataFrame({"Month": s["month"].map(month_label), "Income": s["income"].map(format_inr),
                          "Net expense": s["net_expense"].map(format_inr), "Net savings": s["savings"].map(format_inr)})
    return Answer(text, intent="trend", table=table, chart=charts.monthly_trend_chart(s))


def _answer_weekday(ctx):
    p = _period(ctx, "all")
    scope = _scope(ctx, p)
    exp = scope[scope["type"] == "expense"]
    if not exp.empty:                                   # fixed repeating charges would inflate one weekday
        scope = scope.drop(exp.index[recurring_mask(exp)])
    w = weekday_spending(scope)
    if scope.empty or w["total"].sum() == 0:
        return _no_data(ctx, p, "weekday")
    top = w.loc[w["total"].idxmax()]
    avg_top = w.loc[w["average"].idxmax()]
    text = (f"In {p.label}, **{top['weekday']}** has the highest total spending ({format_inr(top['total'])}). "
            f"The largest average transaction is on {avg_top['weekday']} ({format_inr(avg_top['average'])}). "
            "Fixed repeating charges such as rent and subscriptions are left out, so one day of the month does not distort this.")
    return Answer(text, intent="weekday", chart=charts.weekday_chart(w),
                  table=pd.DataFrame({"Weekday": w["weekday"], "Total": w["total"].map(format_inr), "Transactions": w["count"]}))


def _answer_forecast(ctx):
    fc = forecast_next_month(monthly_expense_series(ctx.df))
    if fc["predicted"] is None:
        return Answer("I can't give a reliable forecast yet. " + fc["message"], intent="forecast", ok=False)
    text = (f"My estimate for **{month_label(fc['next_month'])}** is about **{format_inr(fc['predicted'])}** "
            f"(method: {fc['method'].replace('_', ' ')}).")
    if fc["low"] is not None:
        text += f" A rough range is {format_inr(fc['low'])} to {format_inr(fc['high'])}, based on the method's average past error."
    text += " This is an estimate, not a guarantee."
    extra = [w for w in fc["warnings"] if "confidence interval" not in w][:2]
    if extra:
        text += "\n\n" + "\n\n".join(f"⚠️ {w}" for w in extra)
    table = None
    if fc["evaluation"] is not None:
        t = fc["evaluation"]["table"]
        table = pd.DataFrame({"Model": t["model"].str.replace("_", " "), "MAE": t["mae"].map(format_inr),
                              "RMSE": t["rmse"].map(format_inr)})
    return Answer(text, intent="forecast", table=table)


def _answer_unusual(ctx):
    p = _period(ctx, "all")
    scope = _scope(ctx, p)
    if scope.empty:
        return _no_data(ctx, p, "unusual")
    flags = detect_iqr(scope)
    disclaimer = ("\n\n*Unusual means different from similar transactions in the same category. It is worth a second "
                  "look, not a conclusion that anything is wrong.*")
    if flags.empty:
        return Answer(f"I didn't find any unusual expenses in **{p.label}** (per-category IQR check; fixed repeating "
                      f"charges like rent are not flagged)." + disclaimer, intent="unusual")
    n_exp = int((scope["type"] == "expense").sum())
    top = flags.head(8)
    text = (f"I flagged **{len(flags)} unusual expense{'s' if len(flags) != 1 else ''}** in {p.label} "
            f"({format_pct(len(flags) / n_exp * 100 if n_exp else 0)} of expense transactions), using the per-category IQR rule. "
            f"The largest is {format_inr(top.iloc[0]['amount'])} ({top.iloc[0]['description']}, {top.iloc[0]['date']:%d %b %Y}).")
    table = pd.DataFrame({"Date": top["date"].dt.strftime("%Y-%m-%d"), "Description": top["description"],
                          "Category": top["category"], "Amount": top["amount"].map(format_inr), "Why": top["reason"]})
    return Answer(text + disclaimer, intent="unusual", table=table)


def _answer_invest(ctx):
    asks_for_picks = _has(r"\b(which|what|best|top|recommend\w*|suggest\w*|should i (buy|invest in|pick)|tips?|pick)\b", ctx.q) \
        and _has(r"\b(stocks?|shares?|funds?|mutual funds?|buy|equity|equities)\b", ctx.q)
    res = investable_amount(ctx.df)
    lead = ("I can't recommend or rank specific stocks or other securities, and nobody should rely on an app's trend chart to pick "
            "them. ") if asks_for_picks else ""
    pointer = (" You can explore how markets have moved, read about the main options and try what-if scenarios on the "
               "**Invest Explorer** page. That page is educational, not investment advice.")
    if res["status"] == "not_enough_data":
        return Answer(lead + res["message"] + pointer, intent="invest", ok=not asks_for_picks)
    table = pd.DataFrame({"Measure": ["Average monthly savings", "Lowest month", "Average monthly spending",
                                      f"Emergency fund target ({res['emergency_months']} months)", "Estimated savings so far"],
                          "Value": [format_inr(res["avg_savings"]), format_inr(res["lowest_savings"]), format_inr(res["avg_expense"]),
                                    format_inr(res["emergency_target"]), format_inr(res["saved_so_far"])]})
    return Answer(f"{lead}Based on your last {res['months_used']} complete months: {res['message']}{pointer}",
                  intent="invest", table=table)


HANDLERS = {"invest": _answer_invest, "help": _answer_help, "definition": _answer_definition, "spend": _answer_spend,
            "savings": _answer_savings, "savings_rate": _answer_savings, "income": _answer_income,
            "compare": _answer_compare, "top_category": _answer_top_category, "breakdown": _answer_breakdown,
            "top_transactions": _answer_top_transactions, "average": _answer_average, "count": _answer_count,
            "refund": _answer_refund, "trend": _answer_trend, "weekday": _answer_weekday,
            "forecast": _answer_forecast, "unusual": _answer_unusual}


def ask(question, df):
    """Answer one question about `df` (the logged-in user's clean transactions). Never raises for bad input."""
    q = _normalise(question)
    if not q:
        return Answer("Type or speak a question, for example: *How much did I spend last month?*", intent="empty", ok=False)
    if _has(r"^(hi|hello|hey|namaste|hola)\b", q) or _has(r"\b(help|what can you|what can i ask|capabilities|examples?)\b", q):
        return Answer(HELP_TEXT, intent="help")
    if df is None or df.empty:
        return Answer("You have no transactions loaded yet. Add or upload some on the Transactions page, then ask again.",
                      intent="no_data", ok=False)
    ctx = Ctx(df=df, q=q, cats=find_categories(q), period=None, ref=latest_complete_month(df))
    ctx.period = resolve_period(q, df, ctx.ref)
    intent = detect_intent(q, ctx.cats)
    if intent == "unknown":
        return Answer("Sorry, I can't answer that. I only understand questions about your spending, income, savings, "
                      "categories, comparisons, biggest expenses, trends, unusual transactions and the forecast. "
                      "Try one of the examples, or type **help** to see everything I can do.", intent="unknown", ok=False)
    return HANDLERS[intent](ctx)
