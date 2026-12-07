"""Streamlit presentation helpers: theme, cards, empty states, sidebar filters. No business logic."""
import html
import time

import pandas as pd
import streamlit as st

from src import config as C
from src.analytics import filter_transactions
from src.auth import authenticate, load_users
from src.data_store import get_data, reset_to_demo
from src.formatting import format_inr, format_pct, month_label

_CSS = f"""
<style>
  :root {{
    --ink: {C.COLOR_BG}; --panel: {C.COLOR_PANEL}; --raised: {C.COLOR_RAISED}; --text: {C.COLOR_TEXT};
    --muted: {C.COLOR_MUTED}; --saffron: {C.COLOR_PRIMARY}; --jade: {C.COLOR_TEAL}; --coral: {C.COLOR_ROSE};
    --lilac: {C.COLOR_LILAC}; --sky: {C.COLOR_SKY}; --line: rgba(242,239,230,.09);
    --font: "Segoe UI Variable Text", "Segoe UI", "SF Pro Text", Inter, system-ui, sans-serif;
  }}
  html, body, .stApp, [data-testid="stMarkdownContainer"], label, input, textarea, button,
  [data-baseweb="tab"], [data-testid="stSidebar"] {{ font-family: var(--font); }}
  .stApp {{ background: var(--ink); }}
  [data-testid="stHeader"] {{ background: transparent; }}
  .stAppDeployButton, [data-testid="stDecoration"] {{ display: none; }}
  .block-container {{ padding-top: 2.2rem; max-width: 1220px; }}
  h2, h3 {{ letter-spacing: -0.01em; }}
  ::selection {{ background: {C.COLOR_PRIMARY}55; }}

  /* ---- sidebar ---- */
  [data-testid="stSidebar"] {{ background: #06151A; border-right: 1px solid var(--line); }}
  [data-testid="stSidebarNav"] a {{ border-radius: 8px; margin: 1px 0; }}
  [data-testid="stSidebarNav"] a:hover {{ background: rgba(246,162,30,.09); }}
  [data-testid="stSidebarNav"] a[aria-current="page"] {{ background: rgba(246,162,30,.16); }}
  [data-testid="stSidebarNav"] a[aria-current="page"] p {{ color: var(--saffron); font-weight: 600; }}
  /* the entry page is the file app.py, which Streamlit would label "app": show "Overview" instead */
  [data-testid="stSidebarNav"] li:first-child [data-testid="stSidebarNavLink"] p {{ font-size: 0; line-height: 0; }}
  [data-testid="stSidebarNav"] li:first-child [data-testid="stSidebarNavLink"] p::after {{ content: "Overview"; font-size: 14px; line-height: 1.6; }}
  [data-tag], [data-baseweb="tag"] {{ background-color: rgba(246,162,30,.16) !important; border: 1px solid rgba(246,162,30,.35);
      border-radius: 8px; }}
  [data-tag] span, [data-baseweb="tag"] span {{ color: #FFD9A0 !important; }}
  [data-tag] svg, [data-baseweb="tag"] svg {{ fill: #FFD9A0; }}

  /* ---- page header: the one bold element (banknote guilloche rings and a rupee watermark) ---- */
  .ss-hero {{ position: relative; overflow: hidden; margin-bottom: 1.3rem; padding: 1.5rem 1.8rem; border-radius: 16px;
      border: 1px solid rgba(246,162,30,.28);
      background:
        repeating-radial-gradient(circle at 94% 50%, transparent 0 9px, rgba(246,162,30,.07) 9px 10px),
        repeating-radial-gradient(circle at 6% 120%, transparent 0 9px, rgba(46,196,160,.06) 9px 10px),
        linear-gradient(115deg, #0E3B3C 0%, #0F2A31 55%, #0B2228 100%); }}
  .ss-hero h1 {{ margin: 0; padding: 0; font-size: 2rem; font-weight: 700; letter-spacing: -0.02em; color: var(--text); }}
  .ss-hero p {{ margin: .35rem 0 0 0; color: var(--muted); max-width: 46rem; }}
  .ss-hero .mark {{ position: absolute; right: 1.6rem; top: 50%; transform: translateY(-52%); font-size: 6.2rem; font-weight: 300;
      line-height: 1; color: rgba(246,162,30,.20); pointer-events: none; }}
  .ss-hero.lg {{ padding: 2.4rem 2.2rem; }}
  .ss-hero.lg h1 {{ font-size: 2.7rem; }}
  .ss-hero.lg .mark {{ font-size: 10rem; }}

  /* ---- panels ---- */
  .ss-card {{ --accent: var(--saffron); background: var(--panel); border: 1px solid var(--line); border-radius: 14px;
      padding: .95rem 1.1rem 1rem; height: 100%; min-height: 6.4rem; }}
  .ss-card.jade {{ --accent: var(--jade); }} .ss-card.coral {{ --accent: var(--coral); }}
  .ss-card.lilac {{ --accent: var(--lilac); }} .ss-card.sky {{ --accent: var(--sky); }}
  .ss-card .label {{ color: var(--muted); font-size: .86rem; display: flex; align-items: center; gap: .45rem; }}
  .ss-card .label::before {{ content: ""; width: .5rem; height: .5rem; border-radius: 50%; background: var(--accent); flex: none; }}
  .ss-card .value {{ font-size: 1.75rem; font-weight: 650; margin-top: .25rem; letter-spacing: -0.02em;
      font-variant-numeric: tabular-nums; }}
  [data-testid="stColumn"]:has(.ss-card) > [data-testid="stVerticalBlock"],
  [data-testid="stColumn"]:has(.ss-card) [data-testid="stElementContainer"]:has(.ss-card),
  [data-testid="stColumn"]:has(.ss-card) [data-testid="stElementContainer"]:has(.ss-card) [data-testid="stMarkdownContainer"],
  [data-testid="stMarkdown"]:has(.ss-card) {{ height: 100%; }}
  [data-testid="stMarkdown"]:has(.ss-card) > div {{ height: 100%; align-items: stretch; }}
  .ss-card.long .value {{ font-size: 1.3rem; margin-top: .45rem; }}
  .ss-card .delta {{ font-size: .82rem; margin-top: .25rem; color: var(--muted); }}
  .ss-card .good {{ color: var(--jade); }} .ss-card .bad {{ color: var(--coral); }}
  .ss-banner {{ border: 1px solid rgba(246,162,30,.28); background: rgba(246,162,30,.07); padding: .55rem .95rem;
      border-radius: 10px; margin-bottom: 1rem; font-size: .9rem; }}
  .ss-banner.user {{ border-color: rgba(46,196,160,.32); background: rgba(46,196,160,.08); }}
  .ss-empty {{ text-align: center; padding: 2.6rem 1rem; border: 1px dashed rgba(242,239,230,.2); border-radius: 14px;
      background: var(--panel); }}
  .ss-empty .icon {{ font-size: 2.2rem; }} .ss-empty .title {{ font-size: 1.15rem; font-weight: 600; margin-top: .4rem; }}
  .ss-empty .msg {{ color: var(--muted); margin-top: .3rem; }}
  .ss-insight {{ border-radius: 10px; padding: .85rem 1.05rem; margin-bottom: .7rem; background: var(--panel);
      border: 1px solid var(--line); border-left: 4px solid var(--lilac); }}
  .ss-insight.warning {{ border-left-color: var(--coral); }}
  .ss-insight.positive {{ border-left-color: var(--jade); }}
  .ss-insight .t {{ font-weight: 600; }} .ss-insight .m {{ color: #d3d9d4; margin-top: .15rem; }}
  .ss-note {{ color: var(--muted); font-size: .85rem; }}

  /* ---- controls ---- */
  .stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {{
      border-radius: 10px; border: 1px solid rgba(242,239,230,.18); background: transparent; transition: border-color .15s, color .15s; }}
  .stButton > button:hover, .stDownloadButton > button:hover {{ border-color: var(--saffron); color: var(--saffron); }}
  button[kind="primary"], button[data-testid="stBaseButton-primary"], button[data-testid="stBaseButton-primaryFormSubmit"] {{
      background: var(--saffron) !important; border-color: var(--saffron) !important; color: #081A1F !important; font-weight: 650; }}
  button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {{ filter: brightness(1.08); color: #081A1F !important; }}
  .stButton > button p {{ white-space: normal; line-height: 1.3; }}
  [data-baseweb="tab-list"] {{ gap: .25rem; border-bottom: 1px solid var(--line); }}
  [data-baseweb="tab"] {{ border-radius: 8px 8px 0 0; padding: .55rem .9rem; }}
  [data-baseweb="tab"][aria-selected="true"] p {{ color: var(--saffron); font-weight: 650; }}
  [data-baseweb="tab-highlight"] {{ background-color: var(--saffron); }}
  [data-testid="stDataFrame"], [data-testid="stPlotlyChart"] {{ border-radius: 12px; }}
  [data-testid="stDataFrame"] {{ border: 1px solid var(--line); }}
  [data-testid="stAlert"] {{ border-radius: 10px; }}
  [data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) {{ background: rgba(143,155,255,.11); }}
  [data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) * {{ color: #D5D9FF; }}
  [data-testid="stExpander"] {{ border: 1px solid var(--line); border-radius: 12px; background: rgba(15,42,49,.55); }}
  [data-testid="stChatMessage"] {{ background: var(--panel); border: 1px solid var(--line); border-radius: 14px; }}
  [data-testid="stChatInput"] {{ border-radius: 14px; }}
  [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] code {{ color: var(--saffron); background: rgba(246,162,30,.1); }}
  :focus-visible {{ outline: 2px solid var(--saffron); outline-offset: 2px; }}
  ::-webkit-scrollbar {{ width: 10px; height: 10px; }} ::-webkit-scrollbar-thumb {{ background: #1d4650; border-radius: 8px; }}

  @media (max-width: 700px) {{
    .ss-card .value {{ font-size: 1.35rem; }} .ss-hero h1 {{ font-size: 1.5rem; }} .ss-hero.lg h1 {{ font-size: 1.9rem; }}
    .ss-hero, .ss-hero.lg {{ padding: 1.2rem 1.1rem; }} .ss-hero .mark, .ss-hero.lg .mark {{ font-size: 4.5rem; right: .6rem; }}
    .ss-hero p {{ max-width: 80%; }}
  }}
</style>
"""


def current_user():
    return st.session_state.get("user")


def _render_login():
    page_header(C.PROJECT_NAME, "See where your money goes, and what it could do next. Log in to open your own dashboard.", large=True)
    remaining = st.session_state.get("locked_until", 0) - time.time()
    _, middle, _ = st.columns([1, 2, 1])
    with middle:
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Log in", type="primary")
        if submitted:
            if remaining > 0:
                st.error(f"Too many failed attempts. Try again in {int(remaining) + 1} seconds.")
            else:
                user = authenticate(username, password)
                if user:
                    st.session_state["user"] = user
                    st.session_state["failed_logins"] = 0
                    st.rerun()
                failed = st.session_state.get("failed_logins", 0) + 1
                st.session_state["failed_logins"] = failed
                if failed >= C.LOGIN_MAX_ATTEMPTS:
                    st.session_state["locked_until"] = time.time() + C.LOGIN_LOCK_SECONDS
                    st.session_state["failed_logins"] = 0
                st.error("Incorrect username or password.")
        if C.SHOW_DEMO_ACCOUNTS:
            with st.expander("Demo accounts (synthetic data)"):
                users = load_users()
                if users.empty:
                    st.write("No users found. Run `python scripts/generate_synthetic_data.py` first.")
                else:
                    st.write("Every demo password is the username followed by `@123`, for example `arjun@123`.")
                    st.dataframe(users[["username", "display_name", "profile"]], hide_index=True, width="stretch")


def _sidebar_user():
    user = current_user()
    st.sidebar.markdown(f"**{user['display_name']}**  \n`{user['username']}`")
    if st.sidebar.button("Log out", key="logout"):
        st.session_state.clear()               # also drops that user's data, filters and review marks
        st.rerun()


def setup_page(title, icon, require_auth=True):
    """First Streamlit call on every page. Shows the login form (and stops) when nobody is logged in."""
    st.set_page_config(page_title=f"{title} | {C.PROJECT_NAME}", page_icon=icon, layout="wide")
    st.markdown(_CSS, unsafe_allow_html=True)
    if require_auth and current_user() is None:
        _render_login()
        st.stop()
    if current_user() is not None:
        _sidebar_user()


def page_header(title, subtitle="", large=False):
    cls = "ss-hero lg" if large else "ss-hero"
    st.markdown(f'<div class="{cls}"><div class="mark">₹</div><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>',
                unsafe_allow_html=True)


def metric_card(label, value, delta=None, good_when_up=None, help_text=None, accent=None):
    """HTML metric card. `delta` is plain text; colour it with good_when_up (True/False/None).

    accent: None (saffron), 'jade', 'coral', 'lilac' or 'sky': the colour of the small dot before the label.
    """
    cls = ""
    if delta and good_when_up is not None:
        up = delta.strip().startswith("▲")
        cls = "good" if up == good_when_up else "bad"
    title = f' title="{html.escape(help_text)}"' if help_text else ""
    delta_html = f'<div class="delta {cls}">{html.escape(delta)}</div>' if delta else ""
    accent_cls = (f" {accent}" if accent in ("jade", "coral", "lilac", "sky") else "") + (" long" if len(str(value)) > 14 else "")
    st.markdown(f'<div class="ss-card{accent_cls}"{title}><div class="label">{html.escape(label)}</div>'
                f'<div class="value">{html.escape(str(value))}</div>{delta_html}</div>', unsafe_allow_html=True)


def empty_state(icon, title, message):
    st.markdown(f'<div class="ss-empty"><div class="icon">{icon}</div><div class="title">{html.escape(title)}</div>'
                f'<div class="msg">{html.escape(message)}</div></div>', unsafe_allow_html=True)


def insight_card(insight):
    st.markdown(f'<div class="ss-insight {insight.severity}"><div class="t">{html.escape(insight.title)}</div>'
                f'<div class="m">{html.escape(insight.message)}</div></div>', unsafe_allow_html=True)


def delta_text(change_pct=None, change=None, label="", points=False):
    """'▲ 12.3% vs Sep 2026' style text, or a hint when the comparison is impossible."""
    if points and change is not None:
        return f"{'▲' if change >= 0 else '▼'} {abs(change):.1f} pts {label}".strip()
    if change_pct is not None:
        return f"{'▲' if change_pct >= 0 else '▼'} {format_pct(abs(change_pct))} {label}".strip()
    return "No comparison available"


def source_banner():
    """Show whether synthetic demo data or the user's own data is loaded, with a reset button."""
    get_data()
    error = st.session_state.get("demo_error")
    if error:
        st.error(error)
    if st.session_state.get("is_demo"):
        name = html.escape((current_user() or {}).get("display_name", "this user"))
        st.markdown(f'<div class="ss-banner">Showing <b>{name}\'s synthetic demo data</b> (invented for this project; '
                    'not real transactions).</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="ss-banner user">Showing <b>your data</b>: '
                    f'{html.escape(str(st.session_state.get("source_name", "")))}. '
                    f'It stays in this browser session only.</div>', unsafe_allow_html=True)
    if not st.session_state.get("is_demo") and st.sidebar.button("Reset to my demo data", key="reset_demo"):
        reset_to_demo()
        st.rerun()


def sidebar_filters(df, with_budget=True):
    """Reusable sidebar block. Returns (filtered_df, settings dict)."""
    settings = {"start": None, "end": None, "categories": None, "types": None, "budget": None}
    st.sidebar.header("Filters")
    if df.empty:
        return df, settings
    dmin, dmax = df["date"].min().date(), df["date"].max().date()
    sig = f"{dmin}_{dmax}"
    picked = st.sidebar.date_input("Date range", value=(dmin, dmax), min_value=dmin, max_value=dmax,
                                   key=f"flt_dates_{sig}")
    if isinstance(picked, (tuple, list)):
        start = picked[0] if len(picked) >= 1 else dmin
        end = picked[1] if len(picked) == 2 else dmax          # only one date picked: open-ended
    else:
        start, end = picked, dmax
    cats = sorted(df["category"].dropna().unique())
    cat_key = f"flt_cats_{abs(hash(tuple(cats)))}"
    chosen_cats = st.sidebar.multiselect("Categories", cats, default=cats, key=cat_key)
    types = ["income", "expense", "refund"]
    chosen_types = st.sidebar.multiselect("Transaction types", types, default=types, key="flt_types")
    if with_budget:
        budget = st.sidebar.number_input("Monthly budget (₹, optional)", min_value=0, value=0, step=1000,
                                         key="flt_budget", help="Used for the budget line and budget insight. 0 = none.")
        settings["budget"] = float(budget) if budget else None
    settings.update(start=start, end=end, categories=chosen_cats, types=chosen_types)
    filtered = filter_transactions(df, start, end, chosen_cats, chosen_types)
    return filtered, settings


def embed_html(html_text, height=80):
    """Embed an HTML/JS snippet (our own trusted strings only) using st.iframe, or the older components API."""
    if hasattr(st, "iframe"):
        return st.iframe(html_text, height=max(int(height), 1))
    import streamlit.components.v1 as components
    return components.html(html_text, height=height)


def month_options(df):
    """Months present in df as (labels, timestamps), oldest first."""
    months = sorted(pd.to_datetime(df["date"]).dt.to_period("M").dt.to_timestamp().unique())
    return [month_label(m) for m in months], [pd.Timestamp(m) for m in months]


__all__ = ["setup_page", "page_header", "metric_card", "empty_state", "insight_card", "delta_text",
           "source_banner", "sidebar_filters", "month_options", "embed_html", "format_inr"]
