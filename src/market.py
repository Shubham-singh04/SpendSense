"""Market data for the Invest Explorer: live prices (when the internet works) with a clearly labelled synthetic
sample as the fallback, plus simple descriptive trend metrics. No Streamlit here.

Honesty rules:
  * Sample data is SYNTHETIC (random-walk, indexed to start at 100). It is never real market history.
  * Metrics describe the past (returns, volatility, drawdown, moving averages). They are not predictions
    and not recommendations.
  * Live data comes from Yahoo Finance through the unofficial `yfinance` package: it can be delayed, change
    format or stop working. Any failure falls back to the sample and says why.
"""
import hashlib
import re

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252
RETURN_WINDOWS = {"1M": 21, "3M": 63, "6M": 126, "1Y": 252}      # in trading days
MIN_LIVE_ROWS = 30
SYMBOL_RE = re.compile(r"^[A-Za-z0-9.^&=\-]{1,20}$")

# Widely tracked names shown so the trend tools can be explored. This is NOT a list of recommendations.
INSTRUMENTS = {
    "Nifty 50 (index)": "^NSEI",
    "Sensex (index)": "^BSESN",
    "Nifty Bank (index)": "^NSEBANK",
    "Reliance Industries": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "Infosys": "INFY.NS",
    "HDFC Bank": "HDFCBANK.NS",
    "ICICI Bank": "ICICIBANK.NS",
    "ITC": "ITC.NS",
}
SAMPLE_SYMBOLS = set(INSTRUMENTS.values())


class MarketDataError(RuntimeError):
    """Raised with a short, user-friendly reason when prices cannot be obtained."""


# ----------------------------------------------------------------------------- sample (synthetic) data
def sample_prices(symbol, end=None, n_days=1300):
    """Deterministic SYNTHETIC price series (geometric random walk), indexed to about 100 at the start."""
    h = int(hashlib.md5(str(symbol).upper().encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(h)
    mu = 0.06 + (h % 10) / 100                      # 6% to 15% assumed yearly drift
    vol = 0.14 + ((h // 10) % 15) / 100             # 14% to 28% assumed yearly volatility
    end = pd.Timestamp(end).normalize() if end is not None else pd.Timestamp.today().normalize()
    dates = pd.bdate_range(end=end, periods=n_days)
    daily = rng.normal((mu - 0.5 * vol ** 2) / TRADING_DAYS_PER_YEAR, vol / np.sqrt(TRADING_DAYS_PER_YEAR), n_days)
    return pd.DataFrame({"date": dates, "close": 100.0 * np.exp(np.cumsum(daily))})


# ----------------------------------------------------------------------------- live data
def _yf_history(symbol, period):
    """The only function that touches yfinance (easy to replace in tests)."""
    import yfinance as yf
    return yf.Ticker(symbol).history(period=period, interval="1d", auto_adjust=True, timeout=10)


def fetch_live(symbol, period="5y"):
    """Daily closing prices as a DataFrame[date, close]. Raises MarketDataError on any problem."""
    if not SYMBOL_RE.match(str(symbol)):
        raise MarketDataError("The symbol may only contain letters, digits and . ^ & = -")
    try:
        raw = _yf_history(symbol, period)
    except ImportError:
        raise MarketDataError("The 'yfinance' package is not installed (run: pip install yfinance).")
    except Exception as exc:                                   # offline, blocked, rate-limited, format change...
        raise MarketDataError(f"Could not reach the market data service ({type(exc).__name__}).") from exc
    if raw is None or len(raw) == 0 or "Close" not in raw:
        raise MarketDataError("The service returned no price data for this symbol.")
    index = pd.DatetimeIndex(raw.index)
    if index.tz is not None:
        index = index.tz_localize(None)
    df = pd.DataFrame({"date": index.normalize(), "close": pd.to_numeric(raw["Close"], errors="coerce").to_numpy()})
    df = df.dropna().sort_values("date").drop_duplicates("date").reset_index(drop=True)
    if len(df) < MIN_LIVE_ROWS:
        raise MarketDataError("Too little price history was returned for this symbol.")
    return df


def get_prices(symbol, fetcher=None, period="5y", end=None):
    """Return (prices_df, source, note). source is 'live' or 'sample'; note explains why a sample was used.

    Raises MarketDataError when live data fails and there is no sample for the symbol.
    """
    symbol = str(symbol).strip()
    if not SYMBOL_RE.match(symbol):
        raise MarketDataError("The symbol may only contain letters, digits and . ^ & = -")
    fetcher = fetcher or fetch_live
    try:
        return fetcher(symbol, period), "live", ""
    except MarketDataError as exc:
        reason = str(exc)
    except Exception as exc:
        reason = f"Unexpected problem fetching prices ({type(exc).__name__})."
    if symbol in SAMPLE_SYMBOLS:
        return sample_prices(symbol, end=end), "sample", reason
    raise MarketDataError(f"{reason} There is no sample data for {symbol}.")


# ----------------------------------------------------------------------------- descriptive trend metrics
def _series(prices):
    return prices.sort_values("date").set_index("date")["close"].astype(float)


def add_moving_averages(prices):
    out = prices.sort_values("date").reset_index(drop=True).copy()
    out["sma50"] = out["close"].rolling(50).mean()
    out["sma200"] = out["close"].rolling(200).mean()
    return out


def drawdown_series(prices):
    """Percentage fall from the highest price so far (0 at new highs, negative otherwise)."""
    s = _series(prices)
    return (s / s.cummax() - 1.0) * 100.0


def trend_metrics(prices):
    """Past-looking numbers only. Any metric that needs more history than available is None."""
    s = _series(prices)
    n = len(s)
    last = float(s.iloc[-1])
    out = {"last_price": last, "last_date": s.index[-1], "n_days": n}
    for name, days in RETURN_WINDOWS.items():
        out[f"return_{name}"] = (last / float(s.iloc[-1 - days]) - 1.0) * 100.0 if n > days else None
    daily = s.pct_change().dropna()
    out["volatility"] = float(daily.tail(TRADING_DAYS_PER_YEAR).std() * np.sqrt(TRADING_DAYS_PER_YEAR) * 100.0) \
        if len(daily) >= 20 else None
    year = s.tail(TRADING_DAYS_PER_YEAR + 1)
    out["max_drawdown"] = float(((year / year.cummax()) - 1.0).min() * 100.0) if n >= 20 else None
    out["high_52w"], out["low_52w"] = float(year.max()), float(year.min())
    out["from_high"] = (last / out["high_52w"] - 1.0) * 100.0
    out["sma50"] = float(s.tail(50).mean()) if n >= 50 else None
    out["sma200"] = float(s.tail(200).mean()) if n >= 200 else None
    return out


def trend_label(metrics):
    """A plain description of where the price sits relative to its 50- and 200-day averages."""
    last, s50, s200 = metrics["last_price"], metrics["sma50"], metrics["sma200"]
    if s50 is None or s200 is None:
        return "Not enough history to compare the price with its 50- and 200-day averages (needs 200 trading days)."
    above50, above200 = last > s50, last > s200
    if above50 and above200:
        text = "The price is above both its 50-day and 200-day averages, which is an uptrend by this simple definition."
    elif above200:
        text = "The price is above its 200-day but below its 50-day average: short-term weakness inside a longer uptrend."
    elif above50:
        text = "The price is above its 50-day but below its 200-day average: a short-term recovery inside a longer downtrend."
    else:
        text = "The price is below both its 50-day and 200-day averages, which is a downtrend by this simple definition."
    return text + " This describes the past; it does not tell you what happens next."
