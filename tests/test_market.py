import sys
import types

import numpy as np
import pandas as pd
import pytest

from src import market
from src.market import (MarketDataError, SAMPLE_SYMBOLS, add_moving_averages, drawdown_series, fetch_live, get_prices,
                        sample_prices, trend_label, trend_metrics)

END = pd.Timestamp("2026-10-30")


def series(values, end=END):
    dates = pd.bdate_range(end=end, periods=len(values))
    return pd.DataFrame({"date": dates, "close": values})


def live_ok(symbol, period):
    return series(np.linspace(100, 200, 300))


def live_fails(symbol, period):
    raise MarketDataError("Could not reach the market data service (test).")


# ----------------------------------------------------------------------------- sample data
def test_sample_is_deterministic_synthetic_and_starts_near_100():
    a, b = sample_prices("^NSEI", end=END), sample_prices("^NSEI", end=END)
    pd.testing.assert_frame_equal(a, b)
    assert 80 < a["close"].iloc[0] < 120 and (a["close"] > 0).all() and len(a) == 1300
    assert not sample_prices("TCS.NS", end=END)["close"].equals(a["close"])        # different symbols differ


# ----------------------------------------------------------------------------- live first, sample as fallback
def test_live_data_is_used_when_available():
    df, source, note = get_prices("^NSEI", fetcher=live_ok)
    assert source == "live" and note == "" and len(df) == 300


def test_fallback_to_sample_with_reason_when_live_fails():
    df, source, note = get_prices("^NSEI", fetcher=live_fails, end=END)
    assert source == "sample" and "test" in note and df["date"].iloc[-1] == END


def test_unexpected_errors_also_fall_back():
    def boom(symbol, period):
        raise ValueError("weird")
    assert get_prices("TCS.NS", fetcher=boom, end=END)[1] == "sample"


def test_custom_symbol_has_no_sample_so_it_errors_honestly():
    with pytest.raises(MarketDataError, match="no sample data"):
        get_prices("TATAMOTORS.NS", fetcher=live_fails)
    assert get_prices("TATAMOTORS.NS", fetcher=live_ok)[1] == "live"


@pytest.mark.parametrize("bad", ["", "a b", "x;y", "../etc", "A" * 40, "<script>"])
def test_unsafe_symbols_are_rejected(bad):
    with pytest.raises(MarketDataError):
        get_prices(bad, fetcher=live_ok)
    with pytest.raises(MarketDataError):
        fetch_live(bad)


def test_default_fetcher_goes_through_fetch_live_and_falls_back_offline():
    df, source, note = get_prices("^BSESN")              # conftest makes the network fail
    assert source == "sample" and "DNSError" not in note and "OSError" in note


def test_fetch_live_converts_a_yfinance_style_frame(monkeypatch):
    idx = pd.date_range("2026-01-01", periods=60, freq="D", tz="Asia/Kolkata")
    raw = pd.DataFrame({"Close": np.linspace(10, 20, 60)}, index=idx)
    monkeypatch.setattr(market, "_yf_history", lambda s, p: raw)
    df = fetch_live("INFY.NS")
    assert list(df.columns) == ["date", "close"] and df["date"].dt.tz is None and len(df) == 60


def test_fetch_live_errors_are_friendly(monkeypatch):
    monkeypatch.setattr(market, "_yf_history", lambda s, p: pd.DataFrame())
    with pytest.raises(MarketDataError, match="no price data"):
        fetch_live("INFY.NS")
    monkeypatch.setattr(market, "_yf_history", lambda s, p: pd.DataFrame({"Close": [1.0, 2.0]}, index=pd.date_range("2026-01-01", periods=2)))
    with pytest.raises(MarketDataError, match="Too little"):
        fetch_live("INFY.NS")

    def no_pkg(s, p):
        raise ImportError("yfinance")
    monkeypatch.setattr(market, "_yf_history", no_pkg)
    with pytest.raises(MarketDataError, match="pip install yfinance"):
        fetch_live("INFY.NS")


def test_yfinance_module_missing_is_handled(monkeypatch):
    monkeypatch.undo()                                    # use the real _yf_history, then hide the package
    monkeypatch.setitem(sys.modules, "yfinance", None)
    with pytest.raises(MarketDataError, match="yfinance"):
        fetch_live("INFY.NS")


# ----------------------------------------------------------------------------- metrics
def test_returns_volatility_and_drawdown_on_a_steady_climb():
    prices = series(100 * 1.001 ** np.arange(300))
    m = trend_metrics(prices)
    assert m["return_1M"] == pytest.approx((1.001 ** 21 - 1) * 100) and m["return_1Y"] == pytest.approx((1.001 ** 252 - 1) * 100)
    assert m["volatility"] == pytest.approx(0, abs=1e-6) and m["max_drawdown"] == pytest.approx(0) and m["from_high"] == pytest.approx(0)
    assert m["last_price"] == pytest.approx(100 * 1.001 ** 299)


def test_short_history_gives_none_not_wrong_numbers():
    m = trend_metrics(series(np.linspace(100, 110, 40)))
    assert m["return_1M"] is not None and m["return_3M"] is None and m["return_1Y"] is None
    assert m["sma50"] is None and m["sma200"] is None
    assert "Not enough history" in trend_label(m)


def test_drawdown_measures_fall_from_the_previous_high():
    prices = series([100, 120, 90, 100] + [100] * 30)
    assert drawdown_series(prices).min() == pytest.approx(-25.0)               # 120 -> 90
    assert trend_metrics(prices)["max_drawdown"] == pytest.approx(-25.0)


def test_trend_labels_describe_position_against_the_averages():
    up = trend_metrics(series(100 * 1.002 ** np.arange(300)))
    down = trend_metrics(series(100 * 0.998 ** np.arange(300)))
    assert "uptrend" in trend_label(up) and "downtrend" in trend_label(down)
    assert "does not tell you what happens next" in trend_label(up)
    pullback = trend_metrics(series(list(np.linspace(100, 200, 250)) + list(np.linspace(200, 190, 50))))
    assert "short-term weakness" in trend_label(pullback)


def test_moving_averages_columns():
    out = add_moving_averages(series(np.linspace(100, 200, 260)))
    assert out["sma50"].iloc[48:50].isna().sum() == 1 and out["sma200"].notna().sum() == 61


def test_instruments_are_widely_tracked_examples():
    assert "^NSEI" in SAMPLE_SYMBOLS and len(SAMPLE_SYMBOLS) == len(market.INSTRUMENTS)
