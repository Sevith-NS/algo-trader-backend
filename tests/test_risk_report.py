"""The portfolio risk report: short histories, and the yardstick it uses."""
import numpy as np
import pandas as pd
import pytest

import data_source
import risk_analytics

DAYS = pd.bdate_range(end="2026-12-23", periods=250)


def _prices(seed, days=250):
    rng = np.random.default_rng(seed)
    s = pd.Series(100 * np.cumprod(1 + rng.normal(0.0003, 0.012, 250)), index=DAYS)
    return s.tail(days)


@pytest.fixture()
def market(monkeypatch):
    saved = {"^GSPC": _prices(1), "^NSEI": _prices(2), "AAPL": _prices(3), "MSFT": _prices(4),
             "TCS.NS": _prices(5), "INFY.NS": _prices(6)}
    monkeypatch.setattr(data_source, "get_close_series", lambda s, _p, strict=False: saved.get(s, pd.Series(dtype=float)))
    monkeypatch.setattr(data_source, "get_sector", lambda s: "Other")
    return saved


def _hold(symbol, shares=100):
    return {"symbol": symbol, "shares": shares, "averagePrice": 100.0, "fx_rate": 1.0}


# --------------------------------------------------------- short histories ---

@pytest.mark.parametrize("days", [0, 25, 45])
def test_one_new_holding_does_not_hide_or_shrink_the_report(market, days):
    old = [_hold("AAPL"), _hold("MSFT")]
    before = risk_analytics.get_portfolio_analytics(old)["risk"]
    market["NEWCO"] = _prices(9, days) if days else pd.Series(dtype=float)
    out = risk_analytics.get_portfolio_analytics(old + [_hold("NEWCO", 1)])
    assert "error" not in out
    for k in ("var_95_daily_pct", "max_drawdown_pct", "annual_volatility_pct"):
        assert out["risk"][k] == before[k]
    assert out["risk"]["days_used"] == before["days_used"] == 249
    assert out["risk"]["left_out"] == ["NEWCO"] and before["left_out"] == []
    assert "NEWCO" in out["weights"]  # still shown in the mix


def test_a_mostly_new_book_is_measured_on_the_days_it_has(market):
    market["NEWCO"] = _prices(9, 100)
    r = risk_analytics.get_portfolio_analytics([_hold("AAPL", 10), _hold("NEWCO", 90)])["risk"]
    assert r["days_used"] == 99 and r["left_out"] == []


def test_a_wholly_new_book_still_has_no_report(market):
    market["NEWCO"] = _prices(9, 25)
    assert "error" in risk_analytics.get_portfolio_analytics([_hold("NEWCO")])


def test_prices_that_failed_to_load_are_not_a_short_history(market, monkeypatch):
    """MSFT has a year of prices. Left out, it would be weighed at the price paid."""
    del market["MSFT"]
    known = data_source.get_close_series

    def closes(symbol, period, strict=False):
        if symbol == "MSFT" and strict:
            raise data_source.HistoryFailed(period)
        return known(symbol, period)
    monkeypatch.setattr(data_source, "get_close_series", closes)
    out = risk_analytics.get_portfolio_analytics([_hold("AAPL"), _hold("MSFT")])
    assert "Try again" in out["error"] and out["failed"]


# --------------------------------------------------------------- yardstick ---

def _beta(a, b):
    a, b = a.pct_change().dropna(), b.pct_change().dropna()
    return round(float(a.cov(b) / b.var()), 2)


def test_a_mostly_indian_book_is_measured_against_india(market):
    r = risk_analytics.get_portfolio_analytics([_hold("TCS.NS")])["risk"]
    assert r["beta_benchmark"] == "NIFTY 50"
    assert r["beta"] == _beta(market["TCS.NS"], market["^NSEI"])
    assert r["beta_vs_sp500"] == _beta(market["TCS.NS"], market["^GSPC"])  # the old field keeps its meaning
    rets = market["TCS.NS"].pct_change().dropna()
    rate = r["risk_free_pct"] / 100
    assert rate > risk_analytics.RISK_FREE and "India" in r["risk_free_name"]
    assert r["sharpe_ratio"] == round((rets.mean() * 252 - rate) / (rets.std() * 252 ** 0.5), 2)


def test_a_mostly_american_book_keeps_the_us_yardstick(market):
    r = risk_analytics.get_portfolio_analytics([_hold("AAPL", 900), _hold("TCS.NS", 100)])["risk"]
    assert r["beta_benchmark"] == "S&P 500" and r["beta"] == r["beta_vs_sp500"]
    assert r["risk_free_pct"] == 4.0


def test_days_only_the_us_market_is_open_are_not_counted_for_an_indian_book(market):
    """A day India is shut is a zero return for the book, which makes it look calmer."""
    market["TCS.NS"] = market["TCS.NS"].drop(DAYS[100:120])
    market["^NSEI"] = market["^NSEI"].drop(DAYS[100:120])
    r = risk_analytics.get_portfolio_analytics([_hold("TCS.NS")])["risk"]
    assert r["days_used"] == 229


def test_a_book_mostly_without_prices_has_no_report(market):
    assert "error" in risk_analytics.get_portfolio_analytics([_hold("AAPL", 10), _hold("NOPRICE", 90)])


def test_a_missing_index_costs_only_the_beta(market):
    del market["^NSEI"], market["^GSPC"]
    r = risk_analytics.get_portfolio_analytics([_hold("TCS.NS")])["risk"]
    assert r["beta"] is None and r["beta_vs_sp500"] is None and r["days_used"] == 249
