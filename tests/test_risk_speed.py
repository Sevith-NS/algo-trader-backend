"""The Risk page on a cold instance: how many calls its two reads make for 12
holdings, and the same numbers as asking for each holding on its own. Every
Yahoo call waits its turn, 1.5 seconds apart, so the calls are the wait.
No network: Yahoo and the news feeds are answered at the HTTP call."""
import json
import threading
import time
from collections import Counter

import numpy as np
import pytest
import requests

import data_source
import deep_analysis
import fundamentals
import news_intel
import quant_models
import risk_analytics

SYMBOLS = [f"US{c}" for c in "ABCDEF"] + [f"IN{c}.NS" for c in "ABCDEF"]
DAY = 86_400
NOW = int(time.time())
LAST = NOW - NOW % DAY - DAY  # yesterday, so every quote is live


def _bars(symbol, days):
    rng = np.random.default_rng(sum(map(ord, symbol)))
    closes = 100 * np.cumprod(1 + rng.normal(0.0004, 0.015, 1300))[-days:]
    stamps = [LAST - (days - 1 - i) * DAY for i in range(days)]
    return stamps, [float(c) for c in closes]


def _meta(symbol):
    return {"currency": "INR" if symbol.endswith(".NS") else "USD", "regularMarketPrice": _bars(symbol, 1)[1][-1],
            "regularMarketTime": LAST, "gmtoffset": 0, "longName": f"{symbol[:3]} Company Limited"}


def _chart(symbol, days):
    stamps, closes = _bars(symbol, days)
    quote = {"open": closes, "high": [c * 1.01 for c in closes], "low": [c * 0.99 for c in closes],
             "close": closes, "volume": [1000 + i % 7 * 100 for i in range(days)]}
    return {"chart": {"result": [{"meta": _meta(symbol), "timestamp": stamps, "indicators": {"quote": [quote]}}]}}


def _spark(symbols):
    def one(symbol):
        stamps, closes = _bars(symbol, 22)
        return {"symbol": symbol, "response": [{"meta": _meta(symbol), "timestamp": stamps,
                                                "indicators": {"quote": [{"close": closes}]}}]}
    return {"spark": {"result": [one(s) for s in symbols]}}


def _statements(symbol):
    size, currency = 1 + sum(map(ord, symbol)) % 9, _meta(symbol)["currency"]
    lines = {"TotalRevenue": 1000, "NetIncome": 100, "OperatingCashFlow": 90, "FreeCashFlow": 70, "TotalDebt": 300,
             "StockholdersEquity": 800, "DilutedEPS": 5, "DilutedAverageShares": 20, "EBITDA": 180,
             "CashAndCashEquivalents": 50}
    return {"timeseries": {"result": [{f"annual{name}": [
        {"asOfDate": f"{time.gmtime(LAST).tm_year - back}-03-31", "currencyCode": currency,
         "reportedValue": {"raw": value * (size + 4 - back) / size}} for back in (4, 3, 2, 1)]}
        for name, value in lines.items()]}}


def _feed(url):
    good = sum(map(ord, url)) % 2
    title = "Profit beats and shares surge" if good else "Fraud probe opens and shares plunge"
    return (f"<rss version='2.0'><channel><item><title>{title} {len(url)}</title><link>https://news.example/{len(url)}"
            "</link><pubDate>Fri, 01 Jan 2100 00:00:00 GMT</pubDate></item></channel></rss>")


class World:
    """Answers every outside call and counts it."""
    def __init__(self):
        self.calls, self.feed_seconds, self.lock = Counter(), 0.0, threading.Lock()
        self.left_out, self.order = set(), []

    def count(self, kind):
        with self.lock:
            self.calls[kind] += 1
            self.order.append(kind)

    @property
    def yahoo(self):  # the calls that wait their turn
        return sum(n for kind, n in self.calls.items() if kind != "feed")

    def get(self, url, params=None, **_kw):
        if "/v8/finance/chart/" in url:
            symbol = url.rsplit("/", 1)[1]
            self.count(f"chart {params['range']}")
            body = json.dumps(_chart(symbol, {"5d": 5, "1y": 250, "5y": 1250}[params["range"]]))
        elif "/finance/spark" in url:
            self.count("spark")
            body = json.dumps(_spark([s for s in params["symbols"].split(",") if s not in self.left_out]))
        elif "fundamentals-timeseries" in url:
            self.count("statements")
            body = json.dumps(_statements(params["symbol"]))
        else:
            self.count("feed")
            time.sleep(self.feed_seconds)
            body = _feed(url)
        resp = requests.Response()
        resp.status_code, resp._content = 200, body.encode()
        return resp


@pytest.fixture()
def cold(monkeypatch):
    """A new instance: nothing cached. Call it again to go cold again."""
    world = World()

    class Ticker:
        def __init__(self, symbol):
            self.symbol = symbol

        @property
        def info(self):
            world.count("sector")
            return {"sector": "Energy" if "A" in self.symbol else "Technology"}

    def forget():
        monkeypatch.setattr(data_source, "_mem_cache", {})
        monkeypatch.setattr(data_source, "_disk_cache", {})
        monkeypatch.setattr(news_intel, "_cache", {})
        world.calls.clear()
        return world
    monkeypatch.setattr(data_source.requests, "get", world.get)
    monkeypatch.setattr(data_source.yf, "Ticker", Ticker)
    monkeypatch.setattr(data_source, "_save_disk", lambda snapshot: None)
    monkeypatch.setattr(data_source, "_MIN_CALL_SPACING", 0.0)
    monkeypatch.setattr(data_source, "_last_call", {"ts": 0.0})
    monkeypatch.setattr(data_source, "_breaker", {"failures": 0, "opened_at": 0.0, "probing": False})
    return forget


def _intel(symbols=SYMBOLS):
    return deep_analysis.get_holdings_intel([{"symbol": s} for s in symbols])["holdings"]


def _alone(symbol):
    """One holding's numbers straight from the engines, with a quote of its own."""
    fund, tech = fundamentals.get_fundamentals(symbol), deep_analysis.get_technical_structure(symbol)
    quant, news = quant_models.get_quant_signals(symbol), news_intel.get_news_intel(symbol, max_total=12)
    assert "error" not in fund and "error" not in tech and "error" not in quant and news["articles"]
    top = news["articles"][0]
    return {
        "symbol": symbol, "company": news["company"],
        "health_score": fund["health"]["score"], "health_grade": fund["health"]["grade"],
        "red_flag_count": len(fund["red_flags"]),
        "top_red_flag": fund["red_flags"][0]["title"] if fund["red_flags"] else None,
        "valuation_premium_pct": fund["valuation"]["premium_to_own_history_pct"],
        "phase": tech["phase"], "news_stance": news["stance"], "news_rating": news["rating"],
        "news_confidence": news["confidence"],
        "top_headline": {k: top[k] for k in ("title", "link", "sentiment", "source")},
        "readings": deep_analysis._build_readings(fund, tech, quant, news),
    }


def test_the_holdings_brief_asks_for_all_quotes_in_one_call(cold):
    world = cold()
    assert len(_intel()) == 12
    assert world.calls["chart 5d"] == 0 and world.calls["spark"] == 1
    assert world.yahoo == 37  # statements, 5 years, and 1 year for each, and one call for the quotes


def test_quotes_that_age_during_a_slow_load_are_asked_for_together(cold, monkeypatch):
    """The brief can take longer than the minute a quote stays fresh."""
    world, real = cold(), fundamentals.get_fundamentals

    def slow(symbol):
        if symbol == SYMBOLS[6]:  # a minute passes halfway through, long after the news is read
            while world.calls["feed"] < 42 and time.monotonic() < deadline:
                time.sleep(0.01)
            monkeypatch.setattr(time, "time", lambda: clock() + 61)
        return real(symbol)
    clock, deadline = time.time, time.monotonic() + 2
    monkeypatch.setattr(deep_analysis.fundamentals, "get_fundamentals", slow)
    _intel()
    assert world.calls["spark"] == 2 and world.calls["chart 5d"] <= 1


def test_a_holding_the_batch_leaves_out_does_not_repeat_the_batch(cold):
    world = cold()
    world.left_out = {"USC"}
    assert not [h for h in _intel() if "error" in h]
    assert world.calls["spark"] == 1 and world.calls["chart 5d"] == 1


def test_the_news_feeds_of_the_holdings_are_read_side_by_side(cold):
    world = cold()
    world.feed_seconds = 0.1
    start = time.monotonic()
    _intel()
    took = time.monotonic() - start
    world = cold()
    world.feed_seconds = 0.0
    start = time.monotonic()
    _intel()
    # One holding after another would add 1.2 seconds for the feeds.
    assert took - (time.monotonic() - start) < 0.8


def test_the_holdings_brief_has_the_numbers_each_holding_has_on_its_own(cold):
    cold()
    alone = [_alone(s) for s in SYMBOLS]
    assert len({h["valuation_premium_pct"] for h in alone}) > 6  # the made-up companies do differ
    cold()
    assert _intel() == alone


def test_one_broken_holding_costs_only_itself(cold, monkeypatch):
    cold()
    real = news_intel.get_news_intel

    def broken(symbol, max_total=30):
        if symbol == "USB":
            raise RuntimeError("boom")
        return real(symbol, max_total=max_total)
    monkeypatch.setattr(deep_analysis.news_intel, "get_news_intel", broken)
    out = _intel()
    assert [h["symbol"] for h in out] == SYMBOLS
    assert [h["symbol"] for h in out if "error" in h] == ["USB"]


def test_the_brief_asks_first_for_the_histories_the_risk_report_waits_for(cold):
    """The page loads both at once, so the brief's own calls would delay the report."""
    world = cold()
    _intel()
    waited = [kind for kind in world.order if kind not in ("feed", "spark")]
    assert waited[:12] == ["chart 1y"] * 12


def test_the_risk_report_and_the_brief_share_each_history(cold):
    world = cold()
    book = [{"symbol": s, "shares": 10, "averagePrice": 100.0, "fx_rate": 1.0} for s in SYMBOLS]
    assert "error" not in risk_analytics.get_portfolio_analytics(book)
    assert dict(world.calls) == {"chart 1y": 14, "sector": 12}
    _intel()
    assert world.calls["chart 1y"] == 14 and world.yahoo == 51


def test_news_of_several_holdings_can_be_stored_at_once(cold, monkeypatch):
    """The feeds are read side by side, so one holding is stored while another looks for old entries."""
    cold()

    class Slow(dict):  # long enough for the others to store theirs meanwhile
        def items(self):
            for pair in super().items():
                yield pair
                time.sleep(0.005)
    cache = Slow({f"OLD{i}": {"ts": time.time(), "data": {}} for i in range(10)})
    monkeypatch.setattr(news_intel, "_cache", cache)
    assert not [h for h in _intel(SYMBOLS[:6]) if "error" in h]
    assert set(SYMBOLS[:6]) <= set(cache)
