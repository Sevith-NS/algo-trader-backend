"""Batch quotes for watchlist rows: one Yahoo spark call per 20 symbols, the same
numbers as a single quote, and no per-symbol pile-up when Yahoo is failing.
No network: Yahoo's answers are built here in its v7 spark shape."""
from datetime import datetime, timezone

import pytest

import data_source
from conftest import auth

DAY = 86_400
LAST = 1_793_000_000 - 1_793_000_000 % DAY + 15 * 3600  # an afternoon, UTC


def _result(sym: str, closes=(100.0, 110.0), session_day=0):
    """One symbol as Yahoo's spark sends it. `session_day` moves the quote's
    session past the last candle (a new session with no candle yet)."""
    stamps = [LAST - (len(closes) - 1 - i) * DAY for i in range(len(closes))]
    meta = {"currency": "INR" if sym.endswith(".NS") else "USD", "regularMarketPrice": closes[-1],
            "regularMarketTime": LAST + session_day * DAY, "gmtoffset": 0, "shortName": f"{sym} Inc"}
    return {"symbol": sym, "response": [{"meta": meta, "timestamp": stamps,
                                         "indicators": {"quote": [{"close": list(closes)}]}}]}


@pytest.fixture(autouse=True)
def empty_cache(monkeypatch):
    monkeypatch.setattr(data_source, "_mem_cache", {})
    monkeypatch.setattr(data_source, "_disk_cache", {})
    monkeypatch.setattr(data_source, "_save_disk", lambda snapshot: None)


def _yahoo(monkeypatch, answer=None):
    calls = []

    def fake(url, params=None):
        asked = params["symbols"].split(",")
        calls.append(asked)
        return {"spark": {"result": [_result(s) for s in asked if s != "GONE"] if answer is None else answer}}
    monkeypatch.setattr(data_source, "_get_json", fake)
    return calls


def test_twenty_symbols_to_a_call_and_cached_after(monkeypatch):
    calls = _yahoo(monkeypatch)
    symbols = [f"S{i}" for i in range(45)]
    got = data_source.get_quotes(symbols)
    assert [len(c) for c in calls] == [20, 20, 5]
    q = got["quotes"]["S0"]
    assert (q["regularMarketPrice"], q["previousClose"], q["currency"]) == (110.0, 100.0, "USD")
    assert round(q["regularMarketChangePercent"], 9) == 10.0
    assert got["closes"]["S0"] == [100.0, 110.0]

    data_source.get_quotes(symbols)
    assert len(calls) == 3  # fresh for a minute: no new call
    assert data_source.get_quote("S7") == got["quotes"]["S7"]  # and the single-quote cache is filled


def test_a_new_session_without_a_candle_compares_with_the_last_close(monkeypatch):
    """The single quote's rule: if the last candle isn't today's session, it is the previous close."""
    monkeypatch.setattr(data_source, "_get_json",
                        lambda url, params=None: {"spark": {"result": [_result("AAPL", (90.0, 100.0), session_day=1)]}})
    q = data_source.get_quotes(["AAPL"])["quotes"]["AAPL"]
    assert q["previousClose"] == 100.0


def _december(sym: str, closes: dict, **meta) -> dict:
    """`sym` as Yahoo sent it on Thursday 24 December 2026, with daily candles for these days only."""
    opens = {d: int(datetime(2026, 12, d, 3, 45, tzinfo=timezone.utc).timestamp()) for d in closes}  # 09:15 in Mumbai
    traded = meta.pop("traded", datetime(2026, 12, max(closes), 6, 31, tzinfo=timezone.utc))
    return {"symbol": sym, "response": [{
        "meta": {"instrumentType": "EQUITY", "gmtoffset": 19800, "regularMarketTime": int(traded.timestamp()), **meta},
        "timestamp": list(opens.values()), "indicators": {"quote": [{"close": list(closes.values())}]}}]}


@pytest.mark.parametrize("result,before,change", [
    # Yahoo had no candle for Wednesday, so the one before today's was Tuesday's.
    (_december("TCS.BO", {21: 2513.0, 22: 2530.25, 24: 2460.9}, regularMarketPrice=2460.9, regularMarketChangePercent=-1.328,
               fulldayPrice=2460.9, fulldayChange=-33.1), 2494.0, -1.33),
    (_december("BTC-USD", {21: 44984.32, 22: 47983.52, 24: 47741.03}, regularMarketPrice=47741.03, regularMarketChangePercent=1.117,
               fulldayPrice=47741.03, fulldayChange=527.338, instrumentType="CRYPTOCURRENCY", gmtoffset=0), 47213.69, 1.12),
    # Coins trade at the weekend too, so on a Monday the close before is Sunday's.
    (_december("ETH-USD", {18: 1480.0, 21: 1545.0}, regularMarketPrice=1545.0, regularMarketChangePercent=3.0,
               instrumentType="CRYPTOCURRENCY", gmtoffset=0), 1500.0, 3.0),
    # Today's candle had no close yet either.
    (_december("ITBEES.NS", {17: 36.07, 22: 36.29, 24: None}, regularMarketPrice=35.37, regularMarketChangePercent=-1.586,
               fulldayPrice=35.37, fulldayChange=-0.57), 35.94, -1.59),
    # The full day can include trading after hours. Where it disagrees with the regular session, it doesn't count.
    (_december("AAPL", {21: 330.0, 24: 342.43}, regularMarketPrice=342.43, regularMarketChangePercent=0.261,
               fulldayPrice=350.0, fulldayChange=1.0), 341.54, 0.26),
])
def test_a_session_yahoo_has_no_candle_for_does_not_make_today_two_days_long(monkeypatch, result, before, change):
    _yahoo(monkeypatch, [result])
    q = data_source.get_quotes([result["symbol"]])["quotes"][result["symbol"]]
    assert (round(q["previousClose"], 2), round(q["regularMarketChangePercent"], 2)) == (before, change)


@pytest.mark.parametrize("days", [{18: 100.0, 21: 110.0}, {21: 100.0, 22: 110.0}])
def test_with_no_session_missing_the_candles_decide(monkeypatch, days):
    """A Friday and the Monday after it have nothing missing between them."""
    price = {"regularMarketPrice": 110.0, "regularMarketChangePercent": 2.0, "fulldayPrice": 110.0, "fulldayChange": 2.2}
    _yahoo(monkeypatch, [_december("TCS.NS", days, **price)])
    assert data_source.get_quotes(["TCS.NS"])["quotes"]["TCS.NS"]["previousClose"] == 100.0


def test_without_yahoos_own_change_a_missing_session_leaves_the_last_close_there_is(monkeypatch):
    _yahoo(monkeypatch, [_december("TCS.BO", {22: 100.0, 24: 110.0}, regularMarketPrice=110.0)])
    assert data_source.get_quotes(["TCS.BO"])["quotes"]["TCS.BO"]["previousClose"] == 100.0


def test_a_change_nobody_knows_is_not_zero(monkeypatch):
    _yahoo(monkeypatch, [_december("NEWCO.NS", {24: 142.5}, regularMarketPrice=142.5)])
    q = data_source.get_quotes(["NEWCO.NS"])["quotes"]["NEWCO.NS"]
    assert (q["regularMarketPrice"], q["previousClose"], q["regularMarketChangePercent"]) == (142.5, None, None)


def test_a_symbol_yahoo_leaves_out_goes_the_single_way(monkeypatch):
    _yahoo(monkeypatch)
    single = []
    monkeypatch.setattr(data_source, "get_quote", lambda s: single.append(s) or {"symbol": s, "error": "x"})
    got = data_source.get_quotes(["AAPL", "GONE"])
    assert single == ["GONE"] and got["quotes"]["GONE"]["error"] and got["quotes"]["AAPL"]["regularMarketPrice"]


def test_when_yahoo_fails_old_data_is_marked_stale_and_nothing_piles_up(monkeypatch):
    _yahoo(monkeypatch)
    data_source.get_quotes(["AAPL"])
    monkeypatch.setattr(data_source, "FRESH_TTL", {**data_source.FRESH_TTL, "quote": -1})  # everything is old now

    def down(url, params=None):
        raise data_source.CircuitOpenError("cooling down")
    monkeypatch.setattr(data_source, "_get_json", down)
    monkeypatch.setattr(data_source, "get_quote", lambda s: pytest.fail("no per-symbol calls while Yahoo fails"))
    got = data_source.get_quotes(["AAPL", "MSFT"])
    assert got["quotes"]["AAPL"]["stale"] is True and got["quotes"]["AAPL"]["regularMarketPrice"] == 110.0
    assert "error" in got["quotes"]["MSFT"] and got["closes"]["MSFT"] == []


def test_quotes_route_cleans_and_bounds_the_list(client, monkeypatch):
    asked = []
    monkeypatch.setattr(data_source, "get_quotes", lambda symbols: asked.append(symbols) or {"quotes": {}, "closes": {}})
    assert client.get("/api/quotes?symbols=aapl,,AAPL, tcs.ns", headers=auth()).status_code == 200
    assert asked == [["AAPL", "TCS.NS"]]
    too_many = ",".join(f"S{i}" for i in range(251))
    assert client.get(f"/api/quotes?symbols={too_many}", headers=auth()).status_code == 400
    assert client.get("/api/quotes?symbols=AAPL,a%20b", headers=auth()).status_code == 400
    assert client.get("/api/quotes?symbols=AAPL").status_code == 401
