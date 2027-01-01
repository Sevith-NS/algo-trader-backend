"""What a holding, an order and an account are worth: the right Yahoo symbol, a
missing price that stays missing, and totals that say what they leave out.

No network: `yahoo` answers in Yahoo's chart and spark shapes, and the brokers'
HTTP layer is replaced. The prices and coin names were read from Yahoo and
Binance on 24 December 2026.
"""
import time
import uuid
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal as D

import pandas as pd
import pytest

import data_source
from conftest import auth
from flint_api import broker_jar, performance
from flint_api.brokers import ADAPTERS, base, binance, dhan, fyers, zerodha
from flint_api.routers import brokers as broker_routes
from flint_api.routers import ledger
from flint_api.routers.brokers import _fill_prices
from test_api_v3 import APP, Browser, _connect, _start, configured, fake_kite, needs_db, users  # noqa: F401
from test_brokers import ANGEL, BN_KEY, BN_SECRET, DHAN, FY, READ_ONLY, _fake, cb

MINUTE, DAY = 60, 86_400
DEAD = 884 * DAY  # Yahoo's last answer for the bare SME name was in July 2024


class Yahoo:
    """Yahoo's quotes: {symbol: (price, currency, seconds since the last trade)}."""

    def __init__(self):
        self.book, self.calls, self.down = {}, [], False

    def _result(self, sym):
        price, ccy, age = self.book[sym]
        at = int(time.time() - age)
        return {"meta": {"regularMarketPrice": price, "currency": ccy, "regularMarketTime": at, "gmtoffset": 0},
                "timestamp": [at - DAY, at],
                "indicators": {"quote": [{k: [price, price] for k in ("open", "high", "low", "close", "volume")}]}}

    def __call__(self, url, params=None):
        self.calls.append((url, params))
        if self.down:
            raise data_source.CircuitOpenError("cooling down")
        if "/spark" in url:
            return {"spark": {"result": [{"symbol": s, "response": [self._result(s)]}
                                         for s in params["symbols"].split(",") if s in self.book]}}
        return {"chart": {"result": [self._result(url.rpartition("/")[2])]}}  # KeyError: Yahoo's 404


@pytest.fixture()
def yahoo(monkeypatch):
    fake = Yahoo()

    def no_yfinance(symbol):
        raise RuntimeError("no network in tests")
    monkeypatch.setattr(data_source, "_mem_cache", {})
    monkeypatch.setattr(data_source, "_disk_cache", {})
    monkeypatch.setattr(data_source, "_save_disk", lambda snapshot: None)
    monkeypatch.setattr(data_source, "_throttled", lambda fn: fn())
    monkeypatch.setattr(data_source.yf, "Ticker", no_yfinance)
    monkeypatch.setattr(data_source, "_get_json", fake)
    return fake


def _row(symbol, qty="10", avg="100", last=None, close=None, ccy="INR"):
    return base.holding(symbol, symbol.split(".")[0], "NSE", None, D(qty), avg and D(avg), last and D(last),
                        close and D(close), currency=ccy)


# ================================================================ SME shares --

@pytest.mark.parametrize("name", ["BEWLTD-SM", "BEWLTD-ST"])
def test_an_sme_share_keeps_the_symbol_yahoo_lists_it_under(name):
    # Yahoo files both SME series under -SM.NS. SFABTECH, ACOL and DASRA trade
    # in the ST series: -SM.NS answers for them and -ST.NS doesn't.
    assert base.yahoo_symbol(name, "NSE") == "BEWLTD-SM.NS"
    assert base.yahoo_symbol("INFY-BE", "NSE") == "INFY.NS"


def test_a_bare_sme_name_is_priced_from_its_live_listing(yahoo, monkeypatch):
    # Dhan and Groww name SME shares without the series.
    yahoo.book = {"BEWLTD.NS": (1434.0, "INR", DEAD), "BEWLTD-SM.NS": (34.1, "INR", 3600),
                  "SFABTECH-SM.NS": (74.7, "INR", 3600), "TCS.NS": (2494.0, "INR", 3600)}
    _fake(monkeypatch, dhan, {("GET", "/v2/holdings"): (200, [
        {"exchange": "NSE", "tradingSymbol": s, "totalQty": 1000, "avgCostPrice": 40}
        for s in ("BEWLTD", "SFABTECH", "TCS")])})
    rows, _ = dhan.holdings("tok", DHAN)
    _fill_prices(rows)
    assert {r["symbol"]: r["last_price"] for r in rows} == {
        "BEWLTD-SM.NS": D("34.1"), "SFABTECH-SM.NS": D("74.7"), "TCS.NS": D("2494.0")}


# ============================================================= Binance coins --

def _binance(monkeypatch, **balances):
    _fake(monkeypatch, binance, {
        ("GET", "/sapi/v1/account/apiRestrictions"): (200, READ_ONLY),
        ("GET", "/api/v3/account"): (200, {"uid": 1, "balances": [
            {"asset": a, "free": q, "locked": "0"} for a, q in balances.items()]})})


def test_a_coin_is_asked_for_by_its_own_yahoo_ticker(monkeypatch):
    _binance(monkeypatch, BTC="0.1", ARB="5000", JUP="2000", SUI="10")
    rows, _ = binance.holdings(f"{BN_KEY}:{BN_SECRET}", {})
    assert [r["symbol"] for r in rows] == ["BTC-USD", "ARB11841-USD", "JUP29210-USD", "SUI20947-USD"]


def test_a_coin_that_cant_be_mapped_has_no_price(yahoo, monkeypatch):
    # TON-USD is "TON Token" on Yahoo, not the coin Binance lists.
    yahoo.book = {"TON-USD": (0.00138, "USD", 60), "BTC-USD": (47050.85, "USD", 60)}
    _binance(monkeypatch, TON="100", BTC="0.1")
    rows, _ = binance.holdings(f"{BN_KEY}:{BN_SECRET}", {})
    _fill_prices(rows)
    by = {r["broker_symbol"]: r for r in rows}
    assert by["TON"]["last_price"] is None and by["TON"]["symbol"] != "TON-USD"
    assert by["BTC"]["last_price"] == D("47050.85")
    assert not any("TON" in str(c) for c in yahoo.calls)  # and Yahoo isn't asked for it


# ============================================================ filling prices --

def test_missing_prices_take_one_batch_call(yahoo):
    yahoo.book = {f"S{i}.NS": (100.0 + i, "INR", 60) for i in range(15)}
    rows = [_row(s) for s in yahoo.book] + [_row("KITE.NS", last="5")]
    _fill_prices(rows)
    assert [r["last_price"] for r in rows] == [D(str(100.0 + i)) for i in range(15)] + [D(5)]
    assert len(yahoo.calls) == 1


def test_an_old_or_stale_quote_or_a_zero_is_a_missing_price(yahoo, monkeypatch):
    yahoo.book = {"HALTED.NS": (55.0, "INR", 30 * DAY)}
    rows = [_row("HALTED.NS"), _row("GONE.NS", last="0")]
    _fill_prices(rows)
    assert [r["last_price"] for r in rows] == [None, None]
    monkeypatch.setattr(data_source, "get_quotes", lambda symbols: {
        "quotes": {s: {"symbol": s, "regularMarketPrice": 55.0, "stale": True} for s in symbols}, "closes": {}})
    rows = [_row("OLD.NS")]
    _fill_prices(rows)
    assert rows[0]["last_price"] is None


# ============================================================= holdings page --

def _real(client, users, monkeypatch, rows, ccy="INR", skipped=()):
    """The holdings response of a connected Kite account holding `rows`."""
    b = Browser(client, users[0])
    client.post("/api/me/onboarding", headers=auth(users[0]), json={
        "base_currency": ccy, "markets": ["india"], "starting_cash": "1000"})
    conn = _connect(b)[1].json()["connection"]
    monkeypatch.setattr(ADAPTERS["zerodha"], "holdings", lambda token, app: (rows, list(skipped)))
    r = b.get(f"/api/accounts/{conn['id']}/holdings")
    assert r.status_code == 200, r.text
    return r.json()


@needs_db
def test_a_holding_without_a_price_isnt_shown_at_cost(client, users, configured, fake_kite, yahoo, monkeypatch):
    yahoo.down = True
    h = _real(client, users, monkeypatch, [_row("RELIANCE.NS", "100", "2500", close="2850")])
    row = h["holdings"][0]
    assert row["market_value"] is None and row["unrealized_pnl"] is None and row["unrealized_pnl_pct"] is None
    assert row["last_price"] is None and row["price_unavailable"] is True and row["invested"] == "250000.0000"
    # Nothing is priced, so there is no total to give, not a total of zero.
    t = h["totals"]
    assert (t["market_value"], t["market_value_base"], t["invested"], t["unrealized_pnl"]) == (None,) * 4
    assert t["left_out"] == ["RELIANCE"]


@needs_db
def test_the_total_covers_the_priced_holdings_and_names_the_rest(client, users, configured, fake_kite, yahoo,
                                                                 monkeypatch):
    h = _real(client, users, monkeypatch, [_row("TCS.NS", "10", "2000", "2494"), _row("GONE.NS", "5", "100")])
    assert h["totals"]["market_value"] == h["totals"]["market_value_base"] == "24940.0000"
    assert h["totals"]["unrealized_pnl"] == "4940.0000" and h["totals"]["left_out"] == ["GONE"]


@needs_db
def test_a_missing_exchange_rate_still_hides_the_converted_total(client, users, configured, fake_kite, yahoo,
                                                                 monkeypatch):
    yahoo.down = True
    h = _real(client, users, monkeypatch, [_row("TCS.NS", "10", "2000", "2494")], ccy="USD")
    assert h["totals"]["market_value"] == "24940.0000" and h["totals"]["market_value_base"] is None
    assert h["totals"]["left_out"] == []
    assert h["fx"] == {"INR": {"rate": None, "as_of": None, "source": "Yahoo Finance (delayed)"}}


@needs_db
def test_the_answer_says_which_exchange_rate_it_used_and_from_when(client, users, configured, fake_kite, yahoo,
                                                                   monkeypatch):
    yahoo.book = {"USDINR=X": (92.835, "INR", 5 * MINUTE), "INRUSD=X": (0.0108, "USD", 60 * MINUTE)}
    rows = [_row("TCS.NS", "10", "2000", "2494"), _row("AAPL", "2", "200", "231", ccy="USD")]

    def check(h, ccy, rate):
        assert set(h["fx"]) == {ccy}  # the base currency needs no rate
        got = h["fx"][ccy]
        assert got["rate"] == next(r["fx_rate"] for r in h["holdings"] if r["currency"] == ccy) == rate
        assert got["source"] == "Yahoo Finance (delayed)"
        age = datetime.now(timezone.utc) - datetime.fromisoformat(got["as_of"].replace("Z", "+00:00"))
        assert timedelta(minutes=4) < age < timedelta(minutes=7)

    check(_real(client, users, monkeypatch, rows), "USD", "92.835")
    # A small rate is worked out from the other pair, so its time is that pair's.
    data_source._mem_cache.clear()
    check(_real(client, [users[1]], monkeypatch, rows, ccy="USD"), "INR", "0.0107717994")


@needs_db
def test_an_account_in_one_currency_needs_no_exchange_rate(client, users, configured, fake_kite, yahoo, monkeypatch):
    assert _real(client, users, monkeypatch, [_row("TCS.NS", "10", "2000", "2494")])["fx"] == {}


@needs_db
def test_an_empty_account_is_worth_zero(client, users, configured, fake_kite, yahoo, monkeypatch):
    h = _real(client, users, monkeypatch, [])
    assert h["totals"]["market_value"] == h["totals"]["market_value_base"] == "0.0000"


@needs_db
def test_holdings_that_cant_be_read_are_named(client, users, configured, fake_kite, yahoo):
    b = Browser(client, users[0])
    conn = _connect(b)[1].json()["connection"]
    fake_kite.holdings.append({"tradingsymbol": "SOLD", "exchange": "NSE", "quantity": 0, "average_price": 10})
    h = b.get(f"/api/accounts/{conn['id']}/holdings").json()
    assert len(h["holdings"]) == 2
    assert h["not_shown"] == ["GOLDBEES"]  # a share sold today isn't missing, so SOLD isn't named


def test_every_broker_names_what_it_cant_read(monkeypatch):
    # One good row, one without an average price, and one that was sold.
    answers = {
        "zerodha": ("/portfolio/holdings", lambda s, q, avg: {
            "tradingsymbol": s, "exchange": "NSE", "quantity": q, "average_price": avg},
            lambda rows: {"status": "success", "data": rows}),
        "upstox": ("/v2/portfolio/long-term-holdings", lambda s, q, avg: {
            "trading_symbol": s, "exchange": "NSE", "quantity": q, "average_price": avg}, lambda rows: {"data": rows}),
        "groww": ("/v1/holdings/user", lambda s, q, avg: {
            "trading_symbol": s, "quantity": q, "average_price": avg},
            lambda rows: {"status": "SUCCESS", "payload": {"holdings": rows}}),
        "angel": ("/rest/secure/angelbroking/portfolio/v1/getHolding", lambda s, q, avg: {
            "tradingsymbol": s, "exchange": "NSE", "quantity": q, "averageprice": avg},
            lambda rows: {"status": True, "data": rows}),
        "fyers": ("/api/v3/holdings", lambda s, q, avg: {
            "symbol": f"NSE:{s}", "quantity": q, "costPrice": avg}, lambda rows: {"s": "ok", "holdings": rows}),
        "dhan": ("/v2/holdings", lambda s, q, avg: {
            "tradingSymbol": s, "exchange": "NSE", "totalQty": q, "avgCostPrice": avg}, lambda rows: rows),
        "indmoney": ("/portfolio/holdings", lambda s, q, avg: {
            "symbol": s, "total_qty": q, "avg_price": avg}, lambda rows: {"status": "success", "data": rows}),
    }
    for name, (path, row, body) in answers.items():
        rows = [row("TCS", 1, 10), row("ODD", 2, None), row("SOLD", 0, 5)]
        _fake(monkeypatch, ADAPTERS[name], {("GET", path): (200, body(rows))})
        got, not_shown = ADAPTERS[name].holdings("tok", {"api_key": "k", "app_id": "i"})
        assert ([r["symbol"] for r in got], not_shown) == (["TCS.NS"], ["ODD"]), name


# ============================================================ margin funding --

@needs_db
def test_zerodha_margin_funded_shares_are_counted(client, users, configured, fake_kite, yahoo):
    mtf = {"quantity": 1000, "used_quantity": 0, "average_price": 100, "value": 100000, "initial_margin": 0}
    fake_kite.holdings = [
        {"tradingsymbol": "AARON", "exchange": "NSE", "quantity": 1, "t1_quantity": 0, "average_price": 161,
         "last_price": 352.95, "close_price": 352.35, "mtf": mtf},
        {"tradingsymbol": "ONLYMTF", "exchange": "NSE", "quantity": 0, "t1_quantity": 0, "average_price": 0,
         "last_price": 110, "close_price": 110, "mtf": mtf},
        {"tradingsymbol": "TCS", "exchange": "NSE", "quantity": 2, "average_price": 2000, "last_price": 2494,
         "close_price": 2494, "mtf": {"quantity": 0, "average_price": 0}}]
    b = Browser(client, users[0])
    conn = _connect(b)[1].json()["connection"]
    by = {r["broker_symbol"]: r for r in b.get(f"/api/accounts/{conn['id']}/holdings").json()["holdings"]}
    assert by["AARON"]["quantity"] == "1001" and by["AARON"]["margin_funded_quantity"] == "1000"
    assert by["AARON"]["avg_price"] == "100.0609"  # (161 + 1000 * 100) / 1001
    assert by["ONLYMTF"]["quantity"] == "1000" and by["ONLYMTF"]["avg_price"] == "100.0000"
    assert by["TCS"]["quantity"] == "2" and by["TCS"]["margin_funded_quantity"] is None


# ============================================================== paper orders --

def _paper(client, user, ccy="INR", cash="1000000"):
    client.post("/api/me/onboarding", headers=auth(user), json={
        "base_currency": ccy, "markets": ["india"], "starting_cash": cash})
    return client.get("/api/accounts", headers=auth(user)).json()["accounts"][0]["id"]


def _order(client, user, acct, symbol, side="buy", qty="1"):
    return client.post(f"/api/accounts/{acct}/orders", headers=auth(user), json={
        "symbol": symbol, "side": side, "quantity": qty, "client_order_id": str(uuid.uuid4())})


@needs_db
@pytest.mark.parametrize("index_age", [3600, int(5.6 * DAY)])
def test_an_order_against_an_old_price_is_refused(client, users, yahoo, index_age):
    yahoo.book = {"TCS.NS": (2494.0, "INR", int(5.6 * DAY)), "^NSEI": (24000.0, "INR", index_age)}
    acct = _paper(client, users[0])
    r = _order(client, users[0], acct, "TCS.NS")
    # Trying again shortly wouldn't help, so the answer names the day it stopped trading.
    assert r.status_code == 503 and "last traded on" in r.json()["error"]
    assert client.get(f"/api/accounts/{acct}/fills", headers=auth(users[0])).json()["fills"] == []


@needs_db
def test_a_share_that_missed_the_last_session_is_refused(client, users, yahoo):
    yahoo.book = {"HALTED.NS": (55.0, "INR", 2 * DAY), "^NSEI": (24000.0, "INR", 60)}
    r = _order(client, users[0], _paper(client, users[0]), "HALTED.NS")
    assert r.status_code == 503 and "last traded on" in r.json()["error"]


@needs_db
def test_a_fill_at_the_last_close_says_the_market_was_closed(client, users, yahoo):
    # Friday's close, ordered on the weekend: the index stopped with the share.
    yahoo.book = {"TCS.NS": (2494.0, "INR", 2 * DAY), "^NSEI": (24000.0, "INR", 2 * DAY)}
    r = _order(client, users[0], _paper(client, users[0]), "TCS.NS").json()
    assert D(r["price"]) == 2494 and r["market_closed"] is True
    at = datetime.fromisoformat(r["price_as_of"])
    assert abs((datetime.now(timezone.utc) - at).total_seconds() - 2 * DAY) < 60


@needs_db
def test_a_fill_in_market_hours_says_the_market_was_open(client, users, yahoo, monkeypatch):
    monkeypatch.setattr(ledger.pulse_engine, "session", lambda market: {"state": "open"})
    yahoo.book = {"AAPL": (200.0, "USD", MINUTE), "^GSPC": (6000.0, "USD", MINUTE)}
    r = _order(client, users[0], _paper(client, users[0], "USD"), "AAPL").json()
    assert r["market_closed"] is False and r["price_as_of"]


@needs_db
def test_an_old_index_quote_doesnt_say_the_market_is_shut(client, users, yahoo, monkeypatch):
    # Yahoo answered for the share and failed for the index, so the index quote is an old copy.
    monkeypatch.setattr(ledger.pulse_engine, "session", lambda market: {"state": "open"})
    yahoo.book, real = {"AAPL": (200.0, "USD", MINUTE)}, data_source.get_quote
    old = {"regularMarketPrice": 6000.0, "currency": "USD", "regularMarketTime": time.time() - 2 * DAY, "stale": True}
    monkeypatch.setattr(data_source, "get_quote", lambda s: old if s == "^GSPC" else real(s))
    r = _order(client, users[0], _paper(client, users[0], "USD"), "AAPL").json()
    assert r["market_closed"] is False


@needs_db
def test_crypto_fills_at_any_hour(client, users, yahoo):
    yahoo.book = {"BTC-USD": (47050.85, "USD", MINUTE)}
    r = _order(client, users[0], _paper(client, users[0], "USD"), "BTC-USD", qty="0.5").json()
    assert r["market_closed"] is False and not any("^GSPC" in str(c) for c in yahoo.calls)


@needs_db
def test_quantities_print_as_plain_decimals(client, users, yahoo):
    yahoo.book = {"BTC-USD": (47050.85, "USD", MINUTE)}
    a = users[0]
    acct = _paper(client, a, "USD", "100000000")
    assert _order(client, a, acct, "BTC-USD", qty="1e2").json()["quantity"] == "100"
    r = _order(client, a, acct, "BTC-USD", "sell", "101")
    assert "You can sell up to 100 of BTC-USD." in r.json()["error"]
    book = client.get(f"/api/accounts/{acct}/positions", headers=auth(a)).json()
    assert book["positions"][0]["quantity"] == "100"
    _order(client, a, acct, "BTC-USD", qty="0.00000001")
    fills = client.get(f"/api/accounts/{acct}/fills", headers=auth(a)).json()["fills"]
    assert fills[0]["quantity"] == "0.00000001"


@needs_db
def test_an_order_in_an_unknown_currency_is_refused(client, users, monkeypatch):
    monkeypatch.setattr(data_source, "get_quote", lambda s: {
        "symbol": s, "regularMarketPrice": 100.0, "currency": None, "regularMarketTime": time.time()})
    acct = _paper(client, users[0], "USD")
    r = _order(client, users[0], acct, "VOD.L")
    assert r.status_code == 503 and "currency" in r.json()["error"]
    assert client.get(f"/api/accounts/{acct}/fills", headers=auth(users[0])).json()["fills"] == []


# ============================================================ exchange rates --

def test_the_rate_shown_is_the_rate_an_order_fills_at(client, yahoo):
    yahoo.book = {"INRUSD=X": (0.0108, "USD", 60), "USDINR=X": (92.835, "INR", 60)}
    shown = client.get("/api/fx?pair=INRUSD", headers=auth()).json()["rate"]
    assert shown == pytest.approx(float(ledger._fx("INR", "USD")), rel=1e-6)


def test_a_small_exchange_rate_comes_from_the_opposite_pair(yahoo):
    # Yahoo rounds INRUSD=X to 0.0108; USDINR=X has the digits.
    yahoo.book = {"INRUSD=X": (0.0108, "USD", 60), "USDINR=X": (92.835, "INR", 60)}
    assert D(10_000_000) * ledger._fx("INR", "USD") == pytest.approx(D("107718"), abs=1)
    assert ledger._fx("USD", "INR") == D("92.835")


# =============================================================== performance --

def _fill(symbol, qty, price, at, ccy="USD"):
    return {"symbol": symbol, "side": "buy", "quantity": D(qty), "price": D(price), "currency": ccy,
            "fx_rate": D(1), "fee": D(0), "filled_at": at}


def _history(monkeypatch, closes: dict):
    s = pd.Series(list(closes.values()), index=pd.DatetimeIndex(list(closes)), dtype=float)
    monkeypatch.setattr(data_source, "get_close_series", lambda symbol, period, strict=False: s)
    monkeypatch.setattr(data_source, "get_quote", lambda symbol: {"currency": "USD"})


def test_performance_counts_the_first_day(monkeypatch):
    day = date(2026, 12, 23)  # a Wednesday
    opened = datetime(2026, 12, 23, 15, tzinfo=timezone.utc)
    _history(monkeypatch, {day: 110.0})
    account = {"currency": "USD", "starting_cash": D(100_000), "created_at": opened}
    dates, values = performance.paper_values(account, [_fill("AAPL", 100, 100, opened)], day, day)
    # +1.0%, the figure Home shows against the starting cash.
    assert performance.summarise(dates, values, [0.0] * len(values))["twr_pct"] == pytest.approx(1.0)


def test_performance_of_a_later_period_doesnt_start_from_the_starting_cash(monkeypatch):
    opened = datetime(2026, 11, 2, 15, tzinfo=timezone.utc)
    _history(monkeypatch, {date(2026, 12, 21): 110.0, date(2026, 12, 22): 110.0})
    account = {"currency": "USD", "starting_cash": D(100_000), "created_at": opened}
    dates, values = performance.paper_values(account, [_fill("AAPL", 100, 100, opened)],
                                             date(2026, 12, 21), date(2026, 12, 22))
    assert dates == [date(2026, 12, 21), date(2026, 12, 22)] and values == [101_000.0, 101_000.0]


def test_a_coin_bought_on_a_saturday_has_weekend_points(monkeypatch):
    sat, sun = date(2026, 12, 19), date(2026, 12, 20)
    opened = datetime(2026, 12, 19, 10, tzinfo=timezone.utc)
    _history(monkeypatch, {sat: 100.0, sun: 110.0})
    account = {"currency": "USD", "starting_cash": D(100_000), "created_at": opened}
    dates, values = performance.paper_values(account, [_fill("BTC-USD", 100, 100, opened)], sat, sun)
    assert dates[-2:] == [sat, sun] and values[-2:] == [100_000.0, 101_000.0]


# =============================================================== FYERS, state --

def test_fyers_bse_group_letters_arent_part_of_the_symbol(monkeypatch):
    _fake(monkeypatch, fyers, {("GET", "/api/v3/holdings"): (200, {"s": "ok", "holdings": [
        {"symbol": s, "quantity": 1, "costPrice": 10, "ltp": 11}
        for s in ("BSE:TCS-A", "BSE:BAJAJ-AUTO-A", "BSE:SMALLCO-XT", "NSE:BAJAJ-AUTO-EQ")]}),
        ("GET", "/api/v3/positions"): (200, {"s": "ok", "netPositions": [
            {"symbol": "BSE:ITC-A", "netQty": 1, "netAvg": 400}]})})
    rows, _ = fyers.holdings("tok", FY)
    assert [r["symbol"] for r in rows] == ["TCS.BO", "BAJAJ-AUTO.BO", "SMALLCO.BO", "BAJAJ-AUTO.NS"]
    assert rows[0]["broker_symbol"] == "TCS-A" and fyers.positions("tok", FY)[0][0]["symbol"] == "ITC.BO"


@needs_db
def test_a_broker_that_echoes_the_state_must_send_it(client, users, configured, fake_kite):
    b = Browser(client, users[0])
    _start(b)
    r = b.post("/api/brokers/zerodha/session", json={"params": {"request_token": "attackers1"}})
    assert r.status_code == 403 and "pb_state" not in b.cookies
    assert b.get("/api/brokers").json()["connections"] == []


def test_only_dhan_may_leave_the_state_out():
    assert [a.NAME for a in ADAPTERS.values() if a.AUTH == "oauth" and not a.ECHOES_STATE] == ["dhan"]


def test_a_state_is_required_unless_the_caller_says_otherwise(configured):
    pending = broker_jar.Jar("user_a", "")
    pending.issue_state("zerodha", {"a": {}})
    sent = "; ".join(f"{k}={v}" for k, v in pending._cookies.items())
    assert broker_jar.Jar("user_a", sent).take_state("zerodha", None) is None
    assert broker_jar.Jar("user_a", sent).take_state("zerodha", None, required=False) == {"a": {}}
