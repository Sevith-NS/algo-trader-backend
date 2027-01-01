"""The market data client and the routes on top of it: what happens when Yahoo
doesn't know a symbol, is failing, or answers something else than what was asked.
Yahoo itself is the only thing replaced here, at the HTTP call."""
import threading
import time
import uuid
from datetime import datetime, timezone
from decimal import Decimal

import pytest
import requests

import data_source
import movers_engine
import pulse_engine
from conftest import auth
from flint_api import db, errors, performance
from flint_api.routers import alerts, public
from flint_api.settings import settings

needs_db = pytest.mark.skipif(not settings.database_url_app, reason="no TEST_DATABASE_URL_APP")
DAY = 86_400
YESTERDAY = int(time.time()) // DAY - 1
# 09:15 in Mumbai on the last weekday before today. Only weekdays count as trading days, so on a Sunday or a Monday it's Friday.
OPEN = (YESTERDAY - max(0, (YESTERDAY + 3) % 7 - 4)) * DAY + 3 * 3600 + 45 * 60


def _stamp(*when) -> int:
    return int(datetime(*when, tzinfo=timezone.utc).timestamp())


class Yahoo:
    """Yahoo's chart and spark endpoints, in their real shapes. Symbols in
    `unknown` get its 404; `down` makes every call fail at the network."""

    def __init__(self):
        self.calls, self.unknown, self.down, self.price = [], set(), False, 110.0
        self.stamps, self.meta = [OPEN - DAY, OPEN], {}

    def _node(self, symbol, granularity):
        return {"meta": {"currency": "INR" if symbol.endswith(".NS") else "USD", "symbol": symbol,
                         "regularMarketPrice": self.price, "regularMarketTime": self.stamps[-1], "gmtoffset": 19800,
                         "exchangeTimezoneName": "Asia/Kolkata", "dataGranularity": granularity, **self.meta},
                "timestamp": self.stamps,
                "indicators": {"quote": [{k: [100.0] * (len(self.stamps) - 1) + [self.price]
                                          for k in ("open", "high", "low", "close", "volume")}]}}

    def get(self, url, params=None, timeout=15, headers=None):
        self.calls.append((url, params))
        if self.down:
            raise requests.ConnectionError("down")
        spark = url.endswith("/spark")
        asked = params["symbols"].split(",") if spark else [url.rsplit("/", 1)[1]]
        known = [s for s in asked if s not in self.unknown]
        # Real behaviour: "max" asked as a range comes back in bigger bars.
        granularity = {"60m": "1h"}.get(params["interval"], params["interval"])
        if params.get("range") == "max":
            granularity = "3mo"
        resp = requests.Response()
        resp.status_code = 200 if known else 404
        nodes = [self._node(s, granularity) for s in known]
        body = ({"spark": {"result": [{"symbol": s, "response": [n]} for s, n in zip(known, nodes)] or None}}
                if spark else {"chart": {"result": nodes or None}})
        resp.json = lambda: body
        return resp


@pytest.fixture()
def yahoo(monkeypatch):
    fake = Yahoo()
    monkeypatch.setattr(data_source, "_mem_cache", {})
    monkeypatch.setattr(data_source, "_disk_cache", {})
    monkeypatch.setattr(data_source, "_save_disk", lambda snapshot: None)
    monkeypatch.setattr(data_source, "_MIN_CALL_SPACING", 0)
    monkeypatch.setattr(data_source, "_last_call", {"ts": 0.0})
    for breaker in ("_breaker", "_search_breaker"):
        monkeypatch.setattr(data_source, breaker, {"failures": 0, "opened_at": 0.0, "probing": False})
    monkeypatch.setattr(data_source, "http_get", fake.get)
    monkeypatch.setattr(data_source, "_noted", {}, raising=False)

    def ticker(symbol):
        fake.calls.append(("yfinance", symbol))
        raise requests.ConnectionError("yfinance has nothing either")
    monkeypatch.setattr(data_source.yf, "Ticker", ticker)
    return fake


@pytest.fixture()
def user():
    uid = "user_t" + uuid.uuid4().hex[:16]
    yield uid
    with db.user_tx(uid) as conn:
        conn.execute("delete from users where id = %s", (uid,))
    db.forget_user(uid)


def _age_cache(seconds):
    for entry in data_source._disk_cache.values():
        entry["ts"] -= seconds


# ------------------------------------------------------- the shared queue ---

def test_unknown_symbols_cost_a_few_calls_and_are_remembered(yahoo):
    yahoo.unknown = {f"ZZ{i}" for i in range(20)}
    wanted = ["AAPL", *sorted(yahoo.unknown)[:19]]
    got = data_source.get_quotes(wanted)["quotes"]
    assert len(yahoo.calls) == 1 + 3  # the batch, then at most three on their own
    assert got["AAPL"]["regularMarketPrice"] == 110.0
    assert all(got[s]["error"] and "regularMarketPrice" not in got[s] for s in wanted[1:])
    assert sum(bool(got[s].get("unknown")) for s in wanted[1:]) == 3  # only what Yahoo confirmed

    for _ in range(6):
        _age_cache(61)
        data_source.get_quotes(wanted[1:])
    yahoo.calls.clear()
    _age_cache(61)
    got = data_source.get_quotes(wanted[1:])["quotes"]
    assert yahoo.calls == [] and all(q["unknown"] for q in got.values())

    _age_cache(16 * 60)  # it may have listed since
    data_source.get_quotes(wanted[1:])
    assert yahoo.calls


@pytest.mark.parametrize("answers", [True, False])
def test_every_symbol_the_batch_leaves_out_gets_its_turn(yahoo, monkeypatch, answers):
    """The first three must not use up the three single tries on every call,
    whether their own quote works or keeps failing."""
    odd, real = [f"OD{i}" for i in range(6)], yahoo.get

    def get(url, params=None, timeout=15, headers=None):
        yahoo.unknown = set(odd) if url.endswith("/spark") else set()
        if not url.endswith("/spark") and not answers and url[-1] in "012":
            raise ValueError("an answer that can't be read")
        return real(url, params, timeout, headers)
    monkeypatch.setattr(data_source, "http_get", get)
    monkeypatch.setattr(data_source, "_BREAKER_THRESHOLD", 10**6)
    priced = set()
    for _ in range(3):
        got = data_source.get_quotes(odd)["quotes"]
        priced |= {s for s in odd if "regularMarketPrice" in got[s]}
        _age_cache(61)
    assert priced == set(odd if answers else odd[3:])


def test_a_batch_of_only_unknown_symbols_is_not_an_outage(yahoo):
    yahoo.unknown = {"ZZZQQ"}
    q = data_source.get_quotes(["ZZZQQ"])["quotes"]["ZZZQQ"]
    assert q["unknown"] is True and "unavailable" not in q["error"]


def test_the_queue_gives_up_instead_of_holding_every_thread(monkeypatch):
    waits = []
    monkeypatch.setattr(data_source, "_last_call", {"ts": 0.0})
    monkeypatch.setattr(data_source.time, "sleep", waits.append)
    served = 0
    with pytest.raises(RuntimeError, match="busy"):
        for _ in range(40):
            data_source._throttled(lambda: None)
            served += 1
    assert 2 <= served <= 8 and max(waits) <= 8


def test_a_full_queue_is_not_counted_as_a_yahoo_failure(yahoo, monkeypatch):
    monkeypatch.setattr(data_source, "_MIN_CALL_SPACING", 1.5)
    monkeypatch.setattr(data_source, "_last_call", {"ts": time.time() + 60})
    # Cooldown over: this call is the breaker's one probe, and must hand it back.
    data_source._breaker.update(failures=data_source._BREAKER_THRESHOLD, opened_at=0.0)
    with pytest.raises(RuntimeError, match="busy"):
        data_source._get_json("https://yahoo.example/spark", {"symbols": "AAPL", "interval": "1d"})
    assert data_source._breaker["failures"] == data_source._BREAKER_THRESHOLD
    assert data_source._breaker["probing"] is False


def test_a_yahoo_outage_is_in_the_log_with_its_cause_even_when_the_route_answers(client, yahoo, caplog):
    """Quotes, the overview and the pulse fall back to old data with a 200, so the log is the only sign."""
    yahoo.down = True
    for _ in range(3):
        assert client.get("/api/quotes?symbols=SECRETHOLDING.NS", headers=auth()).status_code == 200
    lines = [r.getMessage() for r in caplog.records if r.name == "data_source"]
    assert len(lines) == 1 and "Yahoo" in lines[0] and "ConnectionError" in lines[0], lines
    assert "SECRETHOLDING" not in caplog.text
    caplog.clear()
    data_source.get_history("SECRETHOLDING.NS")
    assert [r for r in caplog.records if r.name == "data_source"]  # another kind of call has its own line


def _refusal(status, url="https://yahoo.example/finance/chart/AAPL"):
    r = requests.Response()
    r.status_code, r.url = status, url
    return r


def test_the_address_in_a_yahoo_error_stays_out_of_the_log(yahoo, monkeypatch, caplog):
    """A real refusal quotes the address it was for, and that names the symbol."""
    monkeypatch.setattr(data_source, "http_get", lambda url, *a, **kw: _refusal(500, url))
    data_source.get_history("SECRETHOLDING.NS")
    assert "Yahoo chart failed: HTTPError 500" in caplog.text and "SECRETHOLDING" not in caplog.text


def test_yfinance_does_not_log_the_symbol_either(monkeypatch, caplog):
    """The real yfinance, which writes a line of its own. The tests' dead proxy is the outage."""
    for name, value in {"_mem_cache": {}, "_disk_cache": {}, "_save_disk": lambda snapshot: None, "_MIN_CALL_SPACING": 0,
                        "_breaker": {"failures": 0, "opened_at": 0.0, "probing": False}, "_noted": {}}.items():
        monkeypatch.setattr(data_source, name, value)
    assert data_source.get_history("SECRETHOLDING.NS").empty
    assert "Yahoo chart failed" in caplog.text and "SECRETHOLDING" not in caplog.text


@pytest.mark.parametrize("status,counts", [(400, 0), (404, 0), (422, 0), (429, 1), (500, 1), (503, 1)])
def test_only_a_yahoo_that_is_down_or_refuses_everybody_counts_for_the_breaker(yahoo, monkeypatch, status, counts):
    monkeypatch.setattr(data_source, "http_get", lambda *a, **kw: _refusal(status))
    with pytest.raises(requests.HTTPError):
        data_source._get_json("https://yahoo.example/finance/chart/AAPL")
    assert data_source._breaker["failures"] == counts


def test_an_answer_in_a_new_shape_is_in_the_log(yahoo, caplog, monkeypatch):
    monkeypatch.setattr(data_source, "_get_json", lambda *a, **kw: {"renamed": []})
    assert data_source.get_ohlc("AAPL") == []
    assert "KeyError" in caplog.text and "chart" in caplog.text


@pytest.mark.parametrize("ask", [
    lambda: data_source.get_quote("AAPL"),
    lambda: data_source.get_history("AAPL"),
    lambda: data_source.get_ohlc("AAPL"),
    lambda: data_source.get_json_cached("some key", "https://yahoo.example/x", {"interval": "1d"}),
    lambda: pulse_engine._quotes([("^GSPC", "S&P 500")]),
    lambda: movers_engine.get_moves("us"),
])
def test_callers_that_waited_for_a_failed_call_do_not_try_again_one_by_one(yahoo, monkeypatch, ask):
    """When Yahoo hangs, ten people opening the same page wait once, not ten times in a row."""
    sent = []

    def hang(*a, **kw):
        sent.append(a)
        time.sleep(0.1)
        raise requests.ConnectTimeout("no answer")
    monkeypatch.setattr(data_source, "http_get", hang)
    monkeypatch.setattr(data_source, "_BREAKER_THRESHOLD", 1000)  # the breaker is not what stops them
    ask()
    alone = len(sent)
    sent.clear()
    callers = [threading.Thread(target=ask) for _ in range(10)]
    started = time.monotonic()
    for c in callers:
        c.start()
    for c in callers:
        c.join()
    assert len(sent) <= 2 * alone  # a caller that arrived just after the failure may ask once more
    assert time.monotonic() - started < 0.1 * alone * 4
    sent.clear()
    ask()
    assert len(sent) == alone  # and the next one, later, does try again


@pytest.mark.parametrize("ask", [
    lambda: "regularMarketPrice" in data_source.get_quote("AAPL"),
    lambda: len(data_source.get_history("AAPL")),
    lambda: data_source.get_ohlc("AAPL"),
    lambda: data_source.get_json_cached("some key", "https://yahoo.example/x", {"interval": "1d"}),
    lambda: pulse_engine._quotes([("^GSPC", "S&P 500")])[0],
    lambda: movers_engine.get_moves("us")["moves"],
])
def test_a_call_that_hung_before_i_asked_does_not_answer_for_me(yahoo, monkeypatch, ask):
    """Yahoo drops one call and works again. Somebody who asks after that must get data."""
    sent, give_up, got = threading.Event(), threading.Event(), []

    def get(url, *a, **kw):
        if threading.current_thread() is unlucky:
            sent.set()
            give_up.wait(5)
            raise requests.ConnectTimeout("no answer")
        return yahoo.get(url, *a, **kw)
    monkeypatch.setattr(data_source, "http_get", get)
    unlucky, later = threading.Thread(target=ask), threading.Thread(target=lambda: got.append(ask()))
    unlucky.start()
    assert sent.wait(5)
    later.start()
    time.sleep(0.1)  # until it waits for the call that hangs
    give_up.set()
    unlucky.join(5), later.join(5)
    assert got and got[0]


def test_quote_route_says_unknown_or_unavailable(client, yahoo):
    yahoo.unknown = {"ZZZQQ"}
    r = client.get("/api/quote?symbol=ZZZQQ", headers=auth())
    assert r.status_code == 404 and "ZZZQQ" in r.json()["error"]
    assert client.get("/api/fx?pair=USDINR", headers=auth()).status_code == 200
    yahoo.down = True
    r = client.get("/api/quote?symbol=MSFT", headers=auth())
    # No connection at all, so nobody limited anything.
    assert r.status_code == 503 and r.json()["error"] == "Market data is unavailable right now. Try again in a minute."


# ------------------------------------------------------ old prices are old ---

def test_when_yahoo_fails_the_last_quote_is_marked_stale(yahoo):
    assert "stale" not in data_source.get_quote("RELIANCE.NS")
    _age_cache(3 * DAY)
    yahoo.down = True
    q = data_source.get_quote("RELIANCE.NS")
    assert q["regularMarketPrice"] == 110.0 and q["stale"] is True


@pytest.mark.parametrize("days,stale", [(884, True), (4.7, False)])  # 4.7: the longest holiday weekend
def test_a_price_yahoo_stopped_updating_is_marked_stale(yahoo, days, stale):
    """Yahoo still answers BEWLTD.NS, a dead SME listing, with a July 2024 price."""
    last = int(time.time() - days * DAY)
    yahoo.stamps = [last - DAY, last]
    assert bool(data_source.get_quote("BEWLTD.NS").get("stale")) is stale
    assert bool(data_source.get_quotes(["DEAD.NS"])["quotes"]["DEAD.NS"].get("stale")) is stale


@needs_db
def test_an_order_is_refused_on_an_old_price(client, user, yahoo):
    client.post("/api/me/onboarding", headers=auth(user), json={
        "base_currency": "INR", "markets": ["india"], "starting_cash": "10000"})
    account = client.get("/api/accounts", headers=auth(user)).json()["accounts"][0]["id"]

    def order():
        return client.post(f"/api/accounts/{account}/orders", headers=auth(user), json={
            "symbol": "RELIANCE.NS", "side": "buy", "quantity": "1", "client_order_id": str(uuid.uuid4())})
    assert order().status_code == 201
    _age_cache(3 * DAY)
    yahoo.down = True
    assert order().status_code == 503


@pytest.mark.parametrize("symbol,currency", [("RELIANCE.NS", "INR"), ("AAPL", "USD"), ("USDINR=X", "INR"),
                                             ("VOD.L", None)])
def test_a_price_from_history_keeps_its_currency(yahoo, symbol, currency):
    data_source.get_history(symbol, "1y")
    yahoo.down = True
    q = data_source.get_quote(symbol)
    assert q["stale"] is True and q["currency"] == currency


@pytest.mark.parametrize("symbol,currency", [("RELIANCE.NS", "INR"), ("AAPL", "USD"), ("VOD.L", None)])
def test_a_live_price_without_a_currency_is_not_called_dollars(yahoo, symbol, currency):
    yahoo.meta = {"currency": None}
    assert data_source.get_quote(symbol)["currency"] == currency
    assert data_source.get_quotes([symbol])["quotes"][symbol]["currency"] == currency


# ------------------------------------------------------------------ alerts ---

def _alert(client, user, symbol, threshold, kind="price_above"):
    r = client.post("/api/alerts", headers=auth(user), json={"symbol": symbol, "kind": kind, "threshold": threshold})
    assert r.status_code == 201, r.text
    return r.json()["id"]


@needs_db
def test_fifty_alerts_are_checked_with_three_calls(client, user, yahoo):
    for i in range(50):
        _alert(client, user, f"S{i}", "105")
    data_source._disk_cache.clear(), data_source._mem_cache.clear(), yahoo.calls.clear()
    alerts.evaluate(user, force=True)
    assert len(yahoo.calls) == 3
    assert len(client.get("/api/alerts/firings?limit=100", headers=auth(user)).json()["firings"]) == 50


@needs_db
def test_an_old_or_missing_quote_never_fires_an_alert(client, user, yahoo):
    _alert(client, user, "AAPL", "105")
    _alert(client, user, "ZZZQQ", "105")
    data_source.get_quotes(["AAPL"])
    _age_cache(3 * DAY)
    yahoo.down = True
    alerts.evaluate(user, force=True)
    rows = client.get("/api/alerts", headers=auth(user)).json()["alerts"]
    assert {r["status"] for r in rows} == {"active"} and {r["last_checked_at"] for r in rows} == {None}


@needs_db
def test_a_second_check_is_skipped_while_one_is_running(client, user, yahoo, monkeypatch):
    _alert(client, user, "AAPL", "500")
    started, go, checks = threading.Event(), threading.Event(), []

    def slow(symbols):
        checks.append(symbols)
        started.set()
        go.wait(5)
        return {"quotes": {}, "closes": {}}
    monkeypatch.setattr(data_source, "get_quotes", slow)
    first = threading.Thread(target=alerts.evaluate, args=(user,), kwargs={"force": True})
    first.start()
    try:
        assert started.wait(5)
        go_early = threading.Timer(0.5, go.set)  # so a second check can't hang the test
        go_early.start()
        alerts.evaluate(user, force=True)
        assert len(checks) == 1
    finally:
        go.set()
        first.join()


@needs_db
def test_history_keeps_the_level_that_was_crossed(client, user, yahoo):
    alert_id = _alert(client, user, "AAPL", "105")
    alerts.evaluate(user, force=True)
    client.patch(f"/api/alerts/{alert_id}", headers=auth(user), json={"status": "active", "threshold": "160"})
    firing = client.get("/api/alerts/firings", headers=auth(user)).json()["firings"][0]
    assert (firing["threshold"], firing["kind"]) == ("105", "price_above")


def test_firing_works_before_the_migration_ran(yahoo, monkeypatch):
    """Code ships before the owner runs 0009: the old insert is used then."""
    import contextlib

    import psycopg
    sql = []

    class Conn:
        def execute(self, query, params=()):
            sql.append(query)
            if query.startswith("insert into alert_firings") and "threshold" in query:
                raise psycopg.errors.UndefinedColumn("no such column")
            return self

        def fetchall(self):
            return [{"id": uuid.uuid4(), "symbol": "AAPL", "kind": "price_above", "threshold": Decimal("1")}]

        def fetchone(self):
            return {"id": 1}

        def transaction(self):
            return contextlib.nullcontext()
    monkeypatch.setattr(db, "user_tx", lambda user_id: contextlib.nullcontext(Conn()))
    monkeypatch.setattr(data_source, "get_quotes",
                        lambda symbols: {"quotes": {s: {"regularMarketPrice": 5.0} for s in symbols}, "closes": {}})
    alerts.evaluate("user_t_old_schema", force=True)
    inserts = [q for q in sql if q.startswith("insert into alert_firings")]
    assert len(inserts) == 2 and "threshold" not in inserts[1]


# ------------------------------------------------------------------ charts ---

def test_the_weekly_chart_asks_for_real_weekly_bars(client, yahoo):
    r = client.get("/api/chart?symbol=AAPL&interval=1wk&range=max", headers=auth())
    assert r.status_code == 200 and r.json()["count"] == 2
    assert "range" not in yahoo.calls[-1][1] and yahoo.calls[-1][1]["period1"] == 0


def test_bars_of_another_size_are_an_error_not_a_chart(client, yahoo):
    yahoo.meta = {"dataGranularity": "3mo"}
    r = client.get("/api/chart?symbol=AAPL&interval=1wk&range=10y", headers=auth())
    assert r.status_code == 503 and "quotes" not in r.json()


def test_an_hour_is_an_hour_and_the_chart_names_its_time_zone(client, yahoo):
    body = client.get("/api/chart?symbol=RELIANCE.NS&interval=60m&range=1mo", headers=auth()).json()
    assert body["quotes"][-1]["time"] == OPEN  # still a UTC timestamp
    assert body["exchange_timezone"] == "Asia/Kolkata"


def test_a_chart_of_an_unknown_symbol_is_a_404(client, yahoo):
    yahoo.unknown = {"ZZZQQ"}
    assert client.get("/api/chart?symbol=ZZZQQ", headers=auth()).status_code == 404


def test_daily_bars_are_dated_in_the_exchanges_own_time_zone(client, yahoo):
    # Two USDINR days around the end of British summer time, as Yahoo sends them.
    yahoo.stamps = [_stamp(2026, 10, 22, 23), _stamp(2026, 10, 26)]  # Fri 23 Oct 00:00 BST, Mon 26 Oct 00:00 GMT
    yahoo.meta = {"exchangeTimezoneName": "Europe/London", "gmtoffset": 0}
    closes = data_source.get_close_series("USDINR=X", "1y")
    assert [d.date().isoformat() for d in closes.index] == ["2026-10-23", "2026-10-26"]
    chart = client.get("/api/chart?symbol=USDINR=X", headers=auth()).json()
    assert [q["time"] for q in chart["quotes"]] == ["2026-10-23", "2026-10-26"]


# ----------------------------------------------------------------- landing ---

# ------------------------------------------------------------ performance ---

def _bought(symbol, currency="USD"):
    when = datetime.fromtimestamp(OPEN - DAY, timezone.utc)
    return {"symbol": symbol, "side": "buy", "quantity": Decimal(100), "price": Decimal(50), "currency": currency,
            "fx_rate": Decimal(1), "fee": Decimal(0), "filled_at": when}


def _worth(*fills, currency="USD"):
    account = {"currency": currency, "starting_cash": Decimal(100_000), "created_at": datetime.fromtimestamp(OPEN - 9 * DAY, timezone.utc)}
    end = datetime.fromtimestamp(OPEN, timezone.utc).date()
    return performance.paper_values(account, list(fills), end, end)[1][-1]


@pytest.mark.parametrize("fault", ["down", "busy"])
def test_past_prices_that_failed_to_load_are_not_replaced_by_the_price_paid(yahoo, monkeypatch, fault):
    """100 bought at 50 are worth 11,000 at 110. Valued at what was paid, the chart would be flat."""
    assert _worth(_bought("AAPL")) == 106_000
    data_source._mem_cache.clear()
    data_source._disk_cache.clear()
    if fault == "down":
        yahoo.down = True
    else:
        monkeypatch.setattr(data_source, "_throttled", lambda fn: (_ for _ in ()).throw(data_source.UpstreamBusyError("busy")))
    with pytest.raises(errors.Unavailable, match="AAPL"):
        _worth(_bought("AAPL"))


def test_a_share_yahoo_has_no_history_for_keeps_the_price_paid(yahoo):
    yahoo.unknown = {"GONE.NS"}
    assert _worth(_bought("GONE.NS")) == 100_000


@pytest.mark.parametrize("answer", ["no days", 400, 422])
def test_an_answer_without_prices_is_not_a_failed_load(yahoo, monkeypatch, answer):
    """Asking again changes nothing, so it must not stop the chart for good."""
    if answer == "no days":
        yahoo.stamps = [OPEN]
        monkeypatch.setattr(yahoo, "_node", lambda *a: {"meta": {}, "timestamp": [], "indicators": {"quote": [{}]}})
    else:
        monkeypatch.setattr(data_source, "http_get", lambda *a, **kw: _refusal(answer))
    assert data_source.get_history("SUSPENDED.NS", strict=True).empty
    assert _worth(_bought("SUSPENDED.NS")) == 100_000


@pytest.mark.parametrize("lost,currency", [("OLD", "USD"), ("INRUSD=X", "INR")])
def test_a_share_sold_before_the_period_cannot_stop_the_chart(yahoo, monkeypatch, lost, currency):
    """No day shown needs its price or its exchange rate, so neither is asked for."""
    def get(url, *a, **kw):
        if url.endswith(lost):
            raise requests.ConnectTimeout("no answer")
        return yahoo.get(url, *a, **kw)
    monkeypatch.setattr(data_source, "http_get", get)

    def fill(side, quantity):
        return {**_bought("OLD", currency), "side": side, "quantity": Decimal(quantity),
                "filled_at": datetime.fromtimestamp(OPEN - 5 * DAY, timezone.utc)}
    # In parts, because 0.1 + 0.2 - 0.3 leaves a crumb when it isn't exact.
    sold = [fill("buy", "0.1"), fill("buy", "0.2"), fill("sell", "0.3")]
    assert _worth(*sold, _bought("AAPL")) == pytest.approx(_worth(_bought("AAPL")))


def test_an_index_that_did_not_load_leaves_the_chart(yahoo):
    yahoo.down = True
    today = datetime.fromtimestamp(OPEN, timezone.utc).date()
    assert performance.benchmark("USD", [today], today) is None


@needs_db
def test_a_chart_that_is_refused_does_not_name_the_holding_in_the_log(client, user, yahoo, caplog):
    client.post("/api/me/onboarding", headers=auth(user), json={
        "base_currency": "INR", "markets": ["india"], "starting_cash": "10000"})
    account = client.get("/api/accounts", headers=auth(user)).json()["accounts"][0]["id"]
    r = client.post(f"/api/accounts/{account}/orders", headers=auth(user), json={
        "symbol": "SECRETHOLDING.NS", "side": "buy", "quantity": "1", "client_order_id": str(uuid.uuid4())})
    assert r.status_code == 201, r.text
    data_source._disk_cache.clear(), data_source._mem_cache.clear()
    yahoo.down = True
    r = client.get(f"/api/accounts/{account}/performance", headers=auth(user))
    assert r.status_code == 503 and "SECRETHOLDING.NS" in r.json()["error"]  # the owner may read it
    assert "HistoryFailed" in caplog.text and "SECRETHOLDING" not in caplog.text


def test_a_london_share_in_pence_needs_to_know_it_is_in_pence(yahoo, monkeypatch):
    """100 bought at 0.50 pounds are worth 110 pounds at 110 pence, never 11,000."""
    yahoo.meta = {"currency": "GBp"}
    fill = {**_bought("VOD.L", "GBP"), "price": Decimal("0.5")}
    assert _worth(fill, currency="GBP") == pytest.approx(100_060)
    monkeypatch.setattr(data_source, "get_quote", lambda s: {"error": "unavailable"})
    with pytest.raises(errors.Unavailable, match="VOD.L"):
        _worth(fill, currency="GBP")


def test_only_listings_that_may_be_in_pence_cost_a_second_call(yahoo):
    _worth(_bought("AAPL"), _bought("MSFT"))
    assert len(yahoo.calls) == 2


def test_a_missing_exchange_rate_history_is_said_too(yahoo, monkeypatch):
    known = yahoo.get
    monkeypatch.setattr(data_source, "http_get", lambda url, *a, **kw: known(url, *a, **kw) if "=X" not in url
                        else (_ for _ in ()).throw(requests.ConnectionError("down")))
    with pytest.raises(errors.Unavailable, match="USD to INR"):
        _worth(_bought("AAPL"), currency="INR")


def test_landing_callers_never_wait_for_a_build(client, monkeypatch):
    started, go = threading.Event(), threading.Event()

    def slow_build():
        started.set()
        go.wait(5)
        return {"generated_at": "new"}
    monkeypatch.setattr(public, "_build", slow_build)
    monkeypatch.setattr(public, "_snapshot", (time.monotonic() - 2 * public.TTL, {"generated_at": "old"}))
    builder = threading.Thread(target=client.get, args=("/api/public/landing",))
    builder.start()
    release = threading.Timer(1.5, go.set)
    release.start()
    try:
        assert started.wait(5)
        before = time.monotonic()
        r = client.get("/api/public/landing")
        assert r.json() == {"generated_at": "old"} and time.monotonic() - before < 1

        monkeypatch.setattr(public, "_snapshot", None)  # nothing to hand out yet
        r = client.get("/api/public/landing")
        assert r.status_code == 503 and r.headers["retry-after"]
    finally:
        go.set()
        builder.join()
    assert client.get("/api/public/landing").json() == {"generated_at": "new"}


def test_landing_never_starts_the_movers_scan(client, yahoo, monkeypatch):
    monkeypatch.setattr(public, "_snapshot", None)
    monkeypatch.setattr(pulse_engine, "_quotes", lambda pairs: (
        [{"symbol": s, "name": n, "price": 1.0, "change": 1.0, "change_pct": 1.0, "as_of": "t"} for s, n in pairs], []))
    scans = []

    def scan(scope, limit):
        scans.append(scope)
        return {"priced": 0}
    monkeypatch.setattr(movers_engine, "get_movers", scan)
    body = client.get("/api/public/landing").json()
    assert scans == [] and body["india"]["breadth"]["universe"] == "NSE sector indices"
    pulse_engine.get_pulse("in")  # a signed-in page still does
    assert scans == ["nifty500"]
