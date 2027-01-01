"""What the market routes do when Yahoo is slow, failing, or partly missing:
no call while the breaker is open, no outage cached as an answer, and no price
stamped with a time it didn't trade at. Yahoo and yfinance are the only things
replaced here."""
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pandas as pd
import pytest
import requests
from yfinance.exceptions import YFRateLimitError, YFTzMissingError

import ai_assistant
import data_source
import deep_analysis
import ml_models
import movers_engine
import pulse_engine
import quant_models
from conftest import auth
from flint_api.routers import public
from test_market_client import DAY, OPEN, _age_cache, _refusal, yahoo  # noqa: F401 (yahoo is a fixture)

CLOSE = OPEN + 6 * 3600 + 26 * 60  # 15:41 in Mumbai, when Yahoo stamps the closing print


def _iso(ts):
    return datetime.fromtimestamp(ts, timezone.utc).isoformat()


@pytest.fixture(autouse=True)
def flat_spark(monkeypatch, yahoo):  # noqa: F811
    """Yahoo's v8 spark: the same bars as v7, keyed by symbol, without the price's time."""
    def get(url, params=None, **kw):
        resp = yahoo.get(url, params, **kw)
        if "/v8/finance/spark" in url and resp.status_code == 200:
            nodes = {r["symbol"]: r["response"][0] for r in resp.json()["spark"]["result"]}
            flat = {s: {"symbol": s, "timestamp": n["timestamp"], "close": n["indicators"]["quote"][0]["close"],
                        **{k: v for k, v in n["meta"].items() if k.startswith(("fullday", "chartPrev"))}}
                    for s, n in nodes.items()}
            resp.json = lambda: flat
        return resp
    monkeypatch.setattr(data_source, "http_get", get)


@pytest.fixture()
def yf_answers(monkeypatch, yahoo):  # noqa: F811
    """yfinance, counted per request. Set `answer` to a value, or an exception to raise."""
    class Fake:
        calls, answer = [], None

        def _ask(self, what):
            self.calls.append(what)
            if isinstance(self.answer, Exception):
                raise self.answer
            return self.answer

        info = property(lambda self: self._ask("info"))
        calendar = property(lambda self: self._ask("calendar"))

        def history(self, period):
            return self._ask("history")
    fake = Fake()
    fake.calls = []
    monkeypatch.setattr(data_source.yf, "Ticker", lambda symbol: fake)
    return fake


# ----------------------------------------------------------------- breaker ---

@pytest.mark.parametrize("read", [data_source.get_history, data_source.get_quote, data_source.get_sector,
                                  data_source.get_company_profile])
def test_an_open_breaker_stops_yfinance_too(yahoo, yf_answers, read):  # noqa: F811
    data_source._breaker.update(failures=data_source._BREAKER_THRESHOLD, opened_at=time.time())
    read("AAPL")
    assert yahoo.calls == [] and yf_answers.calls == []


def test_an_open_breaker_still_serves_the_cached_history(yahoo, yf_answers):  # noqa: F811
    data_source.get_history("AAPL")
    _age_cache(DAY)
    data_source._breaker.update(failures=data_source._BREAKER_THRESHOLD, opened_at=time.time())
    assert list(data_source.get_history("AAPL")["Close"]) == [100.0, 110.0]
    assert yf_answers.calls == []


@pytest.mark.parametrize("error", [YFRateLimitError(), requests.ConnectionError("down")])
def test_yfinance_failures_open_the_breaker(yf_answers, error):
    yf_answers.answer = error
    for i in range(data_source._BREAKER_THRESHOLD + 3):
        data_source.get_sector(f"S{i}")
    assert len(yf_answers.calls) == data_source._BREAKER_THRESHOLD


@pytest.mark.parametrize("answer", [{}, YFTzMissingError("ZZZQQ"), KeyError("calendarEvents")])
def test_one_symbol_without_data_is_not_a_yahoo_failure(yf_answers, answer):
    yf_answers.answer = answer
    for i in range(data_source._BREAKER_THRESHOLD + 3):
        data_source.get_sector(f"S{i}")
    assert data_source._breaker["failures"] == 0


def test_an_empty_yfinance_answer_does_not_hide_a_yahoo_failure(yahoo, yf_answers):  # noqa: F811
    """yfinance turns most of its own failures into an empty table."""
    yahoo.down, yf_answers.answer = True, pd.DataFrame()
    data_source.get_history("AAPL")
    data_source.get_history("MSFT")
    assert data_source._breaker["failures"] == 2


@pytest.mark.parametrize("engine", [quant_models.get_quant_signals, ml_models.get_ml_insights,
                                    ml_models.get_advanced_signals, deep_analysis.get_technical_structure])
def test_an_outage_is_not_told_as_a_short_history(yahoo, engine):  # noqa: F811
    yahoo.down = True
    lost = engine("AAPL")
    assert "Try again" in lost["error"] and "enough" not in lost["error"] and lost["failed"]
    yahoo.down = False
    data_source._breaker["failures"] = 0
    short = engine("MSFT")  # two days of prices, so asking again changes nothing
    assert "isn't enough price history" in short["error"] and "failed" not in short


@pytest.mark.parametrize("answer", [{"sector": "Technology"}, KeyError("x")])
def test_yfinance_hands_the_breakers_probe_back(yf_answers, answer):
    data_source._breaker.update(failures=data_source._BREAKER_THRESHOLD, opened_at=0.0)  # cooldown over
    yf_answers.answer = answer
    data_source.get_sector("AAPL")
    assert yf_answers.calls == ["info"] and data_source._breaker["probing"] is False


# ------------------------------------------------------------------ search ---

def _search_answer(monkeypatch, status=200):
    calls = []

    def get(url, params=None, timeout=15, headers=None):
        calls.append(params)
        resp = requests.Response()
        resp.status_code = status
        resp._content = b'{"quotes": [{"symbol": "TCS.NS", "shortname": "TCS", "score": 1}]}' if status == 200 else b"no"
        return resp
    monkeypatch.setattr(data_source, "http_get", get)
    return calls


def test_the_same_search_asks_yahoo_once(client, yahoo, monkeypatch):  # noqa: F811
    calls = _search_answer(monkeypatch)
    first = client.get("/api/search?q=Tata%20%20Con", headers=auth())
    again = client.get("/api/search?q=%20tata%20con", headers=auth())
    assert first.json() == again.json() == {"quotes": [{"symbol": "TCS.NS", "shortname": "TCS"}]}
    assert len(calls) == 1
    _age_cache(601)
    client.get("/api/search?q=tata%20con", headers=auth())
    assert len(calls) == 2


def test_search_says_so_when_yahoo_fails(client, yahoo, monkeypatch):  # noqa: F811
    _search_answer(monkeypatch, status=429)
    r = client.get("/api/search?q=tata", headers=auth())
    assert r.status_code == 503 and "no-store" in r.headers["cache-control"]
    assert r.json()["error"] == "Search is unavailable right now. Try again in a moment."


def test_a_blank_search_finds_nothing_and_asks_nobody(client, yahoo, monkeypatch):  # noqa: F811
    calls = _search_answer(monkeypatch, status=400)
    r = client.get("/api/search?q=%20", headers=auth())
    assert r.status_code == 200 and r.json() == {"quotes": []} and calls == []


def test_typing_does_not_wait_in_the_yahoo_queue(client, yahoo, monkeypatch):  # noqa: F811
    """The search box asks again after each letter. In the queue, the full word was refused."""
    _search_answer(monkeypatch)
    monkeypatch.setattr(data_source, "_MIN_CALL_SPACING", 1.5)
    start = time.monotonic()
    answers = [client.get(f"/api/search?q={'reliance'[:n]}", headers=auth()).status_code for n in range(2, 9)]
    assert answers == [200] * 7 and time.monotonic() - start < 6  # seven turns in the queue take nine seconds


def test_search_asks_nothing_while_the_breaker_is_open(client, yahoo, monkeypatch):  # noqa: F811
    calls = _search_answer(monkeypatch)
    data_source._breaker.update(failures=5, opened_at=time.time())
    assert client.get("/api/search?q=tata", headers=auth()).status_code == 503 and calls == []


def test_a_failing_search_does_not_stop_the_prices(yahoo, monkeypatch):  # noqa: F811
    """Yahoo can refuse one and not the other, and one page may look up several companies at once."""
    real, sent = data_source.http_get, []

    def get(url, params=None, **kw):
        if not url.endswith("/search"):
            return real(url, params, **kw)
        sent.append(params["q"])
        return _refusal(429)
    monkeypatch.setattr(data_source, "http_get", get)

    def search(q):
        return data_source.get_json_cached(q, "https://yahoo.example/v1/finance/search", {"q": q}, spaced=False)

    def price(symbol):
        return data_source.get_quotes([symbol])["quotes"][symbol].get("regularMarketPrice")
    assert [search(f"S{i}") for i in range(8)] == [None] * 8
    assert len(sent) == data_source._BREAKER_THRESHOLD  # it still stops asking for what fails
    assert price("AAPL") == 110.0
    # After an outage of the prices, the one call that tries them again is not a search.
    data_source._breaker.update(failures=data_source._BREAKER_THRESHOLD, opened_at=0.0)
    search("S9")
    assert price("MSFT") == 110.0


@pytest.mark.parametrize("path", ["/api/trending", "/api/market-overview", "/api/quote?symbol=AAPL"])
def test_an_outage_is_never_cached(client, yahoo, path):  # noqa: F811
    yahoo.down = True
    assert "no-store" in client.get(path, headers=auth()).headers["cache-control"]


def test_a_lost_overview_is_a_failure_not_an_answer(client, yahoo):  # noqa: F811
    """It answered 200 with an error inside, which took the place of the good numbers on screen."""
    yahoo.down = True
    r = client.get("/api/market-overview", headers=auth())
    assert r.status_code == 503 and r.json()["error"] == "We couldn't load US prices right now. Try again in a minute."


def test_a_good_overview_is_still_cached(client):
    r = client.get("/api/market-overview", headers=auth())
    assert r.json()["top_gainers"] and r.headers["cache-control"] == "private, max-age=120"


# --------------------------------------------------------- time of a price ---

def test_a_pulse_price_carries_the_time_it_traded(yahoo):  # noqa: F811
    yahoo.meta = {"regularMarketTime": CLOSE}
    p = pulse_engine.get_pulse("in", scan=False)
    assert {r["as_of"] for r in p["indices"] + p["sectors"]} == {_iso(CLOSE)}


def test_the_price_and_its_time_are_from_the_same_session(yahoo):  # noqa: F811
    """23 Dec 2026, hours after the close: Yahoo's last NSE bar had no close yet,
    so the day before's close was shown under today's date."""
    yahoo.stamps = [OPEN - 2 * DAY, OPEN - DAY, OPEN]
    yahoo.price, yahoo.meta = None, {"regularMarketPrice": 110.0, "regularMarketTime": CLOSE}
    row = pulse_engine.get_pulse("in", scan=False)["indices"][0]
    assert (row["price"], row["change"], row["change_pct"], row["as_of"]) == (110.0, 10.0, 10.0, _iso(CLOSE))
    assert row["spark"] == [100.0, 100.0, 110.0]


def test_a_single_bar_is_compared_with_yesterday_not_last_month(yahoo):  # noqa: F811
    """chartPreviousClose is the close before the whole month that was asked for."""
    yahoo.stamps = [OPEN]
    yahoo.meta = {"chartPreviousClose": 55.0, "fulldayPrice": 110.0, "fulldayChange": 10.0,
                  "fulldayChangePercent": 10.0}
    assert data_source.get_quotes(["^CNXIT"])["quotes"]["^CNXIT"]["previousClose"] == 100.0
    assert pulse_engine.get_pulse("in", scan=False)["indices"][0]["change_pct"] == 10.0


def test_a_price_without_a_previous_close_is_missing_not_unchanged(yahoo):  # noqa: F811
    yahoo.stamps = [OPEN]
    p = pulse_engine.get_pulse("in", scan=False)
    assert "error" in p


@pytest.mark.parametrize("read,calls", [
    (lambda: pulse_engine.get_pulse("us")["indices"], 1),
    (lambda: movers_engine.get_moves("us")["moves"], 3),  # 48 companies, 20 to a call
])
def test_home_pages_opened_together_share_their_calls(yahoo, monkeypatch, read, calls):  # noqa: F811
    """Each call waits its turn, so a call per page fills the queue and the rest get an error."""
    real, together = data_source.http_get, threading.Barrier(8)

    def slow(url, params=None, **kw):
        time.sleep(0.1)
        return real(url, params, **kw)
    monkeypatch.setattr(data_source, "http_get", slow)

    def page(_):
        together.wait()
        return read()
    with ThreadPoolExecutor(8) as pool:
        assert all(pool.map(page, range(8)))
    assert len(yahoo.calls) == calls


@pytest.mark.parametrize("read", [lambda: pulse_engine.get_pulse("us").get("indices"),
                                  lambda: movers_engine.get_moves("us")["moves"]])
def test_a_call_that_hangs_does_not_hold_everybody(yahoo, monkeypatch, read):  # noqa: F811
    """They wait in the threads that all routes share, and three calls that hang take 45 seconds."""
    flight, real = data_source._singleflight, data_source.http_get
    monkeypatch.setattr(data_source, "_singleflight", lambda key, patience=-1: flight(key, min(patience, 0.3)))
    sent, answer = threading.Event(), threading.Event()

    def hang(url, params=None, **kw):
        sent.set()
        answer.wait(3)
        return real(url, params, **kw)
    monkeypatch.setattr(data_source, "http_get", hang)
    with ThreadPoolExecutor(1) as somebody:
        first = somebody.submit(read)
        assert sent.wait(5)
        started = time.monotonic()
        assert not read() and time.monotonic() - started < 1.5
        answer.set()
        assert first.result() and read()  # the call itself went on, and answers whoever comes next


def test_a_call_that_is_only_slow_answers_everybody_who_waits(yahoo, monkeypatch):  # noqa: F811
    """Yahoo can take four seconds when all is well, and the queue before the call comes on top."""
    real, together = data_source.http_get, threading.Barrier(3)
    monkeypatch.setattr(data_source, "_MAX_QUEUE_WAIT", 0)

    def slow(url, params=None, **kw):
        time.sleep(3)
        return real(url, params, **kw)
    monkeypatch.setattr(data_source, "http_get", slow)

    def page(_):
        together.wait()
        return pulse_engine.get_pulse("us")
    with ThreadPoolExecutor(3) as pool:
        assert [p.get("error") for p in pool.map(page, range(3))] == [None] * 3
    assert len(yahoo.calls) == 1


# ----------------------------------------------------------------- landing ---

@pytest.fixture()
def landing(client, yahoo, monkeypatch):  # noqa: F811
    monkeypatch.setattr(public, "_snapshot", None)
    return lambda: client.get("/api/public/landing")


def _next_minute(monkeypatch):
    built, body = public._snapshot
    monkeypatch.setattr(public, "_snapshot", (built - 2 * public.TTL, body))


def test_a_cold_landing_takes_three_yahoo_calls(landing, yahoo):  # noqa: F811
    """One for each market, with the rate in both, and one for the companies."""
    r = landing()
    body = r.json()
    assert len(body["india"]["indices"]) == 4 and len(body["us"]["indices"]) == 5 and body["fx"]["rate"] == 110.0
    assert len(body["companies"]) == 12 and {c["change_pct"] for c in body["companies"]} == {10.0}
    asked = [params["symbols"].split(",") for _, params in yahoo.calls]
    assert len(asked) == 3 and asked[2] == [c["symbol"] for c in body["companies"]]
    assert all(len(symbols) <= 20 for symbols in asked)
    assert r.headers["cache-control"] == "public, s-maxage=60, stale-while-revalidate=86400"


def test_a_landing_outage_is_a_503_and_is_not_kept(landing, yahoo):  # noqa: F811
    yahoo.down = True
    r = landing()
    assert r.status_code == 503 and "no-store" in r.headers["cache-control"] and r.headers["retry-after"]
    assert public._snapshot is None
    yahoo.down = False
    data_source._breaker.update(failures=0)
    assert landing().status_code == 200  # the next visitor doesn't wait for the snapshot to expire


def test_an_outage_leaves_the_last_snapshot_alone(landing, yahoo, monkeypatch):  # noqa: F811
    landing()
    _next_minute(monkeypatch)
    before = public._snapshot
    data_source._disk_cache.clear(), data_source._mem_cache.clear()
    yahoo.down = True
    assert landing().status_code == 503 and public._snapshot is before


def test_a_part_that_fails_is_kept_with_its_own_time(landing, yahoo, monkeypatch):  # noqa: F811
    yahoo.meta = {"regularMarketTime": CLOSE - 3600}
    first = landing().json()
    _next_minute(monkeypatch)
    data_source._disk_cache.clear(), data_source._mem_cache.clear()
    yahoo.meta, real = {"regularMarketTime": CLOSE}, data_source.http_get

    def no_india(url, params=None, **kw):
        if "^NSEI" in (params or {}).get("symbols", ""):
            raise requests.ConnectionError("down")
        return real(url, params, **kw)
    monkeypatch.setattr(data_source, "http_get", no_india)
    body = landing().json()
    assert body["india"] == first["india"] and body["india"]["indices"][0]["as_of"] == _iso(CLOSE - 3600)
    assert body["us"]["indices"][0]["as_of"] == _iso(CLOSE)


def test_a_first_answer_with_a_part_missing_is_kept_for_a_minute_only(landing, yahoo, monkeypatch):  # noqa: F811
    """Vercel's CDN would otherwise hand out the gap for up to a day while it asks again."""
    real = pulse_engine.get_pulse
    monkeypatch.setattr(pulse_engine, "get_pulse",
                        lambda market, scan: {"error": "down"} if market == "us" else real(market, scan))
    r = landing()
    assert r.status_code == 200 and r.json()["us"] is None and r.json()["india"]["indices"]
    assert r.headers["cache-control"] == "public, s-maxage=60"


def test_a_kept_part_says_whether_its_market_is_open_now(landing, yahoo, monkeypatch):  # noqa: F811
    """Otherwise the afternoon's figures would still say open in the evening."""
    monkeypatch.setattr(pulse_engine, "session", lambda market: {"state": "open"})
    assert landing().json()["india"]["session"] == "open"
    _next_minute(monkeypatch)
    real = pulse_engine.get_pulse
    monkeypatch.setattr(pulse_engine, "session", lambda market: {"state": "closed"})
    monkeypatch.setattr(pulse_engine, "get_pulse",
                        lambda market, scan: {"error": "down"} if market == "in" else real(market, scan))
    body = landing().json()
    assert body["india"]["indices"] and body["india"]["session"] == body["us"]["session"] == "closed"


# ------------------------------------------------------------ small gaps ---

def test_a_price_read_a_moment_ago_is_used_when_the_batch_fails(yahoo):  # noqa: F811
    """An order reads its price alone. The positions that load right after it must not lose that price."""
    data_source.get_quote("AAPL")
    yahoo.down = True
    quote = data_source.get_quotes(["AAPL"])["quotes"]["AAPL"]
    assert quote["regularMarketPrice"] == 110.0 and not quote.get("stale")


def test_breadth_is_not_called_nifty_500_when_one_of_its_lists_is_missing(client, yahoo, monkeypatch):  # noqa: F811
    monkeypatch.setattr(movers_engine, "get_movers", lambda scope, limit: {
        "priced": 250, "scanned": 250, "coverage_pct": 100.0, "partial": False, "as_of": None,
        "breadth": {"advancing": 150, "declining": 90, "unchanged": 10}})
    assert pulse_engine.get_pulse("in")["breadth"]["universe"] == "NSE sector indices"


def test_a_question_does_not_wait_for_yahoo_while_the_breaker_is_open(yahoo, monkeypatch):  # noqa: F811
    asked = []
    monkeypatch.setattr(data_source, "http_get", lambda url, *a, **kw: asked.append(url))
    monkeypatch.setattr(ai_assistant.llm_router, "PRIMARY", "test")
    monkeypatch.setattr(ai_assistant.llm_router, "call_json", lambda prompt: {"companies": ["Infosys", "Google"]})
    data_source._breaker.update(failures=5, opened_at=time.time())
    assert ai_assistant._mentioned("compare infosys and google") == [] and asked == []
