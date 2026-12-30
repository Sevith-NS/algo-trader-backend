"""NSE lists and the movers scan: a hanging NSE never holds a request, and prices are parsed once."""
import json
import threading
import sys
import time

import pytest
import requests

import data_source
import levels_engine
import movers_engine
import nse_segments
import pulse_engine
import screener_engine
from test_market_client import _age_cache

GROWW = nse_segments._GROWW_INSTRUMENTS_URL
LISTS = {nse_segments._NSE_INDEX_URL.format(f=f): index for index, (f, _) in nse_segments.INDEX_FILES.items()}


class Reply:
    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        pass


def _list_csv(index):
    rows = [f"{index} Co {i},IT,{index.upper()}{i},EQ,INE{i}" for i in range(30)]
    return "Company Name,Industry,Symbol,Series,ISIN Code\n" + "\n".join(rows)


def _groww_csv():
    symbols = [f"{index.upper()}{i}" for index in nse_segments.INDEX_FILES for i in range(30)] + ["TINYCO"]
    return ("exchange,segment,series,trading_symbol,name,isin,lot_size,is_intraday,underlying_symbol\n"
            + "\n".join(f"NSE,CASH,EQ,{s},{s} Ltd,INE1,1,1," for s in symbols))


class Web:
    """NSE and Groww. `down` holds the ids that fail, after `delay` seconds."""

    def __init__(self):
        self.down, self.delay, self.calls, self.timeouts = set(), 0.0, [], []
        self.groww_gate = None

    def get(self, url, params=None, timeout=15, headers=None):
        name = "groww" if url == GROWW else LISTS[url]
        self.calls.append(name)
        if name != "groww":
            self.timeouts.append(timeout)
        if name in self.down:
            time.sleep(self.delay)
            raise requests.exceptions.ReadTimeout("stubbed hang")
        if name == "groww" and self.groww_gate:
            self.groww_gate.wait(2)
        return Reply(_groww_csv() if name == "groww" else _list_csv(name))


@pytest.fixture()
def web(monkeypatch, tmp_path):
    web = Web()
    monkeypatch.setattr(data_source, "http_get", web.get)
    monkeypatch.setattr(data_source, "CACHE_FILE", str(tmp_path / "market.json"))
    monkeypatch.setattr(data_source, "_mem_cache", {})
    monkeypatch.setattr(data_source, "_disk_cache", {})
    monkeypatch.setattr(nse_segments, "_SNAPSHOT_FILE", str(tmp_path / "segments.json"))
    monkeypatch.setattr(nse_segments, "_INSTRUMENTS_FILE", str(tmp_path / "groww.json"))
    monkeypatch.setattr(nse_segments, "_table", None)
    monkeypatch.setattr(nse_segments, "_instruments", None, raising=False)
    monkeypatch.setattr(nse_segments, "_retry_at", 0.0, raising=False)
    monkeypatch.setattr(nse_segments, "_asked", {}, raising=False)
    monkeypatch.setattr(movers_engine, "_parsed", {}, raising=False)
    screener_engine._dynamic_cache.clear()
    screener_engine._results.clear()
    levels_engine._results.clear()
    yield web
    screener_engine._dynamic_cache.clear()
    screener_engine._results.clear()
    levels_engine._results.clear()


def _later(monkeypatch, seconds):
    real = time.time
    monkeypatch.setattr(time, "time", lambda: real() + seconds)


# --------------------------------------------------------------- NSE lists ---

def test_hanging_nse_is_waited_for_once_not_five_times(web):
    web.down, web.delay = set(nse_segments.INDEX_FILES), 0.3
    start = time.monotonic()
    with pytest.raises(nse_segments.SegmentsUnavailableError):
        nse_segments.get_table()
    assert time.monotonic() - start < 0.9  # one after another they take 1.5
    assert max(web.timeouts) <= 5


def test_a_list_that_trickles_in_is_not_waited_for(web, monkeypatch):
    # A slow reply never trips the read timeout, so the whole wait has its own limit.
    monkeypatch.setattr(nse_segments, "_MAX_WAIT", 0.2, raising=False)
    web.down, web.delay = set(nse_segments.INDEX_FILES), 1.0
    start = time.monotonic()
    with pytest.raises(nse_segments.SegmentsUnavailableError):
        nse_segments.get_table()
    assert time.monotonic() - start < 0.8


def test_a_failure_is_remembered_for_ten_minutes(web, monkeypatch):
    web.down = set(nse_segments.INDEX_FILES)
    for _ in range(3):
        with pytest.raises(nse_segments.SegmentsUnavailableError):
            nse_segments.get_table()
    assert web.calls.count("nifty50") == 1
    web.down = set()
    _later(monkeypatch, 601)
    assert nse_segments.get_table()["counts"]["largecap"] == 60


def test_a_missing_list_is_asked_for_again(web, monkeypatch):
    web.down = {"midcap150"}
    assert nse_segments.get_table()["counts"]["midcap"] == 0
    web.down = set()
    _later(monkeypatch, 601)
    assert nse_segments.get_table()["counts"]["midcap"] == 30


@pytest.mark.parametrize("symbol, short, full, shown", [
    ("NIFTY500", "Sun Pharma. Inds.", "Sun Pharmaceutical Industries Ltd.", "Sun Pharmaceutical Industries"),
    ("NIFTY500", "Adani Ports &Special", "Adani Ports and Special Economic Zone Limited", "Adani Ports and Special Economic Zone"),
    ("NIFTY500", "Bharat PetroleumCorp", "Bharat Petroleum Corporation Ltd.", "Bharat Petroleum Corporation"),
    ("NIFTY500", "L&T", "Larsen & Toubro Ltd.", "L&T"),
    ("NIFTY500", "K.P.R. Mill", "K.P.R. Mills Ltd.", "K.P.R. Mill"),
    ("TINYCO", "Tinyco Engg.", "", "Tinyco Engg."),  # it's in none of NSE's lists, so there's no other name
])
def test_a_name_that_was_cut_short_gives_way_to_the_full_one(web, monkeypatch, symbol, short, full, shown):
    this = sys.modules[__name__]
    lists, groww = this._list_csv, this._groww_csv
    monkeypatch.setattr(this, "_list_csv", lambda index: lists(index).replace("nifty50 Co 0,", f"{full},"))
    monkeypatch.setattr(this, "_groww_csv", lambda: groww().replace(f"{symbol},{symbol} Ltd,", f"{symbol},{short},"))
    assert nse_segments.get_table()["symbols"][symbol]["name"] == shown


def test_a_failed_refresh_keeps_the_last_good_table(web, monkeypatch):
    good = nse_segments.get_table()
    monkeypatch.setattr(data_source, "_mem_cache", {})
    monkeypatch.setattr(data_source, "_disk_cache", {})
    web.down = {"midcap150"}
    assert nse_segments.get_table(force=True)["counts"] == good["counts"]
    with open(nse_segments._SNAPSHOT_FILE) as f:
        assert json.load(f)["counts"] == good["counts"]
    web.down = set(nse_segments.INDEX_FILES)
    monkeypatch.setattr(nse_segments, "_SNAPSHOT_FILE", "/nonexistent/segments.json")  # Vercel keeps no file
    assert nse_segments.get_table(force=True)["counts"] == good["counts"]


def test_a_slow_groww_list_joins_when_it_lands(web, monkeypatch):
    monkeypatch.setattr(nse_segments, "_MAX_WAIT", 0.2, raising=False)
    # Vercel's disk is read-only, so the late list has to be kept in memory.
    monkeypatch.setattr(nse_segments, "_INSTRUMENTS_FILE", "/nonexistent/groww.json")
    web.groww_gate = threading.Event()
    start = time.monotonic()
    assert nse_segments.get_table()["counts"]["unranked"] == 0
    assert time.monotonic() - start < 1
    web.groww_gate.set()
    deadline = time.monotonic() + 1.5
    while nse_segments.get_table()["counts"]["unranked"] == 0 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert nse_segments.get_table()["counts"]["unranked"] == 1
    assert web.calls.count("groww") == 1


def _groww_joins():
    deadline = time.monotonic() + 3
    while nse_segments.get_table()["counts"]["unranked"] == 0 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert nse_segments.get_table()["counts"]["unranked"] > 0


def test_a_groww_list_that_lands_while_the_table_is_built_still_joins(web, monkeypatch):
    monkeypatch.setattr(nse_segments, "_MAX_WAIT", 0.2, raising=False)
    monkeypatch.setattr(nse_segments, "_INSTRUMENTS_FILE", "/nonexistent/groww.json")
    web.groww_gate = threading.Event()
    real = nse_segments._read_snapshot

    def landing():  # runs after the wait and before the table is in place
        web.groww_gate.set()
        deadline = time.monotonic() + 3
        while nse_segments._instruments is None and time.monotonic() < deadline:
            time.sleep(0.01)
        return real()
    monkeypatch.setattr(nse_segments, "_read_snapshot", landing)
    assert nse_segments.get_table()["counts"]["unranked"] == 0
    assert nse_segments.get_table()["counts"]["unranked"] == 1


def test_a_late_groww_list_does_not_ask_a_failed_nse_list_again(web, monkeypatch):
    monkeypatch.setattr(nse_segments, "_MAX_WAIT", 0.2, raising=False)
    monkeypatch.setattr(nse_segments, "_INSTRUMENTS_FILE", "/nonexistent/groww.json")
    web.down, web.groww_gate = {"microcap250"}, threading.Event()
    nse_segments.get_table()
    web.groww_gate.set()
    _groww_joins()
    assert web.calls.count("microcap250") == 1  # its failure is still remembered
    web.down = set()
    _later(monkeypatch, 601)
    assert nse_segments.get_table()["counts"]["microcap"] == 30


# ------------------------------------------- pages that don't need the lists ---

def _yahoo_prices(monkeypatch):
    def spark(key, url, params, fresh_ttl):
        day = 86400
        first = int(time.time()) // day * day - 299 * day
        return {s: {"timestamp": [first + i * day for i in range(300)],
                    "close": [100 + i % 7 for i in range(300)]} for s in params["symbols"].split(",")}
    monkeypatch.setattr(data_source, "get_json_cached", spark)


@pytest.mark.parametrize("path", ["/api/discover", "/api/levels", "/api/screens"])
def test_us_pages_never_ask_nse(client, web, monkeypatch, path):
    from conftest import auth
    _yahoo_prices(monkeypatch)
    r = client.get(path, headers=auth())
    assert r.status_code == 200 and web.calls == []
    nifty = next(u for u in r.json()["universes"] if u["id"] == "nifty50")
    # Not loaded is not the same as down: it can still be picked, and its size is unknown.
    assert nifty["available"] is True and nifty["count"] is None


def test_picker_says_when_nse_is_down_and_recovers(web, monkeypatch):
    web.down = set(nse_segments.INDEX_FILES)
    with pytest.raises(screener_engine.UnknownUniverseError):
        screener_engine._resolve_universe("nifty50")

    def picker():
        return {u["id"]: u for u in screener_engine._universe_index()}
    assert picker()["midcap150"]["available"] is False
    asked = len(web.calls)
    _later(monkeypatch, 700)
    assert picker()["nifty50"]["available"] is True  # or nobody could pick it, and it would never be tried again
    assert len(web.calls) == asked
    web.down = set()
    assert len(screener_engine._resolve_universe("nifty50")["symbols"]) == 30
    assert picker()["midcap150"]["count"] == 30


@pytest.mark.parametrize("path", ["/api/screens", "/api/movers/scopes"])
def test_a_browser_keeps_a_picker_no_longer_than_the_server_keeps_a_failure(client, web, path):
    """The server asks NSE again after ten minutes, so an hour-old copy would still say it's down."""
    from conftest import auth
    kept = client.get(path, headers=auth()).headers["cache-control"]
    assert int(kept.partition("max-age=")[2]) <= nse_segments._RETRY_AFTER, kept


def test_half_an_index_is_not_kept_after_the_lists_recover(web, monkeypatch):
    web.down = {"next50"}
    assert len(screener_engine._resolve_universe("nifty100")["symbols"]) == 30
    web.down = set()
    _later(monkeypatch, 601)
    assert len(screener_engine._resolve_universe("nifty100")["symbols"]) == 60


# ------------------------------------------------------------- movers scan ---

def _put_chunk(chunk, last=110.0, lasts=None, days=8, nodes=None):
    """Closes of 100, then `last`, or the symbol's own in `lasts`. None there is a stock without prices.
    `nodes` holds whole answers for the symbols in it."""
    day = 86400
    closes = {s: (lasts or {}).get(s, last) for s in chunk}
    data_source._cache_put(movers_engine._chunk_key(chunk), {
        s: {"timestamp": [day * i for i in range(1, days + 1)], "close": [100.0] * (days - 1) + [close]}
        for s, close in closes.items() if close is not None} | {s: n for s, n in (nodes or {}).items() if s in chunk})


def _node(days: dict, **more):
    """One symbol's answer: a close for each day of January 1970. The 2nd and the 9th were Fridays."""
    return {"timestamp": [86400 * (d - 1) for d in days], "close": list(days.values()), **more}


@pytest.fixture()
def board(web, monkeypatch):
    """The lists are loaded, the first chunk is priced, and no warmer runs."""
    monkeypatch.setattr(movers_engine, "_ensure_warm", lambda symbols: None)
    parsed = []
    real = movers_engine._series_from_node
    monkeypatch.setattr(movers_engine, "_series_from_node", lambda node: parsed.append(1) or real(node))
    chunks = movers_engine._chunks(nse_segments.all_symbols())
    _put_chunk(chunks[0])
    return chunks, parsed


def test_prices_are_parsed_once_for_every_scope_and_the_pulse(board):
    chunks, parsed = board
    assert movers_engine.get_movers("allnse")["priced"] == 20
    assert len(parsed) == 20
    movers_engine.get_movers("midcap150")
    movers_engine.get_movers("allnse")
    pulse_engine._breadth_in()
    assert len(parsed) == 20


def test_the_board_moves_forward_while_it_warms(board):
    chunks, parsed = board
    movers_engine.get_movers("allnse")
    _put_chunk(chunks[1])
    assert movers_engine.get_movers("allnse")["priced"] == 40
    assert len(parsed) == 40  # only the new chunk
    _put_chunk(chunks[0], last=120.0)  # refreshed prices replace the old ones
    top = movers_engine.get_movers("allnse")["gainers"][0]
    assert top["price"] == 120.0 and top["yahoo"] in chunks[0]


def test_the_board_keeps_its_prices_when_a_late_groww_list_adds_stocks(web, monkeypatch):
    monkeypatch.setattr(nse_segments, "_MAX_WAIT", 0.2, raising=False)
    monkeypatch.setattr(nse_segments, "_INSTRUMENTS_FILE", "/nonexistent/groww.json")
    monkeypatch.setattr(movers_engine, "_ensure_warm", lambda symbols: None)
    more = "".join(f"\nNSE,CASH,EQ,AAA{i},AAA{i} Ltd,INE1,1,1," for i in range(7))  # 7 names that sort first
    monkeypatch.setitem(globals(), "_groww_csv", lambda csv=_groww_csv(): csv + more)
    web.groww_gate = threading.Event()
    for chunk in movers_engine._chunks(nse_segments.all_symbols()):
        _put_chunk(chunk)
    assert movers_engine.get_movers("nifty500")["priced"] == 120
    web.groww_gate.set()
    _groww_joins()
    assert movers_engine.get_movers("nifty500")["priced"] >= 100  # only the last, half-full chunk is asked for again


def test_parsed_prices_still_go_stale(board, monkeypatch):
    movers_engine.get_movers("allnse")
    assert movers_engine.get_movers("allnse")["gainers"][0]["stale_chunk"] is False
    _later(monkeypatch, movers_engine._CHUNK_TTL + 1)
    assert movers_engine.get_movers("allnse")["gainers"][0]["stale_chunk"] is True


def test_big_movers_sends_the_rows_asked_for_and_counts_them_all(board):
    result = movers_engine.get_movers("allnse", limit=5)
    assert len(result["big_movers"]) == 5
    assert result["big_mover_count"] == 20


# ------------------------------------------------- the whole market's moves ---

def _moves(client, market="in"):
    from conftest import auth
    r = client.get(f"/api/markets/moves?market={market}", headers=auth())
    return r, r.json()


def test_the_moves_of_the_nifty_500_are_read_from_the_scan(client, board):
    for chunk in board[0]:
        _put_chunk(chunk, last=101.0, lasts={"NIFTY500.NS": 92.0, "NEXT501.NS": 107.0, "MICROCAP2500.NS": 119.0})
    r, body = _moves(client)
    moves, biggest = body.pop("moves"), body.pop("biggest")
    assert body == {"market": "in", "universe": "NIFTY 500", "as_of": "1970-01-09",
                    "scanned": 120, "priced": 120, "partial": False}
    assert len(moves) == 120 and ["NIFTY500.NS", -8.0] in moves and ["MIDCAP1503.NS", 1.0] in moves
    assert "MICROCAP2500.NS" not in dict(moves)  # scanned, but not in the index
    assert biggest[0] == {"symbol": "NIFTY500.NS", "name": "NIFTY500 Ltd", "price": 92.0, "currency": "INR",
                          "change_pct": -8.0}
    assert [b["change_pct"] for b in biggest] == [-8.0, 7.0, 1.0, 1.0, 1.0]
    assert r.headers["cache-control"] == "private, max-age=60"
    assert client.get("/api/markets/moves").status_code == 401


@pytest.mark.parametrize("close", [50.0, None])  # a split that isn't in the older prices, and no prices at all
def test_a_stock_without_a_real_move_is_left_out_and_nobody_waits_for_it(client, board, close):
    for chunk in board[0]:
        _put_chunk(chunk, last=101.0, lasts={"NIFTY500.NS": close})
    r, body = _moves(client)
    assert (body["scanned"], body["priced"], body["partial"]) == (120, 119, False)
    assert "NIFTY500.NS" not in dict(body["moves"]) and {b["change_pct"] for b in body["biggest"]} == {1.0}
    assert r.headers["cache-control"] == "private, max-age=60"


def test_a_day_yahoo_left_out_does_not_make_todays_move_two_days_long(client, board):
    """On 24 December 2026, 32 of the NIFTY 500 had no candle for the 23rd. Tata Consumer
    showed +0.86% on a day it fell 1.37%."""
    left_out = _node({5: 99.0, 6: 98.0, 7: 100.0, 9: 100.86}, fulldayPrice=100.86, fulldayChange=-1.4)
    for chunk in board[0]:
        _put_chunk(chunk, last=101.0, nodes={"NIFTY500.NS": left_out})
    _, body = _moves(client)
    assert dict(body["moves"])["NIFTY500.NS"] == -1.37 and body["priced"] == 120
    row = next(r for r in movers_engine.get_movers("nifty500", limit=120)["losers"] if r["symbol"] == "NIFTY500")
    assert (row["prev_close"], row["change_pct"], row["spark"]) == (102.26, -1.37, [99.0, 98.0, 100.0, 102.26, 100.86])


def test_a_stock_that_has_not_traded_today_has_no_move_today(client, board):
    for chunk in board[0]:
        _put_chunk(chunk, last=101.0, nodes={"NIFTY500.NS": _node({7: 100.0, 8: 90.0})})
    r, body = _moves(client)
    assert "NIFTY500.NS" not in dict(body["moves"]) and {b["change_pct"] for b in body["biggest"]} == {1.0}
    assert (body["as_of"], body["priced"], body["partial"]) == ("1970-01-09", 119, False)  # nobody waits for it
    assert r.headers["cache-control"] == "private, max-age=60"


@pytest.mark.parametrize("symbol,days,price,change,want", [
    ("TCS.BO", {7: 100.0, 9: 110.0}, 110.0, 5.0, [100.0, 105.0, 110.0]),
    ("BTC-USD", {8: 100.0, 10: 110.0}, 110.0, 5.0, [100.0, 105.0, 110.0]),   # a coin trades on a Friday, a Saturday...
    ("BTC-USD", {9: 100.0, 12: 110.0}, 110.0, 5.0, [100.0, 105.0, 110.0]),   # ...and all weekend
    ("TCS.NS", {9: 100.0, 12: 110.0}, 110.0, 5.0, [100.0, 110.0]),           # nothing is missing between a Friday and a Monday
    ("TCS.NS", {8: 100.0, 9: 110.0}, 110.0, 5.0, [100.0, 110.0]),            # or between two days in a row
    ("TCS.NS", {7: 100.0, 9: 110.0}, 110.0, 10.0, [100.0, 110.0]),           # a holiday: the close before is the one there is
    ("TCS.NS", {7: 100.0, 9: 110.0}, 112.0, 5.0, [100.0, 110.0]),            # the change is of a later session
    ("TCS.NS", {7: 100.0, 9: 110.0}, None, None, [100.0, 110.0]),
    ("XLK", {7: 100.0, 9: 110.0}, 110.0, 5.0, [100.0, 110.0]),               # US shares trade after hours, which that change can include
    ("TCS.NS", {9: 110.0}, 110.0, 5.0, [110.0]),
])
def test_the_close_yahoo_left_out_comes_from_its_own_change(symbol, days, price, change, want):
    import pandas as pd
    node = _node(days, fulldayPrice=price, fulldayChange=change)
    closes = pd.Series(node["close"], index=pd.to_datetime(node["timestamp"], unit="s"))
    filled = data_source.with_missing_close(symbol, node, closes)
    assert filled.tolist() == want and filled.index.is_monotonic_increasing and filled.index[-1] == closes.index[-1]


def test_the_screener_puts_that_close_back_too(web, monkeypatch):
    monkeypatch.setattr(data_source, "get_json_cached", lambda key, url, params, fresh_ttl: {
        s: _node({7: 100.0, 9: 110.0}, fulldayPrice=110.0, fulldayChange=5.0) for s in params["symbols"].split(",")})
    series, as_of = screener_engine._load_universe_series("nifty50")
    assert as_of == "1970-01-09" and len(series) == 30
    assert all(s.tolist() == [100.0, 105.0, 110.0] for s in series.values())


def test_moves_fill_in_behind_the_request(client, board, monkeypatch):
    chunks, scans = board[0], []
    monkeypatch.setattr(movers_engine, "_ensure_warm", scans.append)
    r, body = _moves(client)  # the only prices so far are of stocks outside the index
    assert body["moves"] == body["biggest"] == [] and body["as_of"] is None
    assert body["partial"] is True and r.headers["cache-control"] == "no-store"
    _put_chunk(chunks[1])
    r, body = _moves(client)
    assert (body["priced"], body["partial"], r.headers["cache-control"]) == (10, True, "no-store")
    assert scans == [nse_segments.all_symbols()] * 2  # the one scan that every board shares
    for chunk in chunks[2:]:
        _put_chunk(chunk)
    r, body = _moves(client)
    assert (body["priced"], body["partial"], len(scans)) == (120, False, 2)


def test_moves_that_are_half_an_hour_old_are_shown_while_new_ones_are_fetched(client, board, monkeypatch):
    scans = []
    monkeypatch.setattr(movers_engine, "_ensure_warm", scans.append)
    for chunk in board[0]:
        _put_chunk(chunk)
    _age_cache(movers_engine._CHUNK_TTL + 1)
    _, body = _moves(client)
    assert (body["priced"], body["partial"], len(scans)) == (120, False, 1)


def test_yesterdays_moves_are_not_mixed_with_todays(client, board):
    """Every morning the scan replaces the day before's prices, twenty stocks at a time."""
    chunks = board[0]
    for chunk in chunks:
        _put_chunk(chunk)
    _age_cache(movers_engine._CHUNK_TTL + 1)
    _put_chunk(chunks[2], last=101.0, days=9)
    r, body = _moves(client)
    assert body["as_of"] == "1970-01-10" and dict(body["moves"]) == dict.fromkeys(chunks[2], 1.0)
    assert body["partial"] is True and r.headers["cache-control"] == "no-store"


def test_a_nifty_500_with_a_list_missing_is_not_the_whole_of_it(client, web, monkeypatch):
    web.down = {"midcap150"}
    monkeypatch.setattr(movers_engine, "_ensure_warm", lambda symbols: None)
    for chunk in movers_engine._chunks(nse_segments.all_symbols()):
        _put_chunk(chunk)
    r, body = _moves(client)
    assert (body["scanned"], body["priced"], body["partial"]) == (90, 90, True)
    assert r.headers["cache-control"] == "no-store"


def test_moves_without_the_nse_lists_are_the_boards_503(client, web):
    from conftest import auth
    web.down = set(nse_segments.INDEX_FILES)
    r, body = _moves(client)
    assert r.status_code == 503 and body["error"] == client.get("/api/movers", headers=auth()).json()["error"]


@pytest.fixture()
def us(monkeypatch):
    """A quote for each of the screener's large US companies, up 1% at 21:00 on 23 December 2026."""
    # One more than the 48 there are, because the answer has to count them.
    monkeypatch.setitem(screener_engine.UNIVERSES["us_large"]["symbols"], "NEW", "Newcomer")
    quotes = {s: {"symbol": s, "regularMarketPrice": 101.0, "previousClose": 100.0, "regularMarketTime": 1_798_059_600}
              for s in screener_engine.UNIVERSES["us_large"]["symbols"]}
    monkeypatch.setattr(data_source, "get_quotes", lambda symbols: {"quotes": {s: quotes[s] for s in symbols}})
    return quotes


def test_us_moves_are_of_the_screeners_large_companies(client, web, us):
    us["NVDA"]["regularMarketPrice"] = 93.456
    r, body = _moves(client, "us")
    moves, biggest = body.pop("moves"), body.pop("biggest")
    assert body == {"market": "us", "universe": "49 large US companies", "as_of": "2026-12-23",
                    "scanned": len(us), "priced": len(us), "partial": False}
    assert dict(moves) == {**dict.fromkeys(us, 1.0), "NVDA": -6.54}
    assert len(biggest) == 5 and biggest[0] == {"symbol": "NVDA", "name": "NVIDIA", "price": 93.46, "currency": "USD",
                                                "change_pct": -6.54}
    assert r.headers["cache-control"] == "private, max-age=60"
    assert web.calls == []  # a US page never asks NSE


@pytest.mark.parametrize("quote,partial", [
    ({"error": "Market data temporarily unavailable."}, True),
    ({"error": "Yahoo Finance doesn't have AAPL.", "unknown": True}, False),  # asking again changes nothing
    ({"regularMarketPrice": 100.0, "previousClose": None, "regularMarketTime": 1_798_059_600}, False),
    ({"regularMarketPrice": 50.0, "previousClose": 100.0, "regularMarketTime": 1_797_973_200, "stale": True}, True),
    # Yahoo keeps the last price of a share that has stopped trading. Home asks again for as long as this is partial.
    ({"regularMarketPrice": 50.0, "previousClose": 100.0, "regularMarketTime": 1_795_467_600, "stale": True}, False),
])
def test_a_us_company_without_todays_move_is_left_out(client, us, quote, partial):
    us["AAPL"] = {"symbol": "AAPL", **quote}
    r, body = _moves(client, "us")
    assert "AAPL" not in dict(body["moves"]) and body["biggest"][0]["change_pct"] == 1.0
    assert (body["scanned"], body["priced"], body["partial"]) == (len(us), len(us) - 1, partial)
    assert (r.headers["cache-control"] == "no-store") is partial


@pytest.mark.parametrize("quote", [
    {"error": "Market data temporarily unavailable."}, {"regularMarketPrice": 100.0, "previousClose": None}])
def test_a_picture_with_nothing_on_it_is_not_kept(client, us, quote):
    for symbol in us:
        us[symbol] = {"symbol": symbol, **quote}
    r, body = _moves(client, "us")
    assert r.status_code == 200 and (body["priced"], body["moves"], body["biggest"], body["as_of"]) == (0, [], [], None)
    assert r.headers["cache-control"] == "no-store"


def test_there_are_moves_for_two_markets(client, us, web):
    assert _moves(client, "eu")[0].status_code == 422
