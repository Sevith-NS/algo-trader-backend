"""When the database drops connections, hangs or refuses: what recovers by
itself, what answers 503, and what must keep working. Also positions, which
wait on Yahoo the way everything else here waits on Postgres.

The faults are real: connections are closed by the server, and a silent host
is a socket that never answers. Skipped without TEST_DATABASE_URL_APP.
"""
import asyncio
import dataclasses
import socket
import threading
import time
import uuid
from decimal import Decimal as D

import psycopg
import pytest

import ai_assistant
import data_source
from conftest import auth
from flint_api import db
from flint_api.main import create_app
from flint_api.settings import settings
from flint_api.stores import DbResearchRuns
from test_api_v3 import users  # noqa: F401
from test_valuation import DAY, MINUTE, _paper, yahoo  # noqa: F401

pytestmark = pytest.mark.skipif(not settings.database_url_app, reason="no TEST_DATABASE_URL_APP")

MESSAGE = "Your data is unavailable right now. Try again in a moment."


@pytest.fixture()
def own_pool(monkeypatch):
    """A pool of this test's own, so no other test meets its broken connections."""
    monkeypatch.setattr(db, "_pool", None)
    yield
    pool, db._pool = db._pool, None
    if pool is not None:
        pool.close(timeout=0)


@pytest.fixture()
def silent(monkeypatch, own_pool):
    """A database host that accepts the connection and never answers."""
    with socket.create_server(("127.0.0.1", 0), backlog=128) as server:
        url = f"postgresql://flint_app@127.0.0.1:{server.getsockname()[1]}/x"
        monkeypatch.setattr(db, "settings", dataclasses.replace(settings, database_url_app=url))
        yield server


def _fill_pool(n: int) -> list[int]:
    """Leave n idle connections in the pool and return their server process ids."""
    held = [db.pool().getconn() for _ in range(n)]
    pids = [c.info.backend_pid for c in held]
    for c in held:
        db.pool().putconn(c)
    return pids


def _drop(pids: list[int]) -> None:
    """Close these connections from the server's side, as Neon does when it suspends."""
    with psycopg.connect(settings.database_url_app, autocommit=True) as conn:
        for pid in pids:
            conn.execute("select pg_terminate_backend(%s, 1000)", (pid,))


# --------------------------------------------------------- dead connections --

def test_requests_after_a_quiet_spell_succeed_although_every_connection_is_dead(client, own_pool, users):
    _drop(_fill_pool(5))
    started = time.monotonic()
    assert [client.get("/api/me", headers=auth(users[0])).status_code for _ in range(5)] == [200] * 5
    assert time.monotonic() - started < 2


def test_a_full_pool_of_dead_connections_is_survived(own_pool, users):
    _drop(_fill_pool(10))
    with db.user_tx(users[0]) as conn:
        assert conn.execute("select id from users").fetchone()["id"] == users[0]


def test_shared_research_survives_dead_connections(own_pool):
    runs, symbol = DbResearchRuns(), "T" + uuid.uuid4().hex[:10].upper()
    _drop(_fill_pool(3))
    runs.put("desk", symbol, "1", {"a": 1})
    _drop(_fill_pool(3))
    assert runs.latest("desk", symbol, "1")["payload"] == {"a": 1}


def test_the_ready_check_survives_dead_connections(client, own_pool):
    _drop(_fill_pool(3))
    assert client.get("/api/health/ready").status_code == 200


def test_a_transaction_that_has_begun_is_never_run_twice(own_pool, users):
    ran = []
    with pytest.raises(psycopg.OperationalError):
        with db.user_tx(users[0]) as conn:
            ran.append(1)
            _drop([conn.info.backend_pid])
            conn.execute("select 1")
    with pytest.raises(psycopg.OperationalError):  # lost at the commit
        with db.user_tx(users[0]) as conn:
            ran.append(1)
            _drop([conn.info.backend_pid])
    assert len(ran) == 2


# ------------------------------------------------------------ hung database --

def test_a_hung_database_leaves_threads_for_the_rest_of_the_api(silent, monkeypatch):
    import httpx
    monkeypatch.setattr(db, "WAIT_SECONDS", 2)

    async def flood():
        transport = httpx.ASGITransport(app=create_app(), raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test", timeout=60) as c:
            waiting = [asyncio.create_task(c.get("/api/me", headers=auth(f"user_flood{i}"))) for i in range(60)]
            await asyncio.sleep(0.5)
            started = time.monotonic()
            assert (await c.get("/api/health")).status_code == 200
            return time.monotonic() - started, await asyncio.gather(*waiting)
    waited, answers = asyncio.run(flood())
    assert waited < 0.5
    assert {(r.status_code, r.json()["error"]) for r in answers} == {(503, MESSAGE)}
    assert all(int(r.headers["retry-after"]) > 0 for r in answers)


def test_a_connection_attempt_that_hangs_is_given_up(silent, monkeypatch):
    """The pool opens one connection at a time, so one hung attempt blocks every request behind it."""
    monkeypatch.setattr(db, "WAIT_SECONDS", 2)  # the shortest psycopg allows
    dialled = []

    def count():
        try:
            while True:
                dialled.append(silent.accept())
        except OSError:
            pass  # the test is over
    threading.Thread(target=count, daemon=True).start()
    with pytest.raises(psycopg.OperationalError):
        with db.pool().connection():
            pass
    until = time.monotonic() + 3
    while len(dialled) < 2 and time.monotonic() < until:
        time.sleep(0.05)
    assert len(dialled) >= 2


@pytest.mark.parametrize("gives_up", [False, True])
def test_the_api_recovers_after_an_outage_with_many_requests(own_pool, monkeypatch, gives_up):
    """The pool keeps counting requests that have timed out, and pauses twice as long after each failed
    attempt. So a long outage left it refusing everyone, for minutes or (once it gave up) for good."""
    from psycopg_pool.pool import AttemptWithBackoff
    monkeypatch.setattr(AttemptWithBackoff, "INITIAL_DELAY", 0.1)
    monkeypatch.setattr(db, "WAIT_SECONDS", 0.5 if gives_up else 5)  # it gives up after this
    real, down = psycopg.Connection.connect.__func__, [True]

    def connect(cls, *args, **kwargs):
        if down:
            raise psycopg.OperationalError("connection refused")
        return real(cls, *args, **kwargs)
    monkeypatch.setattr(psycopg.Connection, "connect", classmethod(connect))
    db.pool().timeout = 0.03
    for _ in range(30):
        with pytest.raises(psycopg.OperationalError):
            with db.connection("select 1"):
                pass
    down.clear()
    db.pool().timeout = 5
    with db.connection("select 1 as one") as (_, found):
        assert found.fetchone() == {"one": 1}


@pytest.mark.parametrize("error, status", [
    (psycopg.OperationalError("the connection is lost"), 503),
    (psycopg.errors.QueryCanceled("canceling statement"), 503),
    (psycopg.errors.UniqueViolation("duplicate key"), 500),
    (psycopg.errors.UndefinedColumn("no such column"), 500),
])
def test_only_an_unreachable_database_is_a_503(error, status, caplog):
    from fastapi.testclient import TestClient
    app = create_app()

    @app.get("/api/broken")
    def broken():
        raise error
    with TestClient(app, raise_server_exceptions=False) as c:
        r = c.get("/api/broken")
    assert r.status_code == status and r.json()["ref"] == r.headers["x-request-id"]
    assert (r.json()["error"] == MESSAGE) is (status == 503) and ("retry-after" in r.headers) is (status == 503)
    assert str(error) not in r.text and r.json()["ref"] in caplog.text


def test_a_question_is_still_answered_when_the_database_hangs(client, silent, monkeypatch):
    monkeypatch.setattr(db, "WAIT_SECONDS", 0.2)
    monkeypatch.setattr(ai_assistant, "chat", lambda **kw: {"reply": "Margins held."})
    r = client.post("/api/ai-chat", headers=auth(), json={"messages": [{"role": "user", "content": "Hi"}]})
    assert r.status_code == 200 and r.json() == {"reply": "Margins held.", "thread_id": None}


# ---------------------------------------------------------------- new users --

def test_a_failed_first_request_does_not_leave_the_user_without_a_row(users):
    with pytest.raises(RuntimeError):
        with db.user_tx(users[0]):
            raise RuntimeError("the first request fails")
    with db.user_tx(users[0]) as conn:
        assert conn.execute("select id from users").fetchone() == {"id": users[0]}


# ---------------------------------------------------------------- positions --

def _hold(user: str, account: str, *holdings) -> None:
    with db.user_tx(user) as conn:
        for symbol, ccy in holdings:
            conn.execute("insert into fills (user_id, account_id, symbol, side, quantity, price, currency, fx_rate, "
                         "client_order_id) values (%s, %s, %s, 'buy', 2, 10, %s, 1, %s)",
                         (user, account, symbol, ccy, uuid.uuid4()))


def _positions(client, user, account) -> dict:
    r = client.get(f"/api/accounts/{account}/positions", headers=auth(user))
    assert r.status_code == 200, r.text
    return {p["symbol"]: p for p in r.json()["positions"]}


def test_positions_ask_yahoo_once_for_prices_and_once_for_currencies(client, users, yahoo):
    a = users[0]
    acct = _paper(client, a)
    yahoo.book = {f"S{i}.NS": (100.0 + i, "INR", MINUTE) for i in range(8)} | {
        "AAPL": (200.0, "USD", MINUTE), "VOD.L": (7000.0, "GBp", MINUTE),
        "USDINR=X": (85.0, "INR", MINUTE), "INRUSD=X": (0.0118, "USD", MINUTE),
        "GBPINR=X": (110.0, "INR", MINUTE), "INRGBP=X": (0.0091, "GBP", MINUTE)}
    _hold(a, acct, *((f"S{i}.NS", "INR") for i in range(8)), ("AAPL", "USD"), ("VOD.L", "GBP"))
    got = _positions(client, a, acct)
    assert len(yahoo.calls) == 2
    assert got["S3.NS"]["last_price"] == "103.0" and got["S3.NS"]["market_value"] == "206.0000"
    assert D(got["AAPL"]["fx_rate"]) == 85 and D(got["AAPL"]["market_value"]) == 2 * 200 * 85
    assert D(got["VOD.L"]["last_price"]) == 70 and D(got["VOD.L"]["market_value"]) == 2 * 70 * 110  # pence
    assert not any(p["price_unavailable"] for p in got.values())


def test_a_small_rate_still_comes_from_the_opposite_pair(client, users, yahoo):
    a = users[0]
    acct = _paper(client, a, "USD")
    yahoo.book = {"TCS.NS": (2494.0, "INR", MINUTE), "INRUSD=X": (0.0108, "USD", MINUTE),
                  "USDINR=X": (92.835, "INR", MINUTE)}
    _hold(a, acct, ("TCS.NS", "INR"))
    assert _positions(client, a, acct)["TCS.NS"]["fx_rate"] == "0.0107717994"
    assert len(yahoo.calls) == 2


def test_a_missing_or_old_price_stays_missing(client, users, yahoo):
    a = users[0]
    acct = _paper(client, a)
    yahoo.book = {"TCS.NS": (2494.0, "INR", MINUTE), "DEAD.NS": (10.0, "INR", 884 * DAY), "AAPL": (200.0, "USD", MINUTE)}
    _hold(a, acct, ("TCS.NS", "INR"), ("DEAD.NS", "INR"), ("NONE.NS", "INR"), ("AAPL", "USD"))  # no USDINR=X
    got = _positions(client, a, acct)
    assert {s for s, p in got.items() if p["price_unavailable"]} == {"DEAD.NS", "NONE.NS", "AAPL"}
    for s in ("DEAD.NS", "NONE.NS", "AAPL"):
        assert got[s]["last_price"] is got[s]["fx_rate"] is got[s]["market_value"] is got[s]["unrealized_pnl"] is None


def test_positions_cost_one_call_when_yahoo_is_down(client, users, yahoo):
    a = users[0]
    acct = _paper(client, a)
    _hold(a, acct, *((f"S{i}.NS", "INR") for i in range(8)))
    yahoo.down = True
    assert all(p["price_unavailable"] for p in _positions(client, a, acct).values())
    assert len(yahoo.calls) == 1


def test_only_the_first_fifty_positions_are_priced(client, users, yahoo):
    a = users[0]
    acct = _paper(client, a)
    names = [f"S{i:02}.NS" for i in range(52)]
    yahoo.book = {s: (100.0, "INR", MINUTE) for s in names}
    _hold(a, acct, *((s, "INR") for s in names))
    got = _positions(client, a, acct)
    assert [s for s, p in got.items() if p["last_price"] is None] == names[50:]
    assert not any(p["price_unavailable"] for p in got.values()) and len(yahoo.calls) == 3


def test_a_connection_whose_data_is_never_acknowledged_is_given_up(own_pool):
    """Without this, Linux keeps a connection that has gone silent for about 15 minutes."""
    with db.pool().connection() as conn:
        assert conn.info.get_parameters().get("tcp_user_timeout") == str(int(db.WAIT_SECONDS * 1000))
