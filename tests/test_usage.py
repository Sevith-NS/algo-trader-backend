"""Daily AI allowances, counted in Postgres so every server instance shares them.

Each test counts on its own day (conftest), so runs never add up.
"""
import dataclasses
import threading
import uuid
from datetime import datetime
from zoneinfo import ZoneInfo

import psycopg
import pytest

import agents_desk
import ai_assistant
from conftest import auth
from flint_api import db, errors, stores, usage
from flint_api.routers import ai
from flint_api.routers import symbol as symbol_routes
from flint_api.settings import settings
from test_desk_no_calls import _run, _Runs
from test_no_calls import _FULL, _stub_engines, _Teardowns

needs_db = pytest.mark.skipif(not settings.database_url_app, reason="no TEST_DATABASE_URL_APP")


@pytest.fixture()
def users():
    ids = ["user_t" + uuid.uuid4().hex[:16] for _ in range(2)]
    yield ids
    for u in ids:
        with db.user_tx(u) as conn:
            conn.execute("delete from users where id = %s", (u,))
        db.forget_user(u)


def _spend_until_refused(user: str, feature: str, tries: int = 60) -> tuple[int, str]:
    for n in range(tries):
        try:
            usage.spend(user, feature)
        except errors.RateLimited as e:
            return n, e.message
    return tries, ""


@needs_db
@pytest.mark.parametrize("feature, allowance, words", [
    ("chat", 40, "40 chats"), ("desk", 5, "5 desk runs"), ("deep_dive", 10, "10 deep dives")])
def test_each_feature_stops_at_its_daily_allowance(users, feature, allowance, words):
    used, message = _spend_until_refused(users[0], feature)
    assert used == allowance and words in message
    usage.spend(users[1], feature)  # someone else's allowance is untouched


@needs_db
def test_features_are_counted_apart(users):
    _spend_until_refused(users[0], "desk")
    usage.spend(users[0], "chat")


@needs_db
def test_a_new_day_brings_a_new_allowance(users, monkeypatch):
    _spend_until_refused(users[0], "desk")
    monkeypatch.setattr(usage, "_TODAY", f"({usage._TODAY} + 1)")
    usage.spend(users[0], "desk")


@needs_db
def test_the_day_is_indias():
    with db.pool().connection() as conn:
        assert conn.execute(f"select {stores._TODAY} as d").fetchone()["d"] == datetime.now(ZoneInfo("Asia/Kolkata")).date()


@needs_db
def test_the_app_wide_total_stops_everyone_and_costs_nobody(users, monkeypatch):
    a, b = users
    monkeypatch.setattr(usage, "DAILY_TOTAL", 3)
    for _ in range(3):
        usage.spend(a, "chat")
    with pytest.raises(errors.RateLimited) as e:
        usage.spend(b, "chat")
    assert "Polaris" in e.value.message
    with db.user_tx(b) as conn:  # the refused call isn't taken from their own allowance
        assert conn.execute("select count(*) as n from ai_usage").fetchone()["n"] == 0


@needs_db
def test_a_total_of_zero_turns_ai_off(users, monkeypatch):
    monkeypatch.setattr(usage, "DAILY_TOTAL", 0)
    with pytest.raises(errors.RateLimited):
        usage.spend(users[0], "chat")


@needs_db
def test_calls_at_the_same_moment_cannot_slip_past_the_limit(users):
    allowed = []

    def call():
        try:
            usage.spend(users[0], "desk")
            allowed.append(1)
        except errors.RateLimited:
            pass

    threads = [threading.Thread(target=call) for _ in range(12)]
    [t.start() for t in threads]
    [t.join(20) for t in threads]
    assert len(allowed) == 5


@needs_db
def test_usage_rows_belong_to_their_user(users, client):
    a, b = users
    usage.spend(a, "chat")
    with db.user_tx(b) as conn:
        assert conn.execute("select * from ai_usage").fetchall() == []
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        with db.user_tx(b) as conn:
            conn.execute("insert into ai_usage (user_id, day, feature, used) values (%s, '2020-01-01', 'chat', 40)", (a,))
    # "Everything Polaris stores about you" includes the counts.
    rows = client.get("/api/me/export", headers=auth(a)).json()["ai_usage"]
    assert [(r["user_id"], r["feature"], r["used"]) for r in rows] == [(a, "chat", 1)]


@needs_db
def test_a_missing_table_allows_the_call_and_is_logged_once(users, monkeypatch, caplog):
    monkeypatch.setattr(usage, "_SPEND", "select * from ai_usage_not_migrated where {today} is not null")
    for _ in range(3):
        usage.spend(users[0], "chat")
    lines = [r for r in caplog.records if r.name == "flint.api"]
    assert len(lines) == 1 and users[0] not in lines[0].getMessage()


def test_a_database_that_is_down_allows_the_call(monkeypatch):
    from psycopg_pool import ConnectionPool
    dead = ConnectionPool("postgresql://flint_app@127.0.0.1:1/x", min_size=0, max_size=1, open=True, timeout=0.2)
    monkeypatch.setattr(db, "_pool", dead)
    try:
        usage.spend("user_a", "chat")
    finally:
        dead.close(timeout=0)


def test_no_database_set_up_allows_the_call(monkeypatch):
    monkeypatch.setattr(db, "settings", dataclasses.replace(settings, database_url_app=""))
    monkeypatch.setattr(db, "_pool", None)
    usage.spend("user_a", "chat")


# --------------------------------------------------- the routes that use them --

def _allow(monkeypatch, **allowances):
    monkeypatch.setattr(usage, "ALLOWANCES", {k: (allowances.get(k, n), name) for k, (n, name) in usage.ALLOWANCES.items()})


@needs_db
@pytest.mark.parametrize("stream", [True, False])
def test_a_question_past_the_allowance_never_reaches_the_model(users, client, monkeypatch, stream):
    asked = []
    monkeypatch.setattr(ai_assistant, "configured", lambda: True)
    monkeypatch.setattr(ai_assistant, "chat", lambda **kw: asked.append(1) or {"reply": "Margins held."})
    monkeypatch.setattr(ai_assistant, "chat_stream", lambda *a: asked.append(1) or iter(["Margins held."]))
    _allow(monkeypatch, chat=1)
    ask = {"messages": [{"role": "user", "content": "How is ZZ doing?"}], "stream": stream}
    assert client.post("/api/ai-chat", headers=auth(users[0]), json=ask).status_code == 200
    r = client.post("/api/ai-chat", headers=auth(users[0]), json=ask)
    assert r.status_code == 429 and "1 chats for today" in r.json()["error"] and int(r.headers["retry-after"]) > 0
    assert len(asked) == 1


@needs_db
def test_only_a_desk_run_that_calls_the_model_is_counted(users, client, monkeypatch):
    runs = _Runs()
    _run(monkeypatch, None, None)  # stubs the engines
    monkeypatch.setattr(ai, "DbResearchRuns", lambda: runs)
    _allow(monkeypatch, desk=1)

    def run(symbol):
        return client.post("/api/agents/run", headers=auth(users[0]), json={"symbol": symbol, "stream": False}).json()
    assert run("TEST")["summary"]["summary"] == "Margins held."
    called = []
    monkeypatch.setattr(agents_desk, "_call_json", lambda prompt, model: called.append(prompt) or {})
    assert run("TEST")["context"]["saved_run"] is True  # today's saved run is still there to read
    refused = run("OTHER")
    assert "1 desk runs for today" in refused["error"] and "context" not in refused and not called


def test_a_desk_run_without_market_data_is_not_counted(monkeypatch):
    """A mistyped ticker or an outage. The answer says to try again, so it can't cost a run."""
    _run(monkeypatch, None, None)  # stubs the engines
    down = {"error": "Market data is unavailable right now."}
    for engine, call in ((agents_desk.fundamentals, "get_fundamentals"), (agents_desk.quant_models, "get_quant_signals"),
                         (agents_desk.deep_analysis, "get_technical_structure"), (agents_desk.data_source, "get_quote")):
        monkeypatch.setattr(engine, call, lambda s: down)
    spent = []
    last = list(agents_desk.run_desk("TEST", refusal=lambda: spent.append(1)))[-1]
    assert "No usable market data" in last["message"] and spent == []


@needs_db
def test_only_a_deep_dive_that_calls_the_model_is_counted(users, client, monkeypatch):
    runs = _Teardowns()
    _stub_engines(monkeypatch, [dict(_FULL)])
    monkeypatch.setattr(symbol_routes, "DbResearchRuns", lambda: runs)
    _allow(monkeypatch, deep_dive=1)

    def dive(symbol, ai):
        return client.get(f"/api/deep-analysis?symbol={symbol}&ai={ai}", headers=auth(users[0])).json()
    assert dive("ZZ", "false")["narrative"] is None  # the numbers alone cost nothing
    assert dive("ZZ", "true")["narrative"] == _FULL
    assert dive("ZZ", "true")["narrative"] == _FULL  # saved today
    runs.row = None
    refused = dive("ZZ", "true")
    assert "1 deep dives for today" in refused["narrative_note"] and refused["narrative"] is None
    assert refused["quant"] == {"composite_score": 0.1}  # the numbers still come
