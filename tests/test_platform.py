"""The ground the API stands on: readiness, error logs, log scrubbing, sign-in
when Clerk is down, account deletion, the journal purge and the migration tool.

Database tests run as flint_app and are skipped without TEST_DATABASE_URL_APP.
"""
import base64
import dataclasses
import io
import json
import logging
import socket
import sys
import threading
import time
import traceback
import uuid
from contextlib import contextmanager

import psycopg
import pytest
from dotenv import dotenv_values
from psycopg.conninfo import make_conninfo

import deep_analysis
from conftest import ROOT, auth
from db import migrate
from flint_api import broker_jar, db, errors, secretbox, security
from flint_api.main import create_app
from flint_api.settings import settings

needs_db = pytest.mark.skipif(not settings.database_url_app, reason="no TEST_DATABASE_URL_APP")


@pytest.fixture()
def user():
    uid = "user_t" + uuid.uuid4().hex[:16]
    yield uid
    db.forget_user(uid)
    with db.pool().connection() as conn, conn.transaction():
        conn.execute("select set_config('app.user_id', %s, true)", (uid,))
        conn.execute("delete from users where id = %s", (uid,))


@pytest.fixture()
def silent_database(monkeypatch):
    """A database host that accepts the connection and never answers."""
    with socket.create_server(("127.0.0.1", 0)) as server:
        url = f"postgresql://flint_app:hunter2@127.0.0.1:{server.getsockname()[1]}/secret_db"
        monkeypatch.setattr(db, "settings", dataclasses.replace(settings, database_url_app=url))
        monkeypatch.setattr(db, "_pool", None)
        yield
        dead, db._pool = db._pool, None
        if dead is not None:
            dead.close(timeout=0)


# ------------------------------------------------------------------- health --

@needs_db
def test_ready_is_ok_when_the_database_answers(client):
    r = client.get("/api/health/ready")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_ready_is_503_within_two_seconds_when_the_database_is_silent(client, silent_database):
    started = time.monotonic()
    r = client.get("/api/health/ready")
    assert r.status_code == 503 and time.monotonic() - started < 3
    assert "secret_db" not in r.text and "127.0.0.1" not in r.text
    assert client.get("/api/health").json() == {"status": "ok"}  # liveness stays as it was


def test_a_flood_of_ready_checks_does_not_hold_the_worker_threads(silent_database):
    """The route is public, and its threads are the ones every other route needs."""
    import asyncio

    import httpx

    async def flood():
        transport = httpx.ASGITransport(app=create_app(), raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            checks = [asyncio.create_task(c.get("/api/health/ready")) for _ in range(120)]
            await asyncio.sleep(0.2)
            started = time.monotonic()
            assert (await c.get("/api/health")).status_code == 200
            waited = time.monotonic() - started
            assert {r.status_code for r in await asyncio.gather(*checks)} == {503}
            return waited
    assert asyncio.run(flood()) < 0.5


@needs_db
def test_ready_is_503_until_the_newest_migration_is_applied(client, monkeypatch, caplog):
    monkeypatch.setattr(db, "NEWEST_MIGRATION", "9999_not_applied.sql")
    r = client.get("/api/health/ready")
    assert r.status_code == 503 and "9999" not in r.text and "9999_not_applied.sql isn't applied" in caplog.text


@needs_db
@pytest.mark.parametrize("error", [psycopg.errors.InsufficientPrivilege, psycopg.errors.UndefinedTable])
def test_a_database_from_before_the_marker_is_not_a_rights_problem_in_the_log(client, monkeypatch, caplog, error):
    """Up to 0007 the app role couldn't read schema_migrations."""
    @contextmanager
    def refuse(sql, params=(), **kw):
        raise error("permission denied for table schema_migrations")
        yield
    monkeypatch.setattr(db, "connection", refuse)
    assert client.get("/api/health/ready").status_code == 503
    assert f"{db.NEWEST_MIGRATION} isn't applied" in caplog.text


def test_the_log_names_a_missing_database_address(client, monkeypatch, caplog):
    monkeypatch.setattr(db, "settings", dataclasses.replace(settings, database_url_app=""))
    monkeypatch.setattr(db, "_pool", None)
    r = client.get("/api/health/ready")
    assert r.status_code == 503 and "DATABASE_URL_APP" not in r.text and "DATABASE_URL_APP is not set" in caplog.text


def test_newest_migration_constant_matches_the_files():
    assert db.NEWEST_MIGRATION == max(p.name for p in migrate.MIGRATIONS.glob("*.sql"))


@needs_db
def test_a_request_waits_at_most_five_seconds_for_a_connection():
    assert db.pool().timeout == 5


@needs_db
def test_a_role_that_bypasses_row_security_is_refused(monkeypatch):
    # Same query, answered as it would be for the owner role.
    monkeypatch.setattr(db, "_ROLE_CHECK", "select true as unsafe")
    monkeypatch.setattr(db, "_pool", None)
    pool = db.pool()
    try:
        with pytest.raises(psycopg.OperationalError):
            with pool.connection(timeout=1):
                pass
    finally:
        pool.close(timeout=0)


# --------------------------------------------------------------- error logs --

@pytest.fixture()
def failing_client():
    from fastapi.testclient import TestClient
    app = create_app()

    @app.get("/api/broken/{symbol}")
    def broken(symbol: str):
        try:
            raise ConnectionError("upstream refused token=abc123")
        except ConnectionError:
            raise errors.Unavailable("Market data is unavailable right now.")

    @app.get("/api/missing")
    def missing():
        raise errors.NotFound("Not here.")

    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def test_a_handled_503_is_logged_with_its_reference_route_and_cause(failing_client, caplog):
    r = failing_client.get("/api/broken/SECRETHOLDING")
    assert r.status_code == 503 and r.json()["error"] == "Market data is unavailable right now."
    ref = r.headers["x-request-id"]
    assert r.json()["ref"] == ref
    (line,) = [rec.getMessage() for rec in caplog.records if rec.name == "flint.api"]
    assert ref in line and "/api/broken/{symbol}" in line and "503" in line
    assert "ConnectionError" in line and "upstream refused" in line
    assert "abc123" not in line and "SECRETHOLDING" not in line


def test_the_address_in_a_cause_is_logged_without_its_path(caplog):
    """A request error quotes the whole address, symbol or user id included."""
    try:
        try:
            raise ConnectionError("HTTPSConnectionPool(host='yahoo.example', port=443): Max retries exceeded with "
                                  "url: /v8/chart/SECRETHOLDING?range=1y (Caused by NameResolutionError)")
        except ConnectionError:
            raise errors.Unavailable("Try again.")
    except errors.Unavailable as exc:
        from starlette.requests import Request
        errors._log_failure(Request({"type": "http", "state": {}}), 503, exc)
    assert "yahoo.example" in caplog.text and "NameResolutionError" in caplog.text
    assert "SECRETHOLDING" not in caplog.text
    assert errors._cause(ValueError("404 for url: https://api.clerk.com/v1/users/user_1")).count("user_1") == 0


def test_a_handled_404_is_not_logged(failing_client, caplog):
    assert failing_client.get("/api/missing").status_code == 404
    assert not [rec for rec in caplog.records if rec.name == "flint.api"]


# ------------------------------------------------------------ log scrubbing --

@pytest.fixture()
def late_log():
    """A module logger with a handler added after the app has loaded."""
    create_app()
    out = io.StringIO()
    handler = logging.StreamHandler(out)
    logger = logging.getLogger("some_engine")
    logger.addHandler(handler)
    yield logger, out
    logger.removeHandler(handler)


def test_secrets_inside_a_traceback_are_scrubbed(late_log):
    logger, out = late_log
    try:
        raise RuntimeError("call failed: token=tok_12345 password=hunter2")
    except RuntimeError:
        logger.exception("fetch failed")
    text = out.getvalue()
    assert "Traceback" in text and "RuntimeError" in text
    assert "tok_12345" not in text and "hunter2" not in text


def test_secrets_stay_out_of_a_handler_that_formats_the_error_itself(late_log):
    """Vercel's own log handler builds the trace from the error, not from the text we cleaned."""
    logger, _ = late_log
    seen = []

    class Own(logging.Handler):
        def emit(self, record):
            trace = "".join(traceback.format_exception(*record.exc_info)) if record.exc_info else ""
            seen.append(record.getMessage() + trace)

    own = Own()
    logger.addHandler(own)
    try:
        raise RuntimeError("100% failed: token=tok_12345 password=hunter2")
    except RuntimeError:
        logger.exception("fetch of %s failed", "AAPL")
    finally:
        logger.removeHandler(own)
    assert "fetch of AAPL failed" in seen[0] and "Traceback" in seen[0] and "100% failed" in seen[0]
    assert "tok_12345" not in seen[0] and "hunter2" not in seen[0]


def test_a_failed_deep_dive_call_is_logged_without_secrets(monkeypatch, caplog, capsys):
    create_app()

    def refuse(prompt):
        raise RuntimeError("model refused, token=tok_12345")
    monkeypatch.setattr(deep_analysis.llm_router, "PRIMARY", "a-model")
    monkeypatch.setattr(deep_analysis.llm_router, "call_json", refuse)
    assert deep_analysis._narrative("AAPL", "{}") is None
    assert "model refused" in caplog.text
    assert "tok_12345" not in caplog.text + capsys.readouterr().err


def test_a_secret_passed_as_a_log_argument_is_scrubbed(late_log, capsys):
    logger, out = late_log
    logger.warning("retrying with token=%s", "tok_12345")
    logger.warning("sent Authorization: Bearer eyJhbGciOi.abc.def")
    text = out.getvalue()
    assert "retrying with token=[redacted]" in text and "Bearer [redacted]" in text
    assert "tok_12345" not in text + capsys.readouterr().err


def test_a_secret_in_a_server_message_is_scrubbed():
    create_app()
    out = io.StringIO()
    handler, logger = logging.StreamHandler(out), logging.getLogger("uvicorn.error")
    logger.addHandler(handler)
    try:
        logger.error("bad request token=tok_12345")
    finally:
        logger.removeHandler(handler)
    assert "token=[redacted]" in out.getvalue()


@pytest.mark.parametrize("line", [
    'FATAL:  password authentication failed for user "flint_app"',
    'File "flint_api/security.py", line 43, in verify_token\n    claims = jwt.decode(',
])
def test_a_line_without_a_secret_is_logged_whole(late_log, line):
    logger, out = late_log
    logger.warning(line)
    assert line in out.getvalue()


def test_a_password_in_a_broken_database_address_is_scrubbed(late_log):
    """What db.migrate writes when DATABASE_URL holds a comment: no scheme and no host, but a real password."""
    logger, out = late_log
    logger.warning('missing "=" after "//flint_app:S3cretPassword@None#" in connection info string')
    assert "S3cretPassword" not in out.getvalue() and "//flint_app:[redacted]@None" in out.getvalue()


def test_uvicorn_access_lines_still_format(late_log):
    from uvicorn.logging import AccessFormatter
    out = io.StringIO()
    handler = logging.StreamHandler(out)
    handler.setFormatter(AccessFormatter("%(client_addr)s %(request_line)s %(status_code)s", use_colors=False))
    logger = logging.getLogger("uvicorn.access")
    logger.addHandler(handler)
    try:
        logger.warning('%s - "%s %s HTTP/%s" %d', "1.2.3.4:5", "GET", "/api/x?token=abc123", "1.1", 200)
    finally:
        logger.removeHandler(handler)
    assert "GET /api/x?token=[redacted] HTTP/1.1 200" in out.getvalue()


# -------------------------------------------------------------------- Clerk --

def test_clerk_unreachable_is_a_503_and_logged(client, monkeypatch, caplog):
    monkeypatch.setattr(security, "settings", dataclasses.replace(
        settings, clerk_jwt_key="", clerk_issuer="http://127.0.0.1:1"))
    monkeypatch.setattr(security, "_jwk_client", None)
    r = client.get("/api/session", headers={"Authorization": f"Bearer {_kid_token()}"})
    assert r.status_code == 503 and "again" in r.json()["error"]
    assert "PyJWKClientConnectionError" in caplog.text


def _kid_token() -> str:
    import jwt
    from conftest import PRIVATE_PEM
    return jwt.encode({"sub": "user_a"}, PRIVATE_PEM, algorithm="RS256", headers={"kid": "k1"})


# --------------------------------------------------------- account deletion --

class _Clerk:
    def __init__(self, code, body=None):
        self.status_code, self._body = code, body or {}

    def json(self):
        return self._body


@pytest.fixture()
def clerk(monkeypatch):
    import flint_api.routers.me as me
    monkeypatch.setattr(me, "_clerk", lambda method, uid: _Clerk(
        200, {"email_addresses": [{"email_address": "a@b.co"}]}))


def _user_rows(uid: str) -> int:
    with db.pool().connection() as conn, conn.transaction():
        conn.execute("select set_config('app.user_id', %s, true)", (uid,))
        return conn.execute("select count(*) as n from users").fetchone()["n"]


@needs_db
def test_the_next_poll_does_not_bring_a_deleted_account_back(client, user, clerk):
    assert client.get("/api/me", headers=auth(user)).status_code == 200
    r = client.request("DELETE", "/api/me", headers=auth(user), json={"confirm_email": "a@b.co"})
    assert r.status_code == 200 and r.json() == {"deleted": True}
    # An open tab polls again with a token that is still valid.
    assert client.get("/api/me", headers=auth(user)).status_code == 401
    assert _user_rows(user) == 0


@needs_db
def test_another_instance_says_the_account_is_gone_too(client, user, clerk):
    client.request("DELETE", "/api/me", headers=auth(user), json={"confirm_email": "a@b.co"})
    db._known_users.add(user)  # an instance that served this user before the deletion skips the check
    r = client.get("/api/me", headers=auth(user))
    assert r.status_code == 401 and "deleted" in r.json()["error"]
    assert client.get("/api/me", headers=auth(user)).status_code == 401 and _user_rows(user) == 0


@needs_db
def test_a_poll_that_arrives_during_the_deletion_does_not_bring_it_back(user):
    with db.user_tx(user):
        pass
    db.forget_user(user)  # the poll lands on another server instance
    seen = []

    def poll():
        try:
            with db.user_tx(user):
                seen.append("let in")
        except errors.Unauthorized:
            seen.append("refused")

    with db.user_tx(user) as conn:
        db.forget_user(user)
        db.delete_user(conn, user)
        thread = threading.Thread(target=poll)
        thread.start()
        time.sleep(0.3)
    thread.join(10)
    assert seen == ["refused"] and _user_rows(user) == 0


@needs_db
def test_deleting_the_account_clears_broker_cookies_and_ends_their_sessions(client, user, clerk, monkeypatch):
    from datetime import datetime, timedelta, timezone

    from flint_api.brokers import ADAPTERS
    monkeypatch.setattr(secretbox, "settings", dataclasses.replace(
        settings, broker_token_key=base64.b64encode(b"k" * 32).decode()))
    ended = []
    monkeypatch.setattr(ADAPTERS["zerodha"], "logout", lambda token, uid, app: ended.append(token))

    now = datetime.now(timezone.utc)
    jar = broker_jar.Jar(user, "")
    connection = broker_jar.Connection(
        id=str(uuid.uuid4()), broker="zerodha", broker_user_id="AB1234", broker_user_name=None,
        access_token="live-token", expires_at=now + timedelta(hours=1), connected_at=now,
        keep_until=now + timedelta(days=7), app={"api_key": "k", "api_secret": "s"})
    jar.save(connection)
    jar.issue_state("fyers", {"a": {}})
    sent = "; ".join(f'{c["name"]}={c["value"]}' for c in json.loads(jar.headers()[broker_jar.RESPONSE_HEADER]))

    r = client.request("DELETE", "/api/me", json={"confirm_email": "a@b.co"},
                       headers={**auth(user), broker_jar.REQUEST_HEADER: sent})
    assert r.status_code == 200
    cleared = {c["name"]: c["value"] for c in json.loads(r.headers[broker_jar.RESPONSE_HEADER])}
    assert cleared == {connection.cookie: None, broker_jar.STATE_COOKIE: None}
    assert ended == ["live-token"]


@needs_db
def test_a_broker_problem_after_the_deletion_does_not_look_like_a_failed_deletion(client, user, clerk, monkeypatch):
    monkeypatch.setattr(secretbox, "settings", dataclasses.replace(settings, broker_token_key=""))
    sealed = base64.urlsafe_b64encode(b"\x01" + b"x" * 60).decode().rstrip("=")
    r = client.request("DELETE", "/api/me", json={"confirm_email": "a@b.co"},
                       headers={**auth(user), broker_jar.REQUEST_HEADER: f"pb_{uuid.uuid4().hex}={sealed}"})
    assert r.status_code == 200 and r.json() == {"deleted": True}


@needs_db
def test_one_failing_broker_does_not_keep_the_other_logins(client, user, clerk, monkeypatch):
    from datetime import datetime, timedelta, timezone

    from flint_api.brokers import ADAPTERS
    monkeypatch.setattr(secretbox, "settings", dataclasses.replace(
        settings, broker_token_key=base64.b64encode(b"k" * 32).decode()))
    ended, now, jar = [], datetime.now(timezone.utc), broker_jar.Jar(user, "")

    def broken(*_):
        raise RuntimeError("an answer nobody expected")
    monkeypatch.setattr(ADAPTERS["zerodha"], "logout", broken)
    monkeypatch.setattr(ADAPTERS["upstox"], "logout", lambda token, uid, app: ended.append(token))
    cookies = {broker_jar.STATE_COOKIE}
    for i, broker in enumerate(("zerodha", "upstox")):
        c = broker_jar.Connection(
            id=str(uuid.uuid4()), broker=broker, broker_user_id="AB1234", broker_user_name=None,
            access_token=broker, expires_at=now + timedelta(hours=1), connected_at=now + timedelta(seconds=i),
            keep_until=now + timedelta(days=7))
        jar.save(c)
        cookies.add(c.cookie)
    jar.issue_state("fyers", {"a": {}})
    sent = "; ".join(f'{c["name"]}={c["value"]}' for c in json.loads(jar.headers()[broker_jar.RESPONSE_HEADER]))
    r = client.request("DELETE", "/api/me", json={"confirm_email": "a@b.co"},
                       headers={**auth(user), broker_jar.REQUEST_HEADER: sent})
    assert r.status_code == 200 and ended == ["upstox"]
    assert {c["name"] for c in json.loads(r.headers[broker_jar.RESPONSE_HEADER])} == cookies


# ------------------------------------------------------------ journal purge --

def _note(uid: str, deleted_days_ago: int | None) -> str:
    with db.user_tx(uid) as conn:
        return str(conn.execute(
            "insert into journal_entries (user_id, symbol, entry, deleted_at) "
            "values (%s, 'AAPL', '{}', now() - make_interval(days => %s)) returning id",
            (uid, deleted_days_ago)).fetchone()["id"])


@needs_db
def test_opening_the_journal_removes_notes_deleted_over_30_days_ago(client, user):
    live, recent, old = _note(user, None), _note(user, 29), _note(user, 31)
    assert [e["id"] for e in client.get("/api/journal", headers=auth(user)).json()["entries"]] == [live]
    with db.user_tx(user) as conn:
        left = {str(r["id"]) for r in conn.execute("select id from journal_entries").fetchall()}
    assert left == {live, recent} and old not in left


@needs_db
def test_the_app_role_can_only_remove_notes_past_the_restore_window(user):
    live, recent, old = _note(user, None), _note(user, 29), _note(user, 31)
    with db.user_tx(user) as conn:
        gone = [str(r["id"]) for r in conn.execute("delete from journal_entries returning id").fetchall()]
    assert gone == [old]


# ----------------------------------------------------------- migration tool --

@pytest.fixture()
def scratch(monkeypatch, tmp_path):
    """The real tool against the test database, with its own migration files.
    Tables go in pg_temp, so nothing is left behind and no owner role is needed."""
    monkeypatch.setattr(migrate, "MIGRATIONS", tmp_path)
    url = make_conninfo(settings.database_url_app, options="-c search_path=pg_temp")
    monkeypatch.setattr(migrate, "_owner_url", lambda: url)
    (tmp_path / "0001_a.sql").write_text("create table a (id int);")
    return tmp_path, url


def _run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["migrate", *args])
    migrate.main()


@needs_db
def test_migrate_names_the_target_and_pending_files_first(scratch, monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda *_: pytest.fail("a local database needs no confirmation"))
    _run(monkeypatch)
    lines = capsys.readouterr().out.splitlines()
    with psycopg.connect(scratch[1]) as conn:
        host, name = conn.info.host, conn.info.dbname
    before = "\n".join(lines[:lines.index("applied 0001_a.sql")])
    assert host in before and name in before and "0001_a.sql" in before


@needs_db
def test_migrate_changes_nothing_on_a_remote_host_until_its_name_is_typed(scratch, monkeypatch, capsys):
    """The host, because every Neon branch of a project has the same database name."""
    monkeypatch.setattr(migrate, "_LOCAL_HOSTS", ())
    with psycopg.connect(scratch[1]) as conn:
        name, dbname = conn.info.host.split(".")[0], conn.info.dbname
    monkeypatch.setattr("builtins.input", lambda *_: "yes")
    with pytest.raises(SystemExit):
        _run(monkeypatch)
    with pytest.raises(SystemExit):
        _run(monkeypatch, "--yes-change", dbname)
    assert "applied" not in capsys.readouterr().out
    monkeypatch.setattr("builtins.input", lambda *_: name)
    _run(monkeypatch)
    monkeypatch.setattr("builtins.input", lambda *_: pytest.fail("the flag already named the host"))
    _run(monkeypatch, "--yes-change", name)
    assert capsys.readouterr().out.count("applied 0001_a.sql") == 2


@needs_db
def test_app_role_flag_never_changes_an_existing_password(scratch, monkeypatch, capsys):
    monkeypatch.setattr(migrate, "_set_app_role", lambda *_: pytest.fail("flint_app already exists"))
    _run(monkeypatch, "--app-role")
    out = capsys.readouterr().out
    assert "--rotate-app-password" in out and "DATABASE_URL_APP in .env wasn't changed" in out


@needs_db
def test_migrate_says_when_the_app_would_use_another_database(scratch, monkeypatch, capsys):
    """A dev branch comes with production's flint_app. With production's address still in .env, the local API writes there."""
    env = scratch[0] / "env"
    monkeypatch.setattr(migrate, "ENV_FILE", env)
    with psycopg.connect(scratch[1]) as conn:
        here = conn.info.host
    for host, named in (("ep-production.neon.tech", True), (here, False)):
        env.write_text(f"DATABASE_URL_APP=postgresql://flint_app:s3cret@{host}/neondb\n")
        _run(monkeypatch, "--app-role")
        out = capsys.readouterr().out
        assert ("another database" in out) is named and "s3cret" not in out
        assert not named or "ep-production.neon.tech" in out


def test_a_pooled_address_is_not_another_database():
    assert migrate._same_host("ep-a-pooler.eu.neon.tech", "ep-a.eu.neon.tech")
    assert not migrate._same_host("ep-a.eu.neon.tech", "ep-b.eu.neon.tech")


def test_blank_values_in_the_example_file_are_blank_once_copied():
    """A comment after the = becomes the value, and db.migrate would build the app's address from it."""
    values = dotenv_values(f"{ROOT}/.env.example")
    assert values and not [k for k, v in values.items() if v and "#" in v]


@needs_db
def test_rotating_the_password_is_its_own_flag_and_names_vercel(scratch, monkeypatch, capsys):
    changed = []
    monkeypatch.setattr(migrate, "_set_app_role", lambda _conn, verb: changed.append(verb))
    _run(monkeypatch, "--rotate-app-password")
    assert changed == ["alter role"] and "If this is production, update DATABASE_URL_APP on Vercel" in capsys.readouterr().out


@needs_db
def test_each_migration_runs_under_a_lock_limit_and_one_runner_at_a_time(scratch):
    files, url = scratch
    (files / "0001_a.sql").write_text(
        "create table seen as select current_setting('lock_timeout') as lock_timeout, "
        "(select count(*) from pg_locks where locktype = 'advisory' and pid = pg_backend_pid()) as held;"
        # As if another runner had applied the next file while this one waited.
        "insert into schema_migrations (name) values ('0002_b.sql');")
    (files / "0002_b.sql").write_text("create table applied_twice (id int);")
    with psycopg.connect(url, autocommit=True) as conn:
        migrate.apply_migrations(conn, migrate.pending_files(conn))
        assert conn.execute("select lock_timeout, held from seen").fetchone() == ("5s", 1)
        assert conn.execute("select to_regclass('applied_twice')").fetchone() == (None,)


# ------------------------------------------------------- the tests themselves --

def test_the_tests_never_use_the_database_named_in_env():
    """.env can name production, and these tests create and delete users."""
    import os
    assert os.environ["DATABASE_URL_APP"] == settings.database_url_app == os.environ.get("TEST_DATABASE_URL_APP", "")


def test_on_github_a_missing_test_database_is_a_failure_not_a_skip():
    import os
    import subprocess
    env = {k: v for k, v in os.environ.items() if k != "TEST_DATABASE_URL_APP"} | {"CI": "true"}
    run = subprocess.run([sys.executable, "-m", "pytest", "-q", "--co", "tests/test_usage.py"],
                         cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
    assert run.returncode != 0 and "TEST_DATABASE_URL_APP" in run.stdout + run.stderr


# ------------------------------------------------------------- requirements --

def test_every_installed_package_has_an_exact_version():
    import re
    from pathlib import Path
    root = Path(ROOT)
    pin = re.compile(r"^([A-Za-z0-9._-]+)(?:\[[^\]]+\])?==([^\s;]+)")

    def pins(name):
        lines = [ln for ln in (root / name).read_text().splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        assert all(pin.match(ln) for ln in lines)
        return {re.sub(r"[-_.]+", "-", m[1]).lower(): m[2] for m in map(pin.match, lines)}

    wanted, locked = pins("requirements.in"), pins("requirements.txt")
    assert wanted.items() <= locked.items()
    # Packages nobody lists by hand, but every install brings.
    assert {"starlette", "pydantic", "cryptography", "urllib3", "curl-cffi", "psycopg-binary"} <= set(locked)
