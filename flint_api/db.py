"""Postgres access scoped to one user.

All user data goes through `user_tx(user_id)`. It opens a transaction as the
least-privilege flint_app role and sets `app.user_id` for that transaction
only, so row-level security filters every statement to the caller's rows.
The id comes from the verified Clerk token, never from the request body.
"""
import logging
import threading
from contextlib import contextmanager, nullcontext
from typing import Iterator

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool, TooManyRequests

from .errors import Unauthorized
from .settings import settings

log = logging.getLogger("flint.api")

# The last file in db/migrations, which isn't deployed with the API. /api/health/ready
# answers 503 until the database has it.
NEWEST_MIGRATION = "0009_alert_firing_level.sql"

_ROLE_CHECK = "select rolsuper or rolbypassrls as unsafe from pg_roles where rolname = current_user"

# How long a request waits for a connection, and how long one attempt to connect may take.
WAIT_SECONDS = 5
_MAX_CONNECTIONS = 10
# Requests share 40 threads. Past this many waiting for a connection, the next
# is refused at once, so a hung database can't take the threads other routes need.
# The pool's own max_waiting also counts requests that have timed out, so after a
# long outage it would refuse everyone for good.
_MAX_WAITING = 20
_waiting = threading.Semaphore(_MAX_WAITING)

_pool: ConnectionPool | None = None
_pool_lock = threading.Lock()  # one pool, however many requests arrive first


def _refuse_unsafe_role(conn: psycopg.Connection) -> None:
    """Row-level security is all that separates users, and the owner role skips
    it. A pasted owner URL must fail, not serve everyone's data to everyone."""
    if conn.execute(_ROLE_CHECK).fetchone()["unsafe"]:
        conn.close()
        raise psycopg.OperationalError("DATABASE_URL_APP uses a role that bypasses row-level security. Use flint_app.")


def pool() -> ConnectionPool:
    global _pool
    with _pool_lock:
        if _pool is None:
            if not settings.database_url_app:
                raise psycopg.OperationalError("DATABASE_URL_APP is not set")
            _pool = ConnectionPool(
                settings.database_url_app,
                min_size=0, max_size=_MAX_CONNECTIONS, open=True,
                timeout=WAIT_SECONDS, configure=_refuse_unsafe_role,
                # Past this the next request connects anew. The default pauses for up to minutes.
                reconnect_timeout=WAIT_SECONDS,
                # Neon's pooler runs in transaction mode: no server-side prepares.
                # tcp_user_timeout (milliseconds, Linux only) gives up on a connection that has
                # gone silent. Without it, one that died unnoticed blocks its request for minutes.
                kwargs={"autocommit": True, "prepare_threshold": None, "row_factory": dict_row,
                        "connect_timeout": WAIT_SECONDS, "tcp_user_timeout": int(WAIT_SECONDS * 1000)},
            )
        return _pool


@contextmanager
def _borrow() -> Iterator[psycopg.Connection]:
    """pool().connection(), for at most _MAX_WAITING requests waiting at a time."""
    source = pool()
    if not _waiting.acquire(blocking=False):
        raise TooManyRequests("too many requests are waiting for a connection")
    try:
        conn = source.getconn()
    finally:
        _waiting.release()
    try:
        with conn:
            yield conn
    finally:
        source.putconn(conn)


@contextmanager
def connection(sql: str, params: tuple = (), *, transaction: bool = False) -> Iterator[tuple[psycopg.Connection, psycopg.Cursor]]:
    """A connection that has run its first statement, `sql`, and the result.

    Neon closes idle connections when it suspends, and that only shows on the
    next statement. So if the connection turns out to be dead, `sql` runs again
    on another one: it must be safe to repeat. Nothing after it runs twice.
    """
    for more in reversed(range(_MAX_CONNECTIONS + 1)):  # every idle connection may be dead
        conn = result = None
        try:
            with _borrow() as conn, conn.transaction() if transaction else nullcontext():
                result = conn.execute(sql, params)
                yield conn, result
            return
        except psycopg.OperationalError:
            # No connection at all, work already begun, or an error on a live connection.
            if conn is None or result is not None or not conn.closed or not more:
                raise


_known_users: set[str] = set()
DELETED = "This account was deleted. Sign up again to use Polaris."


@contextmanager
def user_tx(user_id: str) -> Iterator[psycopg.Connection]:
    new = user_id not in _known_users
    with connection("select set_config('app.user_id', %s, true)", (user_id,), transaction=True) as (conn, _):
        if new:
            ensure_user(conn, user_id)
        yield conn
    if new:  # only now is the row committed
        _known_users.add(user_id)


def forget_user(user_id: str) -> None:
    _known_users.discard(user_id)


def ensure_user(conn: psycopg.Connection, user_id: str) -> None:
    """First authenticated request creates the user's row; later ones are no-ops."""
    conn.execute("insert into users (id) values (%s) on conflict (id) do nothing", (user_id,))
    # Checked after the insert: during a deletion the insert waits for it to
    # commit, and only then can this see the marker.
    with if_migrated(conn):
        if conn.execute("select 1 from deleted_users where id_hash = sha256(convert_to(%s, 'UTF8'))",
                        (user_id,)).fetchone():
            raise Unauthorized(DELETED)


def delete_user(conn: psycopg.Connection, user_id: str) -> None:
    """Delete the user's rows, and mark the id so an open tab that polls with a
    token that is still valid doesn't create the account again."""
    with if_migrated(conn):
        conn.execute("delete from deleted_users where deleted_at < now() - interval '1 hour'")
        conn.execute("insert into deleted_users (id_hash) values (sha256(convert_to(%s, 'UTF8'))) "
                     "on conflict do nothing", (user_id,))
    conn.execute("delete from users where id = %s", (user_id,))


@contextmanager
def if_migrated(conn: psycopg.Connection) -> Iterator[None]:
    """For statements that need NEWEST_MIGRATION. A deploy can go live before it
    has run, and the rest of the request must still work."""
    try:
        with conn.transaction():
            yield
    except (psycopg.errors.UndefinedTable, psycopg.errors.InsufficientPrivilege) as exc:
        log.error("skipped a statement that needs %s cause=%s", NEWEST_MIGRATION, type(exc).__name__)


def check_ready() -> None:
    """Raises unless the database answers and has the newest migration."""
    applied = False
    try:
        with connection("select 1 from schema_migrations where name = %s", (NEWEST_MIGRATION,)) as (_, found):
            applied = found.fetchone() is not None
    except (psycopg.errors.UndefinedTable, psycopg.errors.InsufficientPrivilege):
        pass  # before 0008 the app role can't read that table
    if not applied:
        raise RuntimeError(f"{NEWEST_MIGRATION} isn't applied")


def close() -> None:
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None
