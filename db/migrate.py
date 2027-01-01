"""Apply SQL migrations to a Postgres database, as the owner role.

    python -m db.migrate                        apply pending migrations
    python -m db.migrate --app-role             also create the flint_app login role if
                                                it's missing, and write DATABASE_URL_APP to .env
    python -m db.migrate --rotate-app-password  give flint_app a new password. The live API
                                                can't connect until Vercel has the new one
    --yes-change NAME                           for scripts: the host name you would type

It prints the host, database and pending files first, and changes a database that
isn't on this machine only after the first part of its host name is typed. The
database name would not do: every Neon branch of a project has the same one.

Secrets never reach stdout: the role password is generated here, written to
.env (gitignored), and set on the role in one step.
"""
import argparse
import os
import secrets
import sys
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit, quote

import psycopg
from dotenv import dotenv_values
from psycopg import sql

ROOT = Path(__file__).resolve().parent.parent
MIGRATIONS = ROOT / "db" / "migrations"
ENV_FILE = ROOT / ".env"
_LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")

sys.path.insert(0, str(ROOT))
from flint_api.settings import settings  # noqa: E402  (loads .env)


def _owner_url() -> str:
    url = settings.database_url_owner or os.environ.get("DATABASE_URL", "")
    if not url:
        sys.exit("DATABASE_URL_UNPOOLED is not set. Run `neon link` first.")
    return url


def _set_env_var(name: str, value: str) -> None:
    text = ENV_FILE.read_text(encoding="utf-8") if ENV_FILE.exists() else ""
    nl = "\r\n" if "\r\n" in text else "\n"
    lines = [ln for ln in text.splitlines() if not ln.startswith(f"{name}=")]
    lines.append(f"{name}={value}")
    ENV_FILE.write_bytes((nl.join(lines) + nl).encode("utf-8"))


def _set_app_role(conn: psycopg.Connection, verb: str) -> None:
    password = secrets.token_urlsafe(32)
    conn.execute(sql.SQL("{} flint_app with login nobypassrls nocreatedb nocreaterole password {}")
                 .format(sql.SQL(verb), sql.Literal(password)))
    # Same host as the pooled owner URL, different credentials.
    pooled = os.environ.get("DATABASE_URL", "") or _owner_url()
    parts = urlsplit(pooled)
    netloc = f"flint_app:{quote(password, safe='')}@{parts.hostname}" + (f":{parts.port}" if parts.port else "")
    _set_env_var("DATABASE_URL_APP", urlunsplit(parts._replace(netloc=netloc)))
    print("flint_app role ready; DATABASE_URL_APP written to .env")


def _same_host(a: str, b: str) -> bool:
    """Neon's pooled and direct addresses name the same database."""
    return a.replace("-pooler", "") == b.replace("-pooler", "")


def pending_files(conn: psycopg.Connection) -> list[Path]:
    done = set()
    if conn.execute("select to_regclass('schema_migrations')").fetchone()[0]:
        done = {r[0] for r in conn.execute("select name from schema_migrations")}
    return sorted(p for p in MIGRATIONS.glob("*.sql") if p.name not in done)


def apply_migrations(conn: psycopg.Connection, pending: list[Path]) -> None:
    for path in pending:
        with conn.transaction():
            # One runner at a time. Transaction-scoped, so it works through Neon's pooler too.
            conn.execute("select pg_advisory_xact_lock(hashtext('polaris migrations'))")
            # A change that waits for a busy table holds up every request behind it.
            conn.execute("set local lock_timeout = '5s'")
            conn.execute("""create table if not exists schema_migrations (
                              name text primary key, applied_at timestamptz not null default now())""")
            conn.execute("revoke all on schema_migrations from public")
            if conn.execute("select 1 from schema_migrations where name = %s", (path.name,)).fetchone():
                continue  # another runner applied it while this one waited
            conn.execute(path.read_text(encoding="utf-8"))
            conn.execute("insert into schema_migrations (name) values (%s)", (path.name,))
        print(f"applied {path.name}")


def _confirm(conn: psycopg.Connection, typed: str | None) -> None:
    if conn.info.host in _LOCAL_HOSTS or conn.info.host.startswith("/"):
        return
    name = conn.info.host.split(".")[0]
    if typed is None:
        typed = input("This database isn't on this machine. Type its host name, up to the first dot, to change it: ")
    if typed != name:
        sys.exit("That isn't this database's host name, so nothing was changed.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--app-role", action="store_true")
    parser.add_argument("--rotate-app-password", action="store_true")
    parser.add_argument("--yes-change", metavar="NAME")
    args = parser.parse_args()
    with psycopg.connect(_owner_url(), autocommit=True) as conn:
        pending = pending_files(conn)
        has_role = conn.execute("select 1 from pg_roles where rolname = 'flint_app'").fetchone()
        create_role = args.app_role and not has_role
        print(f"host      {conn.info.host}")
        print(f"database  {conn.info.dbname}")
        print(f"pending   {', '.join(p.name for p in pending) or 'no migrations'}")
        app_host = urlsplit(dotenv_values(ENV_FILE).get("DATABASE_URL_APP") or "").hostname
        if app_host and not _same_host(app_host, conn.info.host):
            print(f"note      DATABASE_URL_APP in .env names another database, {app_host}")
        if args.app_role and has_role:
            print("flint_app already exists, so its password stays and DATABASE_URL_APP in .env wasn't changed. "
                  "On a new dev branch, run this again with --rotate-app-password instead.")
        if not (pending or create_role or args.rotate_app_password):
            return
        _confirm(conn, args.yes_change)
        if create_role:
            _set_app_role(conn, "create role")
        elif args.rotate_app_password:
            _set_app_role(conn, "alter role")
            print("If this is production, update DATABASE_URL_APP on Vercel and redeploy now. "
                  "The live API can't connect until you do.")
        apply_migrations(conn, pending)


if __name__ == "__main__":
    main()
