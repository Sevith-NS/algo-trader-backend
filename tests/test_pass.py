"""The lock on the paid part, and how the app runs with and without that part.
Nothing here needs the paid part itself, because it isn't in this project."""
import base64
import dataclasses
import hashlib
import hmac
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import APIRouter, Depends
from fastapi.testclient import TestClient

from conftest import auth
from flint_api import security, settings
from flint_api.main import create_app

# Made by another program, so this shows that the web app and the API agree on what a pass is.
OWNER_KEY = "s1.AAECAwQFBgcICQoLDA0ODw.NBf7w7hX1W2TUeJV4F8mgfk-vuRLBLnK7NpM2eL0-jo"
GOOD = "1900000000.yZxugH_os0qPXpKuUucj7eGupqnCFu5bw9yTepGusw4"
ENDED = "1700000000.N5tmO3jbwDlN74RUPKp9sn_6_GaSOowkq9cktYlLY6Y"
MAC = GOOD.partition(".")[2]


def signed(until, key=base64.urlsafe_b64decode(OWNER_KEY.rpartition(".")[2] + "=")):
    """A pass with the right signature for whatever `until` is."""
    mac = hmac.new(key, f"polaris-owner-pass:{until}".encode(), hashlib.sha256).digest()
    return f"{until}.{base64.urlsafe_b64encode(mac).decode().rstrip('=')}"


@pytest.fixture()
def server(monkeypatch):
    """Sets the owner's key and the time that the lock goes by. It starts in January 2027, between the ends of the two passes."""
    def is_at(key=OWNER_KEY, now=1_800_000_000):
        monkeypatch.setattr(security, "settings", dataclasses.replace(security.settings, owner_key=key))
        monkeypatch.setattr(security, "time", SimpleNamespace(time=lambda: now))
    is_at()
    return is_at


# --------------------------------------------------------- what a good pass is ---

def test_a_pass_from_the_web_app_is_good_until_it_ends(server):
    assert signed(1_900_000_000) == GOOD
    assert security.is_good_pass(GOOD) is True and security.is_good_pass(ENDED) is False
    server(now=1_899_999_999.9)
    assert security.is_good_pass(GOOD) is True
    server(now=1_900_000_000)
    assert security.is_good_pass(GOOD) is False
    server(now=1_699_999_999)
    assert security.is_good_pass(ENDED) is True  # so its end was all that was wrong with it


def test_anything_else_is_refused_and_is_never_an_error(server):
    changed = [f"1900000001.{MAC}", f"2900000000.{MAC}", GOOD[:-1] + "5", GOOD[:-1], GOOD + "A", GOOD + "=", GOOD + "\n", " " + GOOD, GOOD + "." + MAC, GOOD.lower()]
    half = ["", " ", ".", "..", "1900000000", "1900000000.", "." + MAC, MAC]
    odd = [f"１９００００００００.{MAC}", "1900000000." + "é" * 43, "\udcff.\udcff", "\x00", "9" * 5000 + "." + MAC, "1900000000." + "A" * 100_000]
    # The signature is right, and the time isn't written the way a pass writes it. The last one is in milliseconds, so it would never end.
    not_a_time = [signed(until) for until in ("", "abc", "-1", "+1900000000", "01900000000", "1_900_000_000", "1.9e9", "1900000000.0", "９", 1_900_000_000_000)]
    for text in changed + half + odd + not_a_time:
        assert security.is_good_pass(text) is False, ascii(text[:70])


def test_without_a_whole_key_no_pass_is_good(server):
    prefix, salt, key = OWNER_KEY.split(".")
    for setting in ("", "s1", "s1..", key, f"{salt}.{key}", f"s2.{salt}.{key}", f"s1.{salt}", f"s1.{salt[:-1]}.{key}", f"s1.{salt}.{key[:-1]}", f"s1.{salt}.{key}A",
                    f"s1.{salt}==.{key}=", f"s1.{salt}.{key}.{key}", f"s1.{salt}.{key[:-1]}/", f"s1.{salt}.{'é' * 43}", OWNER_KEY + "\n"):
        server(key=setting)
        assert security.is_good_pass(GOOD) is False, ascii(setting)
        assert security.is_good_pass(signed(1_900_000_000, b"")) is False, ascii(setting)  # a missing key isn't an empty one


def test_a_new_password_ends_every_older_pass(server):
    server(key=f"s1.{'A' * 22}.{'A' * 43}")
    assert security.is_good_pass(GOOD) is False
    assert security.is_good_pass(signed(1_900_000_000, bytes(32))) is True


def test_the_key_comes_from_the_environment_and_is_never_printed(monkeypatch):
    monkeypatch.setenv("OWNER_KEY", OWNER_KEY)
    read = settings.load()
    assert read.owner_key == OWNER_KEY and OWNER_KEY not in repr(read)
    monkeypatch.delenv("OWNER_KEY")
    assert settings.load().owner_key == ""


# ------------------------------------------------------------ a locked address ---

@pytest.fixture()
def locked(server):
    """The app with one more router, which has the lock."""
    router = APIRouter(prefix="/locked", dependencies=[Depends(security.require_pass)])

    @router.get("/thing")
    def thing(size: int):
        return {"size": size}

    app = create_app()
    app.include_router(router, prefix="/api")
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def test_a_locked_address_wants_a_sign_in_first(locked):
    for headers in ({}, {"X-Polaris-Pass": GOOD}, {"X-Polaris-Pass": GOOD, "Authorization": "Bearer nonsense"}):
        r = locked.get("/api/locked/thing?size=1", headers=headers)
        assert (r.status_code, r.json()["code"]) == (401, "unauthorized"), headers


def test_then_it_wants_a_good_pass(locked):
    for text in (None, "", ENDED, f"1900000001.{MAC}", "nonsense", b"\xff\xfe.\xe9"):
        for address in ("/api/locked/thing?size=1", "/api/locked/thing"):  # without a pass, nobody learns what an address wants to know
            r = locked.get(address, headers={**auth(), **({} if text is None else {"X-Polaris-Pass": text})})
            assert r.status_code == 403 and r.json() == {"error": "This part of Polaris isn’t open yet.", "code": "not_open"}, text
            assert r.headers["cache-control"] == "private, no-store", text  # so nobody keeps a refusal, and it opens at once
    r = locked.get("/api/locked/thing?size=1", headers={**auth(), "X-Polaris-Pass": GOOD})
    assert r.status_code == 200 and r.json() == {"size": 1}


def test_a_server_without_a_key_stays_shut(locked, server):
    server(key="")
    assert locked.get("/api/locked/thing?size=1", headers={**auth(), "X-Polaris-Pass": GOOD}).json()["code"] == "not_open"


# --------------------------------------------- with and without the paid part ---

def addresses(app):
    return [path for path in app.openapi()["paths"] if path.startswith("/api/institutions")]


def test_the_app_runs_without_the_paid_part(monkeypatch):
    monkeypatch.setitem(sys.modules, "paid", None)  # how Python writes down that a package can't be found
    app = create_app()
    assert addresses(app) == []
    with TestClient(app) as c:
        assert c.get("/api/health").json() == {"status": "ok"}


@pytest.fixture()
def paid(monkeypatch, tmp_path):
    """Puts another package in the place of the paid part, with this text as its routes.py."""
    def holds(routes):
        (tmp_path / "paid").mkdir()
        (tmp_path / "paid" / "__init__.py").touch()
        if routes is not None:
            (tmp_path / "paid" / "routes.py").write_text(routes)
        monkeypatch.syspath_prepend(tmp_path)
        for name in ("paid", "paid.routes"):
            monkeypatch.setitem(sys.modules, name, None)  # so that what was there comes back after the test
            del sys.modules[name]
    return holds


def test_the_paid_part_is_there_when_its_folder_is(paid):
    paid("from fastapi import APIRouter\nrouter = APIRouter(prefix='/institutions')\nrouter.get('/thing')(lambda: 1)")
    assert addresses(create_app()) == ["/api/institutions/thing"]


@pytest.mark.parametrize("routes, error, says", [
    ("import not_installed_here", ModuleNotFoundError, "not_installed_here"),
    ("from paid import not_written_yet", ImportError, "not_written_yet"),
    ("import paid.not_written_yet", ModuleNotFoundError, "not_written_yet"),
    ("1 / 0", ZeroDivisionError, "division by zero"),
    (None, ModuleNotFoundError, "paid.routes"),
])
def test_a_mistake_in_the_paid_part_stops_the_server(paid, routes, error, says):
    # Otherwise the whole part would be gone, and nothing would say why.
    paid(routes)
    with pytest.raises(error, match=says):
        create_app()


# ----------------------------------------------------- it stays on this computer ---

def test_git_and_vercel_leave_the_paid_part_and_every_copy_of_it_here():
    # On a Mac, Duplicate makes "paid copy" and Compress makes a zip, both right beside the folder.
    def rules(name):
        return (Path(__file__).parent.parent / name).read_text().splitlines()
    assert {"paid*/", "*.zip", "*.tar*", "*.tgz"} <= set(rules(".gitignore"))
    assert "paid*" in rules(".vercelignore")
