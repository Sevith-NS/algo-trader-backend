"""The public landing snapshot: no auth, one upstream build per TTL, and nothing in the
payload but index levels, one FX rate and the day of 12 fixed large companies."""
from types import SimpleNamespace

import pytest

from flint_api.routers import public

# The owner's list of 24 December 2026, in the order the page shows it.
COMPANIES = [
    ("RELIANCE.NS", "Reliance", "Energy", None), ("HDFCBANK.NS", "HDFC Bank", "Financial Services", "Banks"),
    ("ICICIBANK.NS", "ICICI Bank", "Financial Services", "Banks"), ("TCS.NS", "TCS", "Technology", None),
    ("INFY.NS", "Infosys", "Technology", None), ("BHARTIARTL.NS", "Airtel", "Communication Services", None),
    ("ITC.NS", "ITC", "Consumer Defensive", None), ("SUNPHARMA.NS", "Sun Pharma", "Healthcare", None),
    ("AAPL", "Apple", "Technology", None), ("MSFT", "Microsoft", "Technology", None),
    ("NVDA", "Nvidia", "Technology", None), ("JPM", "JPMorgan", "Financial Services", "Banks"),
]
SYMBOLS = [c[0] for c in COMPANIES]


def _fake_pulse(calls):
    def get_pulse(market, scan):
        calls.append(market)
        return {"label": market, "currency": "INR", "session": {"state": "open"},
                "indices": [{"symbol": "^X", "name": "X", "price": 100.0, "change": 1.0, "change_pct": 1.0,
                             "as_of": "t", "spark": [1, 2]}],
                "breadth": {"universe": "u", "advancing": 3, "declining": 2, "unchanged": 0, "partial": False,
                            "priced": 5},
                "source": "Yahoo Finance (delayed)"}
    return get_pulse


@pytest.fixture()
def upstream(monkeypatch):
    """Everything the page is built from, working. `calls` is what was asked for, and
    `quotes` holds fields that differ for one company."""
    up = SimpleNamespace(calls=[], quotes={})

    def get_quotes(symbols):
        up.calls.append(symbols)
        return {"quotes": {s: up.quotes.get(s) or {
            "symbol": s, "regularMarketPrice": 1548.549, "previousClose": 1500.0, "regularMarketTime": 1_700_000_000,
        } for s in symbols}, "closes": {s: [] for s in symbols}}
    monkeypatch.setattr(public, "_snapshot", None)
    monkeypatch.setattr(public.pulse_engine, "get_pulse", _fake_pulse(up.calls))
    monkeypatch.setattr(public.data_source, "get_quote",
                        lambda s: {"regularMarketPrice": 84.0, "regularMarketPreviousClose": 83.0,
                                   "regularMarketTime": 1_700_000_000})
    monkeypatch.setattr(public.data_source, "get_quotes", get_quotes)
    return up


def test_landing_is_public_and_built_once_per_ttl(client, upstream):
    first = client.get("/api/public/landing")
    second = client.get("/api/public/landing")

    assert first.status_code == 200 and second.json() == first.json()
    assert upstream.calls == ["in", "us", SYMBOLS]  # the second request reused the snapshot
    assert first.headers["cache-control"] == "public, s-maxage=60, stale-while-revalidate=86400"
    body = first.json()
    assert set(body["india"]["indices"][0]) == {"symbol", "name", "price", "change", "change_pct", "as_of"}
    assert body["fx"]["rate"] == 84.0 and body["fx"]["change_pct"] == 1.2


def test_landing_survives_an_upstream_failure(client, monkeypatch):
    def boom(*_, **__):
        raise RuntimeError("upstream down")
    monkeypatch.setattr(public, "_snapshot", None)
    monkeypatch.setattr(public.pulse_engine, "get_pulse", boom)
    monkeypatch.setattr(public.data_source, "get_quote", boom)
    monkeypatch.setattr(public.data_source, "get_quotes", boom)

    r = client.get("/api/public/landing")

    assert r.status_code == 503 and r.headers["retry-after"]
    assert public._snapshot is None  # an outage is not kept


# -------------------------------------------------------- the 12 companies ---

def test_landing_shows_the_day_of_twelve_fixed_companies(client, upstream):
    rows = client.get("/api/public/landing").json()["companies"]
    assert [(r["symbol"], r["name"], r["sector"], r["industry"]) for r in rows] == COMPANIES
    assert rows[1] == {"symbol": "HDFCBANK.NS", "name": "HDFC Bank", "sector": "Financial Services",
                       "industry": "Banks", "market": "in", "currency": "INR", "price": 1548.55, "change_pct": 3.24,
                       "as_of": "2023-11-14T22:13:20+00:00", "stale": False}
    assert {(r["market"], r["currency"]) for r in rows[:8]} == {("in", "INR")}
    assert {(r["market"], r["currency"]) for r in rows[8:]} == {("us", "USD")}


def test_no_other_stock_is_on_the_landing(client, upstream):
    """The page is public, so this list only grows when the owner says so."""
    body = client.get("/api/public/landing").json()
    assert set(body) == {"india", "us", "fx", "companies", "generated_at"}
    assert {i["symbol"] for m in ("india", "us") for i in body[m]["indices"]} == {"^X"}
    assert [r["symbol"] for r in body["companies"]] == SYMBOLS


@pytest.mark.parametrize("quote", [
    {"error": "Market data temporarily unavailable."},
    {"regularMarketPrice": None, "previousClose": 100.0, "regularMarketChangePercent": 0},
    {"regularMarketPrice": 100.0, "previousClose": None, "regularMarketChangePercent": 0},  # not "unchanged"
])
def test_a_company_without_a_price_or_a_change_is_left_out(client, upstream, quote):
    upstream.quotes = {"TCS.NS": quote}
    r = client.get("/api/public/landing")
    assert [c["symbol"] for c in r.json()["companies"]] == [s for s in SYMBOLS if s != "TCS.NS"]
    assert r.headers["cache-control"] == "public, s-maxage=60, stale-while-revalidate=86400"


def test_a_price_from_before_an_outage_says_so(client, upstream):
    """Yahoo is failing, so the shared cache hands out the last price it has, marked."""
    upstream.quotes = {"TCS.NS": {"symbol": "TCS.NS", "regularMarketPrice": 3800.0, "previousClose": 3900.0,
                                  "regularMarketTime": 1_700_000_000, "stale": True}}
    rows = client.get("/api/public/landing").json()["companies"]
    assert [r["symbol"] for r in rows if r["stale"]] == ["TCS.NS"]


@pytest.mark.parametrize("priced,shown", [(6, True), (5, False)])
def test_fewer_than_six_companies_are_not_shown_at_all(client, upstream, priced, shown):
    upstream.quotes = {s: {"symbol": s, "error": "x"} for s in SYMBOLS[priced:]}
    r = client.get("/api/public/landing")
    body = r.json()
    assert (body["companies"] is not None) is shown and body["india"] and body["us"] and body["fx"]
    assert ("stale-while-revalidate" in r.headers["cache-control"]) is shown  # a gap is kept for a minute only


def test_companies_that_fail_break_nothing_and_keep_their_last_figures(client, upstream, monkeypatch):
    first = client.get("/api/public/landing").json()
    built, body = public._snapshot
    monkeypatch.setattr(public, "_snapshot", (built - 2 * public.TTL, body))

    def boom(symbols):
        raise RuntimeError("upstream down")
    monkeypatch.setattr(public.data_source, "get_quotes", boom)
    again = client.get("/api/public/landing").json()
    assert again["companies"] == [{**c, "stale": True} for c in first["companies"]]
    assert again["generated_at"] != first["generated_at"]

    monkeypatch.setattr(public, "_snapshot", None)  # and with no figures from before
    r = client.get("/api/public/landing")
    assert r.status_code == 200 and r.json()["companies"] is None and r.json()["india"]["indices"]


def test_the_companies_alone_are_still_an_answer(client, upstream, monkeypatch):
    """Only a page with nothing on it at all is a 503."""
    monkeypatch.setattr(public.pulse_engine, "get_pulse", lambda market, scan: {"error": "down"})
    monkeypatch.setattr(public.data_source, "get_quote", lambda s: {"error": "down"})
    r = client.get("/api/public/landing")
    assert r.status_code == 200 and len(r.json()["companies"]) == 12
    assert r.json()["india"] is r.json()["us"] is r.json()["fx"] is None
