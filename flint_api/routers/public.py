"""The one unauthenticated data route: headline market figures for the public
landing page, fetched by the Next.js server (not the browser) once a minute.
Vercel's CDN keeps the answer too, and hands out the last one while it asks.

Abuse can't amplify upstream calls: the snapshot is built at most once per
TTL per process, and every caller gets that same copy. Nobody waits for a
build but the one caller who does it, and no build starts the movers scan.
A build that gets nothing is a 503 and isn't kept, so it never replaces figures.
What leaves this route is index levels and one FX rate, each with its source and
time, and today's price and move of the 12 large companies in _COMPANIES, which
the owner asked for on 2026-12-24. No other stock-level data is published, and
nothing here is per-user.
"""
import threading
import time
from datetime import datetime, timezone

from fastapi import APIRouter, Response

import data_source
import pulse_engine

from ..errors import Unavailable

router = APIRouter(prefix="/public", tags=["public"])

TTL = 60
_lock = threading.Lock()
_snapshot: tuple[float, dict] | None = None

_INDEX_KEYS = ("symbol", "name", "price", "change", "change_pct", "as_of")

# Symbol, name, Yahoo's sector, and its industry when that is banking.
_COMPANIES = (
    ("RELIANCE.NS", "Reliance", "Energy", None),
    ("HDFCBANK.NS", "HDFC Bank", "Financial Services", "Banks"),
    ("ICICIBANK.NS", "ICICI Bank", "Financial Services", "Banks"),
    ("TCS.NS", "TCS", "Technology", None),
    ("INFY.NS", "Infosys", "Technology", None),
    ("BHARTIARTL.NS", "Airtel", "Communication Services", None),
    ("ITC.NS", "ITC", "Consumer Defensive", None),
    ("SUNPHARMA.NS", "Sun Pharma", "Healthcare", None),
    ("AAPL", "Apple", "Technology", None),
    ("MSFT", "Microsoft", "Technology", None),
    ("NVDA", "Nvidia", "Technology", None),
    ("JPM", "JPMorgan", "Financial Services", "Banks"),
)
_MIN_COMPANIES = 6  # with fewer than this, the page shows none


def _market(market: str) -> dict | None:
    p = pulse_engine.get_pulse(market, scan=False)
    if not isinstance(p, dict) or p.get("error"):
        return None
    breadth = p.get("breadth") or None
    return {"label": p.get("label"), "currency": p.get("currency"),
            "session": (p.get("session") or {}).get("state"),
            "indices": [{k: i.get(k) for k in _INDEX_KEYS} for i in p.get("indices") or []
                        if isinstance(i.get("price"), (int, float))],
            "breadth": {k: breadth.get(k) for k in ("universe", "advancing", "declining", "unchanged", "partial")}
                       if breadth else None,
            "source": p.get("source")}


def _iso(ts) -> str | None:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat() if isinstance(ts, (int, float)) else None


def _usdinr() -> dict | None:
    q = data_source.get_quote("USDINR=X")
    rate = (q or {}).get("regularMarketPrice")
    if not isinstance(rate, (int, float)) or rate <= 0 or q.get("error"):
        return None
    prev = q.get("regularMarketPreviousClose") or q.get("previousClose")
    change_pct = round((rate - prev) / prev * 100, 2) if isinstance(prev, (int, float)) and prev > 0 else None
    return {"pair": "USD/INR", "rate": rate, "change_pct": change_pct, "source": "Yahoo Finance (delayed)",
            "as_of": _iso(q.get("regularMarketTime"))}


def _companies() -> list[dict] | None:
    quotes = data_source.get_quotes([symbol for symbol, *_ in _COMPANIES])["quotes"]
    rows = []
    for symbol, name, sector, industry in _COMPANIES:
        quote = quotes[symbol]
        move = data_source.day_move(quote)
        if move is None:
            continue
        market = "in" if symbol.endswith(".NS") else "us"
        rows.append({"symbol": symbol, "name": name, "sector": sector, "industry": industry, "market": market,
                     "currency": pulse_engine.MARKETS[market]["currency"],
                     "price": round(quote["regularMarketPrice"], 2), "change_pct": move,
                     "as_of": _iso(quote.get("regularMarketTime")), "stale": bool(quote.get("stale"))})
    return rows if len(rows) >= _MIN_COMPANIES else None


def _build() -> dict:
    def safe(fn, *args):
        try:
            return fn(*args)
        except Exception:
            return None
    parts = {"india": safe(_market, "in"), "us": safe(_market, "us"), "fx": safe(_usdinr),
             "companies": safe(_companies)}
    if not any(parts.values()):
        raise Unavailable("Market figures are unavailable right now. Try again in a minute.",
                          headers={"Retry-After": "60"})
    return {**parts, "generated_at": datetime.now(timezone.utc).isoformat()}


def _kept(name: str, part: dict | list | None) -> dict | list | None:
    """An earlier part. A market says whether it's open now rather than then, and the companies' prices are old."""
    if part and name == "companies":
        return [{**company, "stale": True} for company in part]
    market = {"india": "in", "us": "us"}.get(name)
    return {**part, "session": pulse_engine.session(market)["state"]} if part and market else part


@router.get("/landing")
def landing(response: Response):
    global _snapshot
    current = _snapshot
    if current is None or time.monotonic() - current[0] > TTL:
        if _lock.acquire(blocking=False):
            try:
                if _snapshot is current:  # or someone finished one just now
                    built = _build()
                    if current:  # a part that failed stays as it was, with its own times
                        built = {k: _kept(k, current[1].get(k)) if v is None else v for k, v in built.items()}
                    _snapshot = (time.monotonic(), built)
                current = _snapshot
            finally:
                _lock.release()
        elif current is None:
            raise Unavailable("Market figures are still loading. Try again in a few seconds.",
                              headers={"Retry-After": "5"})
    whole = None not in current[1].values()  # an answer with a gap isn't handed out for longer
    response.headers["Cache-Control"] = f"public, s-maxage={TTL}" + (", stale-while-revalidate=86400" if whole else "")
    return current[1]
