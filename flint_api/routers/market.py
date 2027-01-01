"""Market-wide data: search, quotes, charts, overview, pulse, FX, discovery, movers."""
from typing import Annotated, Literal

from datetime import datetime, timezone

import pandas as pd
from fastapi import APIRouter, Depends, Query, Response
from pydantic import StringConstraints

import company_lookup
import data_source
import levels_engine
import movers_engine
import nse_segments
import pulse_engine
import screener_engine

from ..errors import AppError, NotFound, Unavailable
from ..ratelimit import limit
from ..validators import RegistryId, Symbol, SymbolList, split_symbols
from ._common import cache, unwrap

router = APIRouter(tags=["market"])
standard = Depends(limit("standard"))

_SEARCH_FIELDS = ("symbol", "shortname", "longname", "quoteType", "exchDisp", "exchange")


@router.get("/search", dependencies=[standard])
def search(response: Response, q: Annotated[str, Query(min_length=1, max_length=64)]):
    q = " ".join(q.split()).lower()
    if not q:
        return {"quotes": []}
    data = data_source.get_json_cached(f"search:{q}", "https://query1.finance.yahoo.com/v1/finance/search",
                                       {"q": q, "quotesCount": 8, "newsCount": 0}, fresh_ttl=600, spaced=False)
    if data is None:
        raise Unavailable("Search is unavailable right now. Try again in a moment.")
    quotes = [{k: item.get(k) for k in _SEARCH_FIELDS if item.get(k) is not None}
              for item in (data.get("quotes") or []) if item.get("symbol")]
    cache(response, 300)
    return {"quotes": quotes}


def _quote(symbol: str) -> dict:
    q = data_source.get_quote(symbol)
    if q.get("unknown"):
        raise NotFound(q["error"])
    return unwrap(q)


@router.get("/quote", dependencies=[standard])
def quote(response: Response, symbol: Symbol):
    q = _quote(symbol)
    cache(response, 30)
    return q


@router.get("/quotes", dependencies=[standard])
def quotes(response: Response, symbols: SymbolList):
    """Quotes and a month of daily closes for up to 250 symbols (comma separated),
    one Yahoo call per 20, for watchlist rows."""
    wanted = split_symbols(symbols)
    cache(response, 30)
    return data_source.get_quotes(wanted)


@router.get("/companies", dependencies=[standard])
def companies(response: Response, symbols: SymbolList):
    """Name, kind, sector and industry for up to 250 symbols (comma separated)."""
    result = company_lookup.get_companies(split_symbols(symbols))
    if result["missing"]:  # asking again finds more
        response.headers["Cache-Control"] = "no-store"
    else:
        cache(response, 86400)
    return result


@router.get("/chart", dependencies=[standard])
def chart(response: Response, symbol: Symbol,
          interval: Annotated[str, Query(max_length=8)] = "1d",
          range: Annotated[str, Query(max_length=8)] = "1y"):  # noqa: A002 (public param name)
    if interval not in data_source.VALID_INTERVALS:
        raise AppError(f'Unsupported interval. Use one of: {", ".join(data_source.VALID_INTERVALS)}.')
    effective = data_source.clamp_range(interval, range)
    records = data_source.get_ohlc(symbol, range_=effective, interval=interval)
    if not records:  # nothing, or bars of another size than the ones asked for
        if data_source.is_unknown(symbol):
            raise NotFound(data_source.unknown_quote(symbol)["error"])
        raise Unavailable("We couldn't get this chart. Try another timeframe, or try again in a minute.")
    intraday = interval not in ("1d", "1wk", "1mo")
    quotes = []
    for r in records:
        ts = pd.Timestamp(r["t"])
        quotes.append({
            "time": int(ts.timestamp()) if intraday else ts.strftime("%Y-%m-%d"),
            "open": r["o"], "high": r["h"], "low": r["l"], "close": r["c"], "volume": r["v"],
        })
    cache(response, 300)
    return {"symbol": symbol, "interval": interval, "range": effective,
            "range_clamped": effective != range, "requested_range": range,
            "exchange_timezone": data_source.exchange_timezone(symbol),
            "intraday": intraday, "count": len(quotes), "quotes": quotes}


@router.get("/trending", dependencies=[standard])
def trending(response: Response):
    result = data_source.get_trending()
    if result:  # an empty list is an outage, so it isn't cached
        cache(response, 120)
    return result


@router.get("/market-overview", dependencies=[standard])
def market_overview(response: Response):
    result = unwrap(data_source.get_market_overview())
    cache(response, 120)
    return result


def _scan(response: Response, result: dict, seconds: int):
    # An outage scan (nothing parsed) must not be cached past upstream recovery.
    if result.get("parsed") == 0:
        response.headers["Cache-Control"] = "no-store"
    else:
        cache(response, seconds)
    return result


@router.get("/discover", dependencies=[standard])
def discover(response: Response, universe: RegistryId = "us_large", all: bool = False):  # noqa: A002
    try:
        return _scan(response, screener_engine.get_discover(universe, include_untagged=all), 300)
    except screener_engine.UnknownUniverseError as e:
        raise AppError(str(e))


@router.get("/screens", dependencies=[standard])
def screens(response: Response):
    cache(response, 600)  # NSE is asked for a list that failed again after ten minutes
    # The universe picker on the Screens tab needs the list before any scan runs.
    return {**screener_engine.list_screens(), "universes": screener_engine._universe_index()}


@router.get("/screens/run", dependencies=[standard])
def screens_run(response: Response, id: RegistryId, universe: RegistryId = "us_large"):  # noqa: A002
    try:
        return _scan(response, screener_engine.run_screen(id, universe), 300)
    except screener_engine.UnknownScreenError as e:
        raise NotFound(str(e))
    except screener_engine.UnknownUniverseError as e:
        raise AppError(str(e))


@router.get("/levels", dependencies=[standard])
def levels(response: Response, universe: RegistryId = "us_large",
           side: Literal["all", "support", "resistance"] = "all",
           limit_: Annotated[int, Query(alias="limit", ge=1, le=200)] = 40):
    try:
        return _scan(response, levels_engine.get_levels(universe, limit=limit_, side=side), 300)
    except screener_engine.UnknownUniverseError as e:
        raise AppError(str(e))


@router.get("/movers/scopes", dependencies=[standard])
def movers_scopes(response: Response):
    try:
        result = movers_engine.get_scopes()
    except nse_segments.SegmentsUnavailableError as e:
        raise Unavailable(str(e))
    cache(response, 600)
    return result


def _board(response: Response, result: dict):
    # A partial board is still warming; caching it would outlive the warm.
    if result["partial"] or result["priced"] == 0:
        response.headers["Cache-Control"] = "no-store"
    else:
        cache(response, 60)
    return result


@router.get("/movers", dependencies=[standard])
def movers(response: Response, scope: RegistryId = "allnse",
           min_move: Annotated[float, Query(ge=0, le=100)] = movers_engine.DEFAULT_MIN_MOVE,
           limit_: Annotated[int, Query(alias="limit", ge=1, le=100)] = 20):
    try:
        return _board(response, movers_engine.get_movers(scope, min_move_pct=min_move, limit=limit_))
    except nse_segments.UnknownScopeError as e:
        raise AppError(str(e))
    except nse_segments.SegmentsUnavailableError as e:
        raise Unavailable(str(e))


@router.get("/markets/pulse", dependencies=[standard])
def market_pulse(response: Response, market: Literal["in", "us"] = "in"):
    """Headline indices, breadth and sectors for one market."""
    result = unwrap(pulse_engine.get_pulse(market))
    cache(response, 60)
    return result


@router.get("/markets/moves", dependencies=[standard])
def market_moves(response: Response, market: Literal["in", "us"] = "in"):
    """The day's move of every large company in one market, small enough to draw them all."""
    try:
        return _board(response, movers_engine.get_moves(market))
    except nse_segments.SegmentsUnavailableError as e:
        raise Unavailable(str(e))


FxPair = Annotated[str, StringConstraints(strip_whitespace=True, to_upper=True, pattern=r"^[A-Za-z]{6}$")]


@router.get("/fx", dependencies=[standard])
def fx(response: Response, pair: FxPair):
    """One FX rate with its source and time, e.g. pair=USDINR (INR per USD)."""
    base, quote = pair[:3], pair[3:]
    if base == quote:
        raise AppError("Pick two different currencies.")
    q = _quote(f"{pair}=X")
    rate = q.get("regularMarketPrice")
    if not isinstance(rate, (int, float)) or rate <= 0:
        raise Unavailable("That exchange rate is unavailable right now.")
    rate = data_source.get_fx_rate(base, quote) or rate  # with more decimals when it's small, as orders use it
    ts = q.get("regularMarketTime")
    cache(response, 60)
    return {"pair": pair, "base": base, "quote": quote, "rate": rate,
            "source": "Yahoo Finance (delayed)",
            "as_of": datetime.fromtimestamp(ts, timezone.utc).isoformat() if isinstance(ts, (int, float)) else None,
            "stale": bool(q.get("stale"))}
