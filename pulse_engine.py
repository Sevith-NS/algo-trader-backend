"""Market pulse for India and the US: headline indices, breadth and sectors.

Indices and sectors come from one batched Yahoo request per market (cached a
minute, stale-if-error); price, day's change and time are the ones /api/quote
gives. Breadth is honest about its universe:
  - India: advancers/decliners across NIFTY 500, from the movers scan, once it
    has priced at least half the index (a partial scan says so). Until then,
    the NSE sector indices, labelled as such.
  - US: there is no constituent scan, so breadth counts the 11 S&P 500 sector
    ETFs advancing vs declining, and is labelled that way.
Session state uses regular exchange hours on weekdays; exchange holidays are
not modelled, and the response says so.
"""
from datetime import datetime, time, timedelta, timezone

import data_source
import movers_engine
import nse_segments

FX = "USDINR=X"
MIN_SCAN_COVERAGE_PCT = 50.0

MARKETS = {
    "in": {
        "label": "India",
        "currency": "INR",
        "tz": timezone(timedelta(hours=5, minutes=30)),
        "hours": (time(9, 15), time(15, 30)),
        "indices": [("^NSEI", "NIFTY 50"), ("^BSESN", "SENSEX"), ("^NSEBANK", "NIFTY BANK"),
                    ("^INDIAVIX", "INDIA VIX")],
        "sectors": [("^CNXIT", "IT"), ("NIFTY_FIN_SERVICE.NS", "Financial services"),
                    ("^CNXAUTO", "Auto"), ("^CNXPHARMA", "Pharma"), ("^CNXFMCG", "FMCG"),
                    ("^CNXMETAL", "Metal"), ("^CNXENERGY", "Energy"), ("^CNXREALTY", "Realty"),
                    ("^CNXPSUBANK", "PSU banks"), ("^CNXINFRA", "Infrastructure"), ("^CNXMEDIA", "Media")],
    },
    "us": {
        "label": "United States",
        "currency": "USD",
        # Eastern time; DST is approximated from the US rule (2nd Sun Mar - 1st Sun Nov).
        "tz": None,
        "hours": (time(9, 30), time(16, 0)),
        "indices": [("^GSPC", "S&P 500"), ("^IXIC", "Nasdaq Composite"), ("^DJI", "Dow Jones"),
                    ("^RUT", "Russell 2000"), ("^VIX", "VIX")],
        "sectors": [("XLK", "Technology"), ("XLF", "Financials"), ("XLV", "Health care"),
                    ("XLY", "Consumer discretionary"), ("XLC", "Communication services"),
                    ("XLI", "Industrials"), ("XLP", "Consumer staples"), ("XLE", "Energy"),
                    ("XLU", "Utilities"), ("XLRE", "Real estate"), ("XLB", "Materials")],
    },
}


def _us_eastern(now_utc: datetime) -> timezone:
    year = now_utc.year
    march = datetime(year, 3, 8, tzinfo=timezone.utc)
    dst_start = march + timedelta(days=(6 - march.weekday()) % 7, hours=7)       # 2nd Sunday, 02:00 EST
    nov = datetime(year, 11, 1, tzinfo=timezone.utc)
    dst_end = nov + timedelta(days=(6 - nov.weekday()) % 7, hours=6)              # 1st Sunday, 02:00 EDT
    return timezone(timedelta(hours=-4 if dst_start <= now_utc < dst_end else -5))


def session(market: str, now_utc: datetime | None = None) -> dict:
    now_utc = now_utc or datetime.now(timezone.utc)
    cfg = MARKETS[market]
    tz = cfg["tz"] or _us_eastern(now_utc)
    local = now_utc.astimezone(tz)
    opens, closes = cfg["hours"]
    is_open = local.weekday() < 5 and opens <= local.time() < closes
    return {"state": "open" if is_open else "closed",
            "hours": f"{opens.strftime('%H:%M')}-{closes.strftime('%H:%M')} local, Mon-Fri",
            "note": "Exchange holidays are not applied."}


def _quotes(pairs: list[tuple[str, str]]) -> tuple[list[dict], list[str]]:
    # The rupee rate rides along in the same call: the landing page shows it too. Without an
    # answer this page is an error, so it's worth the longest queue and a call of four seconds.
    got = data_source.get_quotes_together(f"pulse:{pairs[0][0]}", [*(s for s, _ in pairs), FX],
                                          patience=data_source._MAX_QUEUE_WAIT + 4)
    rows, missing = [], []
    for symbol, name in pairs:
        quote, closes = got["quotes"][symbol], got["closes"][symbol]
        price, prev = quote.get("regularMarketPrice"), quote.get("previousClose")
        if not price or not prev:
            missing.append(symbol)
            continue
        # The newest bar can still be without a close hours after the session,
        # so the spark ends in the price itself.
        spark = (closes if closes and closes[-1] == prev else closes[:-1]) + [price]
        traded = quote.get("regularMarketTime")
        rows.append({"symbol": symbol, "name": name, "price": round(float(price), 2),
                     "change": round(price - prev, 2), "change_pct": round((price / prev - 1) * 100, 2),
                     "spark": [round(float(v), 2) for v in spark[-20:]] if len(spark) > 1 else [],
                     "as_of": datetime.fromtimestamp(traded, timezone.utc).isoformat() if traded else None})
    return rows, missing


def _breadth_in() -> dict | None:
    try:
        m = movers_engine.get_movers("nifty500", limit=1)
    except (nse_segments.SegmentsUnavailableError, nse_segments.UnknownScopeError):
        return None
    # A cold scan prices a handful of stocks first; "2 up, 1 down" from 3 of
    # 500 is not market breadth. Below half coverage, use the sector indices.
    if not m.get("priced") or m.get("coverage_pct", 0) < MIN_SCAN_COVERAGE_PCT:
        return None
    if m["scanned"] < 480:  # one of the four lists that make up the index didn't load
        return None
    return {"universe": "NIFTY 500 stocks", **m["breadth"], "priced": m["priced"], "scanned": m["scanned"],
            "coverage_pct": m["coverage_pct"], "partial": m["partial"], "as_of": m["as_of"]}


def _breadth_from(rows: list[dict], universe: str) -> dict:
    adv = sum(1 for r in rows if r["change_pct"] > 0)
    dec = sum(1 for r in rows if r["change_pct"] < 0)
    return {"universe": universe, "advancing": adv, "declining": dec, "unchanged": len(rows) - adv - dec,
            "priced": len(rows), "scanned": len(rows), "coverage_pct": 100.0 if rows else 0.0,
            "partial": False, "as_of": None}


def get_pulse(market: str, scan: bool = True) -> dict:
    """`scan=False` leaves out the stock-level breadth, which starts a scan of
    every NSE stock when it is cold."""
    cfg = MARKETS[market]
    rows, missing = _quotes(cfg["indices"] + cfg["sectors"])
    heads = {s for s, _ in cfg["indices"]}
    indices = [r for r in rows if r["symbol"] in heads]
    sectors = [r for r in rows if r["symbol"] not in heads]
    if not indices and not sectors:
        return {"error": "Market data is temporarily unavailable. Try again shortly."}
    sectors.sort(key=lambda r: r["change_pct"], reverse=True)
    breadth = _breadth_in() if market == "in" and scan else None
    if breadth is None:
        breadth = _breadth_from(sectors, "S&P 500 sector ETFs" if market == "us" else "NSE sector indices")
    return {"market": market, "label": cfg["label"], "currency": cfg["currency"],
            "session": session(market), "indices": indices, "breadth": breadth, "sectors": sectors,
            "missing": missing, "source": "Yahoo Finance (delayed)",
            "computed_at": datetime.now(timezone.utc).isoformat()}
