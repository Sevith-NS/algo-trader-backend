"""What a symbol is: its company's name, kind, sector and industry.

NSE's list, which we load anyway, answers for every company in its indices without a
call. The rest costs one light Yahoo search per symbol, remembered for as long as the
shared cache keeps things. No page waits long for either, and only a few wait at once.
What isn't known in time is left out, and the searches under way go on, so whoever asks
again finds more.
"""
import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait

import data_source
import nse_segments
import screener_engine

_SEARCH_URL = "https://query1.finance.yahoo.com/v1/finance/search"
_WAIT = 5.0  # seconds a request waits, for NSE's list and all its searches together
_UNKNOWN_TTL = 24 * 3600  # how long "Yahoo doesn't have this symbol" is remembered
_NOTHING_TTL = 600  # the same for an empty answer, which Yahoo now and then gives for a company it has

# One pool for everybody, because Yahoo counts the calls from our address.
_searches = ThreadPoolExecutor(max_workers=4, thread_name_prefix="company-search")
_nse = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nse-list")
_may_wait = threading.BoundedSemaphore(8)  # requests at once, in the 40 threads that all routes share

_under_way: dict[str, Future] = {}  # a symbol's search, shared by everybody who asks for it meanwhile
_wanted_until: dict[str, float] = {}  # when the last of them stops waiting
_lock = threading.Lock()  # for both

# NSE's industries in the words of Yahoo's eleven sectors. "Unclassified" is left out, because
# it is our own word for the companies that are in none of NSE's indices.
_SECTOR_OF_INDUSTRY = {
    "Automobile and Auto Components": "Consumer Cyclical",
    "Capital Goods": "Industrials",
    "Chemicals": "Basic Materials",
    "Construction": "Industrials",
    "Construction Materials": "Basic Materials",
    "Consumer Durables": "Consumer Cyclical",
    "Consumer Services": "Consumer Cyclical",
    "Diversified": "Industrials",
    "Fast Moving Consumer Goods": "Consumer Defensive",
    "Financial Services": "Financial Services",
    "Forest Materials": "Basic Materials",
    "Healthcare": "Healthcare",
    "Information Technology": "Technology",
    "Media Entertainment & Publication": "Communication Services",
    "Metals & Mining": "Basic Materials",
    "Oil Gas & Consumable Fuels": "Energy",
    "Power": "Utilities",
    "Realty": "Real Estate",
    "Services": "Industrials",
    "Telecommunication": "Communication Services",
    "Textiles": "Consumer Cyclical",
    "Utilities": "Utilities",
}
_SECTORS = frozenset(_SECTOR_OF_INDUSTRY.values())

# The list shortens some names: "Fino Payments Bk", "Equitas Small Fin", "PNB", "Tamilnad Mercantile".
_BANK = re.compile(r"\b(bank|bk)\b|\bsmall fin|^(pnb|tamilnad mercantile)$", re.I)

_CURATED_NAMES = {symbol: name for universe in screener_engine.UNIVERSES.values()
                  if universe["group"] in ("US", "Crypto") for symbol, name in universe["symbols"].items()}

_LEGAL_FORM = re.compile(
    r"([\s,]+((and|&)\s+)?(limited|ltd|incorporated|inc|corporation|corp|company|co|plc)\.?)+$", re.I)


def get_companies(symbols: list[str]) -> dict:
    """{"companies": {symbol: what it is}, "missing": [what we don't know, or not yet]}"""
    waits = _may_wait.acquire(blocking=False)
    try:
        return _get_companies(symbols, time.monotonic() + (_WAIT if waits else 0))
    finally:
        if waits:
            _may_wait.release()


def _get_companies(symbols: list[str], deadline: float) -> dict:
    """The answer with what is known by the deadline, which may be now."""
    indian = [s for s in symbols if s.endswith((".NS", ".BO"))]
    searches = _search([s for s in symbols if s not in indian], deadline)  # these needn't wait for NSE's list
    listed = _from_nse(indian, deadline)
    searches |= _search([s for s, company in listed.items() if not (company and company["sector"])], deadline)
    wait(searches.values(), max(0, deadline - time.monotonic()))
    _drop(searches, deadline)

    companies = {s: _company(s, listed.get(s), _from_yahoo(s)) for s in symbols}
    return {"companies": {s: company for s, company in companies.items() if company},
            "missing": [s for s, company in companies.items() if not company]}


def _company(symbol: str, listed: dict | None, yahoo: dict | None) -> dict | None:
    """What the page gets for one symbol. None when we don't know it, or not yet."""
    if listed and listed["sector"]:
        return listed
    if not yahoo:  # {} is Yahoo's no, and then the listed name is all there is to know
        return listed if yahoo == {} else None
    name = (listed["name"] if listed else _CURATED_NAMES.get(symbol)
            or _tidy(yahoo.get("longname") or yahoo.get("shortname") or symbol))
    kind, sector = yahoo.get("quoteType"), yahoo.get("sector")
    if kind == "EQUITY" and not sector and re.search(r"\betf\b", name, re.I):
        kind = "ETF"  # Yahoo calls India's funds shares
    return {"name": name, "kind": kind, "sector": sector if sector in _SECTORS else None,
            "industry": yahoo.get("industry")}


def _tidy(name: str) -> str:
    """A company's name without its legal form."""
    name = " ".join(name.split())
    return _LEGAL_FORM.sub("", re.sub(r"^the ", "", name, flags=re.I)) or name


# -------------------------------------------------------------- NSE's list ---

def _from_nse(symbols: list[str], deadline: float) -> dict:
    """What the list says about each symbol, None for one that isn't on it, or not yet."""
    if not symbols:
        return {}
    loading = _nse.submit(nse_segments.get_table)
    try:  # while it is loaded again, the one we have will do
        table = nse_segments._table or loading.result(max(0, deadline - time.monotonic()))
        entries = table["symbols"]
    except TimeoutError:
        entries = nse_segments.arrived()  # Yahoo isn't asked for the others, because no time is left
    except nse_segments.SegmentsUnavailableError:
        entries = {}  # Yahoo has these companies too
    return {s: _listed(entries[s[:-3]]) if s[:-3] in entries else None for s in symbols}


def _listed(entry: dict) -> dict:
    """One company on the list. Without a sector when the list has no industry for it."""
    # Only "Ltd" goes. The names are short already, and "Urban Company" is one of them.
    name, industry = re.sub(r"\s(ltd|limited)$", "", entry["name"], flags=re.I), entry["industry"]
    sector = _SECTOR_OF_INDUSTRY.get(industry)
    if _BANK.search(name):
        sector, industry = "Financial Services", "Banks"
    return {"name": name, "kind": "EQUITY", "sector": sector, "industry": industry if sector else None}


# ---------------------------------------------------------- Yahoo's search ---

def _search(symbols: list[str], deadline: float) -> dict[str, Future]:
    """The searches for every symbol Yahoo has to be asked about, new or under way already."""
    searches = {}
    if time.monotonic() >= deadline:
        return searches  # nobody would wait for them
    for s in symbols:
        if _from_yahoo(s) is None:
            with _lock:
                _wanted_until[s] = max(deadline, _wanted_until.get(s, 0))
                if s not in _under_way:
                    _under_way[s] = _searches.submit(_ask_yahoo, s)
                searches[s] = _under_way[s]
    return searches


def _drop(searches: dict[str, Future], deadline: float) -> None:
    """Drops the ones that haven't started, unless somebody else waits longer."""
    with _lock:
        for s, search in searches.items():
            if _under_way.get(s) is search and _wanted_until[s] <= deadline and search.cancel():
                del _under_way[s], _wanted_until[s]


def _ask_yahoo(symbol: str) -> None:
    try:
        # An answer nobody could read is worth another try after a minute. A good one never gets here again.
        data_source.get_json_cached(f"listing:{symbol}", _SEARCH_URL,
                                    {"q": symbol, "quotesCount": 6, "newsCount": 0}, fresh_ttl=60, spaced=False)
    finally:
        with _lock:
            del _under_way[symbol], _wanted_until[symbol]


def _from_yahoo(symbol: str) -> dict | None:
    """What the last search found for exactly this symbol. {} when Yahoo said it has none,
    None when it has to be asked (again)."""
    data, fresh = data_source._cache_get(f"listing:{symbol}", _UNKNOWN_TTL)
    if data is None:
        return None
    quotes = data.get("quotes") if isinstance(data, dict) else None
    if not isinstance(quotes, list):
        data_source._note(_SEARCH_URL, ValueError("an answer without a list of quotes"))
        return None
    for q in quotes:
        if isinstance(q, dict) and str(q.get("symbol") or "").upper() == symbol:
            return {k: v for k, v in q.items() if isinstance(v, str) and v.strip()}  # all we use is text
    if not quotes:
        fresh = data_source._cache_get(f"listing:{symbol}", _NOTHING_TTL)[1]
    return {} if fresh else None
