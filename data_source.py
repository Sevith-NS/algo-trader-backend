"""
Resilient market-data layer.

yfinance's internal session/crumb handshake gets flagged behind some corporate
proxies ("Too Many Requests" even when the network is fine), so the primary
source here is Yahoo's public chart/spark JSON API called directly with plain
`requests` — the same endpoints yfinance wraps — used politely:

  - Global throttle: minimum spacing between outbound calls
  - In-memory TTL cache + JSON disk cache (survives restarts)
  - Stale-if-error: when upstream fails, serve last good data instead of erroring
  - Batched spark endpoint (one request for N symbols) for the market overview
  - yfinance kept as a secondary fallback

No auth bypass or scraping tricks — standard public JSON endpoints, browser UA,
low request volume.
"""
import os
import heapq
import json
import logging
import time
import threading
from collections import OrderedDict
from contextlib import contextmanager
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yfinance as yf
from yfinance.exceptions import YFRateLimitError

log = logging.getLogger(__name__)
# yfinance names the symbol in every failure it logs. _note says what matters.
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

CACHE_FILE = os.path.join(os.path.dirname(__file__), ".market_cache.json")

_UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}
_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
_SPARK_URL = "https://query1.finance.yahoo.com/v8/finance/spark"

FRESH_TTL = {
    "history": 30 * 60,   # 30 min
    "quote": 60,          # 1 min
    "overview": 5 * 60,   # 5 min
    "fundamentals": 24 * 3600,  # statements only change on results day
}
STALE_TTL = 7 * 24 * 3600  # serve stale data up to 7 days old rather than nothing
UNKNOWN_TTL = 15 * 60  # how long "Yahoo doesn't know this symbol" is remembered
_MAX_QUOTE_AGE = 5 * 24 * 3600  # longer than any holiday weekend, so the price has stopped updating

_MIN_CALL_SPACING = 1.5  # seconds between outbound calls
_MAX_QUEUE_WAIT = 8.0  # a cold symbol page queues about six calls; past this, give up
_last_call = {"ts": 0.0}
_throttle_lock = threading.Lock()
_cache_lock = threading.Lock()

# Corporate proxies that MITM TLS (self-signed cert in chain) break verification
# for ALL outbound HTTPS. The supported fix is to trust the proxy's CA —
# run.sh already builds a bundle and exports REQUESTS_CA_BUNDLE for macOS, and
# any platform can point that variable at the corporate root.
#
# Dropping verification is the fallback of last resort and is now opt-in only
# (ALLOW_INSECURE_TLS=1). It used to trigger automatically on any SSLError
# whose text mentioned a self-signed certificate, which meant an attacker on
# the path could cause it: present a self-signed cert once, and this process
# would stop verifying certificates for every outbound host for the rest of
# its life — including the news feeds whose text is fed into LLM prompts.
_ALLOW_INSECURE_TLS = os.environ.get("ALLOW_INSECURE_TLS") == "1"
_ssl_state = {"verify": True}


def web_link(url) -> str | None:
    """A third-party link, kept only if it is plain http(s).

    Feed entries are attacker-controllable text; a `javascript:` or `data:`
    link rendered as an <a href> would run in the user's session. Anything
    else becomes None, which the UI shows as unlinked text.
    """
    if not isinstance(url, str):
        return None
    url = url.strip()
    return url if url.lower().startswith(("https://", "http://")) and len(url) <= 2048 else None


def http_get(url: str, params: dict | None = None, timeout: int = 15,
             headers: dict | None = None):
    """requests.get with browser UA + automatic corporate-MITM fallback.

    `headers` merges over the default UA — NSE's archive host needs a Referer
    and a fuller Accept than the bare UA we send Yahoo.
    """
    hdrs = {**_UA, **(headers or {})}
    try:
        return requests.get(url, params=params, headers=hdrs, timeout=timeout,
                            verify=_ssl_state["verify"])
    except requests.exceptions.SSLError:
        # Only an explicit operator opt-in downgrades verification. Inferring
        # it from the error text let the error's own author choose.
        if _ALLOW_INSECURE_TLS and _ssl_state["verify"]:
            import urllib3
            urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
            _ssl_state["verify"] = False
            print("[data_source] ALLOW_INSECURE_TLS=1 — certificate verification "
                  "disabled for all outbound requests from this process.")
            return requests.get(url, params=params, headers=hdrs, timeout=timeout,
                                verify=False)
        raise

_mem_cache: dict = {}


def _load_disk() -> dict:
    try:
        with open(CACHE_FILE) as f:
            return json.load(f)
    except Exception:
        return {}


_disk_cache = _load_disk()


# Bounds for the shared cache (audit finding 5). Keys are symbol-derived, so
# without a cap the store, and the file dumped on every write, grew with every
# distinct symbol ever requested; the dump also ran under the read lock.
_MAX_CACHE_ENTRIES = 5000
_SAVE_EVERY = 5.0  # seconds between whole-file dumps
_save_state = {"ts": 0.0}
_save_lock = threading.Lock()


def _save_disk(snapshot: dict):
    """Write a snapshot atomically: a crash mid-write never truncates the cache."""
    tmp = CACHE_FILE + ".tmp"
    try:
        with open(tmp, "w") as f:
            json.dump(snapshot, f)
        os.replace(tmp, CACHE_FILE)
    except Exception:
        pass


def _cache_get(key: str, fresh_ttl: float):
    """Returns (data, is_fresh) or (None, False)."""
    now = time.time()
    with _cache_lock:
        entry = _mem_cache.get(key) or _disk_cache.get(key)
        if not entry:
            return None, False
        age = now - entry["ts"]
        if age > STALE_TTL:
            return None, False
        return entry["data"], age <= fresh_ttl


def _cache_put(key: str, data):
    entry = {"ts": time.time(), "data": data}
    snapshot = None
    with _cache_lock:
        _mem_cache[key] = entry
        _disk_cache[key] = entry
        if len(_disk_cache) > _MAX_CACHE_ENTRIES:
            excess = len(_disk_cache) - _MAX_CACHE_ENTRIES
            for old in heapq.nsmallest(excess, _disk_cache, key=lambda k: _disk_cache[k]["ts"]):
                _disk_cache.pop(old, None)
                _mem_cache.pop(old, None)
        if entry["ts"] - _save_state["ts"] >= _SAVE_EVERY:
            _save_state["ts"] = entry["ts"]
            snapshot = dict(_disk_cache)
    # Serialise outside the read lock so a dump never stalls cache readers.
    if snapshot is not None:
        with _save_lock:
            _save_disk(snapshot)


class UpstreamBusyError(RuntimeError):
    """The queue for Yahoo is too long to wait for."""


def _throttled(fn):
    """Space out outbound calls so we never burst.

    Each call books the next free slot and waits for it. Callers wait in the
    API's own worker threads, so a long queue is refused at once: only a few
    threads can ever be waiting here, and the rest keep serving.
    """
    with _throttle_lock:
        now = time.time()
        slot = max(now, _last_call["ts"] + _MIN_CALL_SPACING)
        if slot - now > _MAX_QUEUE_WAIT:
            raise UpstreamBusyError("Market data is busy right now. Try again in a few seconds.")
        _last_call["ts"] = slot
    if slot > now:
        time.sleep(slot - now)
    return fn()


# ------------------------------------------------- system-design hardening ---
# Circuit breaker: every upstream Yahoo call flows through _get_json or _yf. After
# N consecutive failures the circuit opens and calls fail fast for a cooldown
# instead of stacking 15s timeouts — callers then fall back to stale cache
# (which they already know how to do). Half-open after cooldown: one probe
# is let through; success closes the circuit.
_BREAKER_THRESHOLD = 5
_BREAKER_COOLDOWN = 60.0  # seconds
_breaker = {"failures": 0, "opened_at": 0.0, "probing": False}
# Searches count apart. They run several at a time, and Yahoo can refuse them and still send prices.
_search_breaker = {"failures": 0, "opened_at": 0.0, "probing": False}
_breaker_lock = threading.Lock()


class CircuitOpenError(RuntimeError):
    """Upstream circuit is open — serve cached/stale data instead."""


_noted: dict = {}  # when each cause was last logged


def why(exc: Exception) -> str:
    """What to log for a failed call. Never the address, which holds the symbol somebody owns."""
    cause = f"{type(exc).__name__} {getattr(getattr(exc, 'response', None), 'status_code', '')}".strip()
    if not isinstance(exc, (OSError, YFRateLimitError)):  # requests' errors are OSErrors and quote the address
        cause += f": {str(exc)[:120]}"
    return cause


def _note(url: str, exc: Exception) -> None:
    """Log why a Yahoo call got nothing. Its callers fall back to old data, so
    nothing else says so. One line a minute for each cause."""
    kind, cause = url.partition("/finance/")[2].split("/")[0] or url, why(exc)
    now = time.time()
    if now - _noted.get((kind, cause), 0) < 60:
        return
    if len(_noted) > 200:
        _noted.clear()
    _noted[(kind, cause)] = now
    log.warning("Yahoo %s failed: %s", kind, cause)


def _breaker_allow(breaker: dict) -> bool:
    with _breaker_lock:
        if breaker["failures"] < _BREAKER_THRESHOLD:
            return True
        if breaker["probing"]:
            return False  # a probe is already in flight — keep rejecting
        if time.time() - breaker["opened_at"] >= _BREAKER_COOLDOWN:
            breaker["probing"] = True  # half-open: admit exactly ONE probe
            return True
        return False


def _breaker_record(breaker: dict, ok: bool):
    with _breaker_lock:
        breaker["probing"] = False
        if ok:
            breaker["failures"] = 0
        else:
            breaker["failures"] += 1
            if breaker["failures"] >= _BREAKER_THRESHOLD:
                breaker["opened_at"] = time.time()


def _prices_down() -> bool:
    """Whether Yahoo has just failed for prices, so that a search isn't worth a try either.
    This only looks. The one call that may try again after a minute is left to the prices."""
    with _breaker_lock:
        return (_breaker["failures"] >= _BREAKER_THRESHOLD
                and time.time() - _breaker["opened_at"] < _BREAKER_COOLDOWN)


# Single-flight (request coalescing): when N threads want the same uncached
# key (screener fires 5 endpoints for one symbol; holdings-intel fans out),
# only the first hits the network — the rest wait on the key's lock, then
# re-read the now-warm cache. Classic cache-stampede protection.
# Keys derive from user input (symbols), so the table is an LRU with a hard
# cap: once full, the least recently used idle lock is evicted in O(1). The
# old age-only prune could never evict under sustained traffic (audit finding
# 10). A recreated lock can at worst double-fetch one key, never corrupt it.
class _Flight:
    """One key's lock, and what the last call made under it came to."""

    def __init__(self):
        self.lock = threading.Lock()
        self.began = self.empty_from = 0.0
        self.broken = False
        self.skip = False  # for the holder: a call made since it asked got nothing, so its own would too

    def got_nothing(self, broken: bool = True):
        """`broken` is False when Yahoo answered and has nothing for this key."""
        self.empty_from, self.broken = self.began, broken


_flight_locks: "OrderedDict[str, _Flight]" = OrderedDict()
_flight_guard = threading.Lock()
_FLIGHT_MAX_KEYS = 512


@contextmanager
def _singleflight(key: str, patience: float = -1):
    """`patience` is how many seconds to wait for somebody else's call, or -1 for as long as it takes."""
    asked = time.monotonic()
    with _flight_guard:
        flight = _flight_locks.get(key)
        if flight is None:
            flight = _flight_locks[key] = _Flight()
            # Evict idle locks oldest-first; an in-flight lock is never dropped.
            for old in list(_flight_locks)[:max(0, len(_flight_locks) - _FLIGHT_MAX_KEYS)]:
                if old != key and not _flight_locks[old].lock.locked():
                    del _flight_locks[old]
        else:
            _flight_locks.move_to_end(key)
    if not flight.lock.acquire(timeout=patience):
        late = _Flight()
        late.skip = True
        yield late
        return
    try:
        flight.skip = flight.empty_from >= asked
        flight.began = time.monotonic()
        yield flight
    finally:
        flight.lock.release()


def _get_json(url: str, params: dict | None = None, spaced: bool = True) -> dict:
    breaker = _breaker if spaced else _search_breaker
    if not spaced and _prices_down() or not _breaker_allow(breaker):
        raise CircuitOpenError("upstream circuit open — cooling down")
    try:
        resp = _throttled(lambda: http_get(url, params)) if spaced else http_get(url, params)
    except UpstreamBusyError as exc:
        with _breaker_lock:
            breaker["probing"] = False  # nothing was sent, so this says nothing about Yahoo
        _note(url, exc)
        raise
    except Exception as exc:
        _breaker_record(breaker, False)  # network-level failure: upstream unreachable
        _note(url, exc)
        raise
    # 4xx (except 429) means the upstream is ALIVE and rejecting this request —
    # a user's typo symbol must never open the circuit for everyone.
    if resp.status_code == 404:
        _breaker_record(breaker, True)
        resp.raise_for_status()
    try:
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        _breaker_record(breaker, 400 <= resp.status_code < 500 and resp.status_code != 429)
        _note(url, exc)
        raise
    _breaker_record(breaker, True)
    return data


def _yf(fn):
    """A yfinance call, behind the same breaker: it asks the same Yahoo.

    Only a rate limit or a network failure counts. An answer settles nothing,
    because yfinance turns most of its own failures into an empty one.
    """
    if not _breaker_allow(_breaker):
        raise CircuitOpenError("upstream circuit open — cooling down")
    try:
        return _throttled(fn)
    except (YFRateLimitError, OSError) as exc:  # requests and curl_cffi errors are OSErrors
        status = getattr(getattr(exc, "response", None), "status_code", None) or 0
        if not 400 <= status < 500 or status == 429:
            _breaker_record(_breaker, False)
        _note("yfinance", exc)
        raise
    finally:
        with _breaker_lock:
            _breaker["probing"] = False


def get_json_cached(key: str, url: str, params: dict | None = None,
                    fresh_ttl: float = 3600, spaced: bool = True) -> dict | None:
    """Throttled + cached GET reusing the same stale-if-error policy as quotes.

    Returns the last good payload when upstream fails, or None if we have never
    successfully fetched this key. Callers must handle None. `spaced=False` is
    for name search, which asks again after each letter: it skips the queue,
    and its failures don't count for the prices.
    """
    cached, fresh = _cache_get(key, fresh_ttl)
    if cached is not None and fresh:
        return cached
    with _singleflight(key) as flight:
        # another thread may have fetched while we waited on the lock
        cached, fresh = _cache_get(key, fresh_ttl)
        if flight.skip or (cached is not None and fresh):
            return cached
        try:
            data = _get_json(url, params, spaced)
            _cache_put(key, data)
            return data
        except Exception:
            flight.got_nothing()
            return cached


# --------------------------------------------------------- unknown symbols ---

class UnknownSymbolError(RuntimeError):
    """Yahoo answered, and has no such symbol. Not an outage."""


def _is_404(exc: Exception) -> bool:
    return isinstance(exc, requests.HTTPError) and exc.response is not None and exc.response.status_code == 404


def is_unknown(symbol: str) -> bool:
    """Yahoo said lately that it doesn't have this symbol, so don't ask again yet."""
    return _cache_get(f"unknown:{symbol}", UNKNOWN_TTL)[1]


def unknown_quote(symbol: str) -> dict:
    return {"symbol": symbol, "unknown": True,
            "error": f"Yahoo Finance doesn't have {symbol}. Check the symbol, or find it with search."}


# ------------------------------------------------------- chart API parsing ---

def _exchange_zone(meta: dict):
    """The exchange's own time zone, or UTC when Yahoo doesn't name one we know."""
    try:
        return ZoneInfo(meta["exchangeTimezoneName"])
    except (KeyError, TypeError, ValueError, OSError):
        return "UTC"


def _fetch_chart(symbol: str, range_: str = "1y", interval: str = "1d"):
    """Returns (records, meta) from Yahoo's public v8 chart API.

    Bar times carry the exchange's own offset: a UK currency day starts at
    23:00 UTC the evening before in summer, so its UTC date is a day early.
    """
    if is_unknown(symbol):
        raise UnknownSymbolError(symbol)
    # Asked for range=max, Yahoo sends about 170 quarterly bars of AAPL instead of
    # 10,000 daily ones. A window from 0, before any listing, gets them all.
    params = ({"period1": 0, "period2": int(time.time()), "interval": interval}
              if range_ == "max" and interval in FULL_HISTORY_INTERVALS else
              {"range": range_, "interval": interval})
    try:
        data = _get_json(_CHART_URL.format(symbol=symbol), params)
    except requests.HTTPError as exc:
        if not _is_404(exc):
            raise
        _cache_put(f"unknown:{symbol}", True)
        raise UnknownSymbolError(symbol) from exc
    try:
        result = data["chart"]["result"][0]
        meta = result.get("meta", {})
        sent = meta.get("dataGranularity")
        if sent and sent != ("1h" if interval == "60m" else interval):
            raise ValueError(f"asked for {interval} bars and got {sent}")
    except (LookupError, TypeError, ValueError) as exc:
        _note(_CHART_URL, exc)
        raise
    zone = _exchange_zone(meta)
    timestamps = result.get("timestamp") or []
    quote = (result.get("indicators", {}).get("quote") or [{}])[0]

    records = []
    opens, highs = quote.get("open") or [], quote.get("high") or []
    lows, closes = quote.get("low") or [], quote.get("close") or []
    vols = quote.get("volume") or []
    for i, ts in enumerate(timestamps):
        try:
            o, h, l, c = opens[i], highs[i], lows[i], closes[i]
        except IndexError:
            continue
        if None in (o, h, l, c):
            continue
        records.append({
            "t": pd.Timestamp(ts, unit="s", tz="UTC").tz_convert(zone).isoformat(),
            "o": float(o), "h": float(h), "l": float(l), "c": float(c),
            "v": float(vols[i] or 0) if i < len(vols) else 0.0,
        })
    return records, meta


# ---------------------------------------------------------------- history ---

class HistoryFailed(RuntimeError):
    """The history may well exist, but it couldn't be loaded."""


# What an engine answers then. `failed` marks a gap that will pass: the desk and
# the Deep Dive share what they write for a day, but not when it was written around one.
HISTORY_FAILED = {"error": "We couldn't load past prices right now. Try again in a minute.", "failed": True}


def get_history(symbol: str, period: str = "1y", strict: bool = False) -> pd.DataFrame:
    """Daily OHLCV DataFrame. Cached; serves stale data when upstream fails.

    An empty one means there is no history, or that it couldn't be loaded.
    `strict` raises HistoryFailed for the second.
    """
    key = f"hist:{symbol}:{period}"
    cached, fresh = _cache_get(key, FRESH_TTL["history"])
    if cached is not None and fresh:
        return _records_to_df(cached)

    with _singleflight(key) as flight:
        cached, fresh = _cache_get(key, FRESH_TTL["history"])
        if cached is not None and fresh:
            return _records_to_df(cached)

        if not flight.skip:
            broken = False
            # Primary: public chart API
            try:
                records, _ = _fetch_chart(symbol, range_=period)
                if records:
                    _cache_put(key, records)
                    return _records_to_df(records)
            except UnknownSymbolError:
                return _records_to_df(cached or [])  # yfinance asks the same Yahoo
            except Exception as exc:
                # 400 and 422 are Yahoo's answer for a listing with no prices in this period.
                broken = getattr(getattr(exc, "response", None), "status_code", None) not in (400, 422)

            # Secondary: yfinance
            try:
                df = _yf(lambda: yf.Ticker(symbol).history(period=period))
                if df is not None and not df.empty:
                    _cache_put(key, _df_to_records(df))
                    return df
            except Exception:
                pass
            flight.got_nothing(broken)

        if cached is not None:
            return _records_to_df(cached)
        if strict and flight.broken:
            raise HistoryFailed(period)  # not the symbol: this ends up in the log
        return pd.DataFrame()


# Yahoo's chart API caps intraday history per granularity, and exceeding the cap
# is a hard 422 rather than a truncated response. These ceilings are measured
# against the live endpoint, not guessed:
#
#     1m  -> 7 days      (1mo returns 422)
#     2m  -> 60 days
#     5m  -> 1 month     (3mo returns 422)
#     15m -> 1 month     (3mo returns 422)
#     30m -> 1 month
#     60m -> 2 years     (5y returns 422)
#     1d+ -> full history
#
# Ordered shortest-to-longest so _clamp_range can walk down to a legal value.
_RANGE_ORDER = ["1d", "5d", "7d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "max"]

MAX_RANGE_FOR_INTERVAL = {
    "1m": "7d", "2m": "1mo", "5m": "1mo", "15m": "1mo", "30m": "1mo",
    "60m": "2y", "90m": "2y", "1h": "2y",
    "1d": "max", "1wk": "max", "1mo": "max",
}

VALID_INTERVALS = tuple(MAX_RANGE_FOR_INTERVAL)


def clamp_range(interval: str, range_: str) -> str:
    """Largest legal range for an interval, so a caller can ask for more history
    than Yahoo allows and get the maximum instead of a 422."""
    cap = MAX_RANGE_FOR_INTERVAL.get(interval, "max")
    if cap == "max" or range_ == cap:
        return range_
    try:
        return range_ if _RANGE_ORDER.index(range_) <= _RANGE_ORDER.index(cap) else cap
    except ValueError:
        return cap


def get_ohlc(symbol: str, range_: str = "1y", interval: str = "1d") -> list:
    """Cached OHLCV records at an arbitrary interval.

    Separate from get_history (which is daily-only and returns a DataFrame)
    because the chart endpoint needs intraday granularity and the raw records.
    Intraday bars go stale fast, so the TTL scales with the bar size.
    """
    interval = interval if interval in MAX_RANGE_FOR_INTERVAL else "1d"
    range_ = clamp_range(interval, range_)
    key = f"ohlc:{symbol}:{range_}:{interval}"
    # A 1m bar is worthless 30 min later; a daily bar is fine for half an hour.
    ttl = 60 if interval in ("1m", "2m") else (
        300 if interval in ("5m", "15m", "30m") else FRESH_TTL["history"])

    cached, fresh = _cache_get(key, ttl)
    if cached is not None and fresh:
        return cached

    with _singleflight(key) as flight:
        cached, fresh = _cache_get(key, ttl)
        if cached is not None and fresh:
            return cached
        if not flight.skip:
            try:
                records, meta = _fetch_chart(symbol, range_=range_, interval=interval)
                if records:
                    _cache_put(key, records)
                    _cache_put(f"tz:{symbol}", meta.get("exchangeTimezoneName"))
                    return records
            except Exception:
                pass
            flight.got_nothing()
        return cached if cached is not None else []


def exchange_timezone(symbol: str) -> str | None:
    """Time zone name of the exchange, known once get_ohlc has fetched a chart."""
    return _cache_get(f"tz:{symbol}", STALE_TTL)[0]


# Intervals that have a full history worth asking for. Intraday is capped by
# MAX_RANGE_FOR_INTERVAL no matter how the request is phrased.
FULL_HISTORY_INTERVALS = ("1d", "1wk", "1mo")


def _df_to_records(df: pd.DataFrame) -> list:
    out = []
    for date, row in df.iterrows():
        out.append({
            "t": date.isoformat(),
            "o": float(row["Open"]), "h": float(row["High"]),
            "l": float(row["Low"]), "c": float(row["Close"]),
            "v": float(row.get("Volume", 0) or 0),
        })
    return out


def _records_to_df(records: list) -> pd.DataFrame:
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame([
        {"Open": r["o"], "High": r["h"], "Low": r["l"], "Close": r["c"], "Volume": r["v"]}
        for r in records
    ], index=pd.to_datetime([r["t"][:19] for r in records]))  # the exchange's own clock, without its offset
    df.index.name = "Date"
    return df


def get_close_series(symbol: str, period: str = "1y", strict: bool = False) -> pd.Series:
    """Tz-naive, date-normalized Close series — safe to align across symbols."""
    df = get_history(symbol, period, strict)
    if df.empty:
        return pd.Series(dtype=float)
    close = df["Close"].copy()
    idx = pd.to_datetime(close.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    close.index = idx.normalize()
    return close[~close.index.duplicated(keep="last")]


def get_sector(symbol: str) -> str:
    """Sector for allocation charts. Cached forever — worth one `.info` call once."""
    key = f"sector:{symbol}"
    cached, _ = _cache_get(key, STALE_TTL)
    if cached is not None:
        return cached
    try:
        info = _yf(lambda: yf.Ticker(symbol).info)
        sector = info.get("sector") or info.get("quoteType") or "Other"
    except Exception:
        return "Other"  # don't cache failures
    _cache_put(key, sector)
    return sector


def _pct(fraction):
    return round(fraction * 100, 2) if isinstance(fraction, (int, float)) else None


def get_company_profile(symbol: str) -> dict | None:
    """What the company does and its key statistics, live from yfinance
    `.info` and `.calendar`, cached for a day. yfinance handles Yahoo's crumb,
    which the raw quoteSummary call this replaces usually failed. Fractions
    come back as percentages, so no reader has to guess the unit."""
    key = f"company:{symbol}"
    cached, fresh = _cache_get(key, 24 * 3600)
    if cached is not None and fresh:
        return cached
    try:
        ticker = yf.Ticker(symbol)
        info = _yf(lambda: ticker.info) or {}
        try:
            dates = (_yf(lambda: ticker.calendar) or {}).get("Earnings Date") or []
        except Exception:
            dates = []  # a missing calendar costs the dates, not the profile
    except Exception:
        return cached  # stale beats nothing, and a failure is not cached
    summary = info.get("longBusinessSummary")
    if summary and len(summary) > 1200:
        summary = summary[:1200].rsplit(" ", 1)[0] + "…"
    profile = {
        "sector": info.get("sector"),
        "industry": info.get("industry"),
        "business_summary": summary,
        "full_time_employees": info.get("fullTimeEmployees"),
        "insiders_pct": _pct(info.get("heldPercentInsiders")),
        "institutions_pct": _pct(info.get("heldPercentInstitutions")),
        "market_cap": info.get("marketCap"),
        "trailing_pe": info.get("trailingPE"),
        "forward_pe": info.get("forwardPE"),
        "price_to_book": info.get("priceToBook"),
        "beta": info.get("beta"),
        "dividend_yield_pct": info.get("dividendYield"),  # yfinance already gives a percentage here
        "revenue_growth_yoy_pct": _pct(info.get("revenueGrowth")),
        "earnings_growth_yoy_pct": _pct(info.get("earningsGrowth")),
        "gross_margin_pct": _pct(info.get("grossMargins")),
        "operating_margin_pct": _pct(info.get("operatingMargins")),
        "profit_margin_pct": _pct(info.get("profitMargins")),
        "total_cash": info.get("totalCash"),
        "total_debt": info.get("totalDebt"),
        "free_cash_flow": info.get("freeCashflow"),
        "financial_currency": info.get("financialCurrency"),
        "next_earnings_dates": [d.isoformat() for d in dates if hasattr(d, "isoformat")] or None,
    }
    if all(v is None for v in profile.values()):
        return cached
    _cache_put(key, profile)
    return profile


# ------------------------------------------------------------------ quote ---

def get_quote(symbol: str) -> dict:
    """Quote from the chart API meta + last candles (avoids `.info` entirely)."""
    key = f"quote:{symbol}"
    cached, fresh = _cache_get(key, FRESH_TTL["quote"])
    if cached is not None and fresh:
        return cached
    with _singleflight(key) as flight:
        got, fresh = _cache_get(key, FRESH_TTL["quote"])
        if got is not None and fresh:
            return got
        if flight.skip:
            return _no_quote(got)
        quote = _fetch_quote(key, symbol, cached)
        if quote.get("stale") or "error" in quote and not quote.get("unknown"):
            flight.got_nothing()
        return quote


def _no_quote(cached) -> dict:
    """The last good quote marked old, or an error when there never was one."""
    return {**cached, "stale": True} if cached is not None else {
        "error": "Market data is unavailable right now. Try again in a minute."}


# Prices quoted in a hundredth of a currency (London in pence). Yahoo has no rate for these.
MINOR_UNITS = {"GBp": "GBP", "GBX": "GBP", "ZAc": "ZAR", "ILA": "ILS"}


def get_fx_rate(source: str, target: str) -> float | None:
    """Units of `target` for one `source` from a live quote, or None. Never a guess.

    Yahoo gives four decimals, too few for a small rate: INRUSD is 0.0108 where
    1 / USDINR is 0.0107718. So a small one is read the other way round.
    """
    if major := MINOR_UNITS.get(source):
        rate = 1.0 if major == target else get_fx_rate(major, target)
        return rate / 100 if rate else None

    def live(pair):
        quote = get_quote(f"{pair}=X")
        rate = None if quote.get("stale") else quote.get("regularMarketPrice")
        return rate if isinstance(rate, (int, float)) and rate > 0 else None

    rate = live(source + target)
    if rate and rate < 0.1:
        back = live(target + source)
        rate = 1 / back if back else None
    return rate


def _day_between(before: date, session: date, every_day: bool) -> bool:
    """Whether a trading day may be missing between two sessions. A holiday looks the same."""
    return (session - before).days > (3 if session.weekday() == 0 and not every_day else 1)


def _close_from_change(meta: dict, price) -> float | None:
    """The previous close, from Yahoo's own change for the regular session.

    That percent has three decimals. The full day's change is exact, but it can
    include trading after hours, so it only counts where the two agree.
    """
    pct = meta.get("regularMarketChangePercent")
    if not price or not isinstance(pct, (int, float)) or pct <= -100:
        return None
    close = price / (1 + pct / 100)
    if meta.get("fulldayPrice") and meta.get("fulldayChange") is not None:
        exact = meta["fulldayPrice"] - meta["fulldayChange"]
        if abs(exact / close - 1) < 2e-5:
            return exact
    return close


def _previous_close(records: list[dict], meta: dict, price):
    """Close of the session before the quote's session.

    Matched by date in the exchange's own time zone: if the last candle is the
    quote's session, the one before it is the previous close. Comparing prices
    instead fails on float32 candles (336.6400146 vs 336.64), which made a
    finished session look unchanged.

    Yahoo can leave a session out of its candles: on 24 December 2026 BSE shares,
    Indian funds and coins had none for the 23rd, so the one before was two days
    old. Where a day is missing between the two, Yahoo's own change decides. A
    holiday leaves the same gap, and there both say the same.
    """
    closes = [r["c"] for r in records]
    if len(closes) >= 2 and meta.get("regularMarketTime"):
        offset = meta.get("gmtoffset") or 0
        try:
            session, last, before = (datetime.fromtimestamp(t + offset, timezone.utc).date() for t in (
                meta["regularMarketTime"], *(datetime.fromisoformat(r["t"]).timestamp() for r in (records[-1], records[-2]))))
            day, close = (before, closes[-2]) if last == session else (last, closes[-1])
            if _day_between(day, session, every_day=meta.get("instrumentType") == "CRYPTOCURRENCY"):
                return _close_from_change(meta, price) or close
            return close
        except (KeyError, TypeError, ValueError):
            pass
    if len(closes) >= 2 and price:
        return closes[-2] if abs(closes[-1] - price) <= 1e-6 * abs(price) else closes[-1]
    if not meta.get("previousClose") and meta.get("fulldayPrice") and meta.get("fulldayChange") is not None:
        # chartPreviousClose is the close before the whole range, a month back in a batch.
        return meta["fulldayPrice"] - meta["fulldayChange"]
    return meta.get("previousClose") or meta.get("chartPreviousClose")


def with_missing_close(symbol: str, node: dict, closes: pd.Series) -> pd.Series:
    """`closes` of one symbol in a scan, with the close before the last one put back
    where Yahoo left that day out (see _previous_close).

    A scan's answer only has the full day's change. Where nothing trades after hours
    that is the session's own, so this is for Indian shares and coins. For XLK, on
    14 October 2026, it was wrong.
    """
    coin = symbol.endswith("-USD")
    price, change = node.get("fulldayPrice"), node.get("fulldayChange")
    if len(closes) < 2 or not price or change is None or not (coin or symbol.endswith((".NS", ".BO"))):
        return closes
    before, last = closes.index[-2], closes.index[-1]
    close = float(price - change)
    if (not _day_between(before.date(), last.date(), every_day=coin)
            or abs(price / closes.iloc[-1] - 1) > 1e-4      # the change is another session's
            or abs(close / closes.iloc[-2] - 1) < 1e-4):    # a holiday: nothing is missing
        return closes
    day = last - pd.Timedelta(days=3 if last.weekday() == 0 and not coin else 1)
    return pd.concat([closes.iloc[:-1], pd.Series([close], index=[day]), closes.iloc[-1:]])


def _quote_from(symbol: str, records: list[dict], meta: dict) -> dict:
    """A quote from one symbol's chart meta and daily candles (chart or spark API)."""
    price = meta.get("regularMarketPrice")
    closes = [r["c"] for r in records]
    if price is None and closes:
        price = closes[-1]
    prev = _previous_close(records, meta, price)
    quote = {
        "symbol": symbol,
        "shortName": meta.get("shortName") or symbol,
        "longName": meta.get("longName") or meta.get("shortName") or symbol,
        "currency": meta.get("currency") or _currency_from(symbol),
        "regularMarketPrice": price,
        "previousClose": prev,
        "regularMarketChangePercent": ((price - prev) / prev * 100) if price and prev else None,
        "regularMarketVolume": meta.get("regularMarketVolume") or (records[-1].get("v") if records else None),
        "fiftyTwoWeekHigh": meta.get("fiftyTwoWeekHigh"),
        "fiftyTwoWeekLow": meta.get("fiftyTwoWeekLow"),
        "marketCap": None,
        "regularMarketTime": meta.get("regularMarketTime"),
    }
    # Yahoo keeps answering for dead listings: BEWLTD.NS still has its July 2024 price.
    if quote["regularMarketTime"] and time.time() - quote["regularMarketTime"] > _MAX_QUOTE_AGE:
        quote["stale"] = True
    # enrich from cached yearly history if available (no extra network call)
    hist_cached, _ = _cache_get(f"hist:{symbol}:1y", STALE_TTL)
    if hist_cached:
        vols = [r["v"] for r in hist_cached[-63:] if r["v"]]
        if vols:
            quote["averageDailyVolume3Month"] = sum(vols) / len(vols)
        if not quote["fiftyTwoWeekHigh"]:
            quote["fiftyTwoWeekHigh"] = max(r["h"] for r in hist_cached)
        if not quote["fiftyTwoWeekLow"]:
            quote["fiftyTwoWeekLow"] = min(r["l"] for r in hist_cached)
    return quote


def day_move(quote: dict) -> float | None:
    """The day's change in percent. None when the price or the close before it is missing."""
    price, prev = quote.get("regularMarketPrice"), quote.get("previousClose")
    return round((price / prev - 1) * 100, 2) if price and prev else None


def _currency_from(symbol: str) -> str | None:
    """Currency a symbol trades in when Yahoo didn't say, or None if the symbol doesn't tell."""
    if symbol.endswith((".NS", ".BO")):
        return "INR"
    if symbol.endswith("=X"):
        return symbol[-5:-2]
    return "USD" if symbol.isalpha() else None


def _fetch_quote(key: str, symbol: str, cached):
    """Uncached quote fetch — call only while holding the key's flight lock."""
    quote = None
    try:
        records, meta = _fetch_chart(symbol, range_="5d")
        quote = _quote_from(symbol, records, meta)
    except UnknownSymbolError:
        if cached is None:
            return unknown_quote(symbol)
    except Exception:
        quote = None

    if quote is None:
        df = get_history(symbol, "1y")
        if df.empty or len(df) < 2:
            return _no_quote(cached)
        last, prev = float(df["Close"].iloc[-1]), float(df["Close"].iloc[-2])
        quote = {
            "symbol": symbol,
            "shortName": symbol,
            "longName": symbol,
            "currency": (cached or {}).get("currency") or _currency_from(symbol),
            "regularMarketPrice": last,
            "previousClose": prev,
            "regularMarketChangePercent": (last - prev) / prev * 100 if prev else None,
            "regularMarketVolume": float(df["Volume"].iloc[-1]),
            "averageDailyVolume3Month": float(df["Volume"].tail(63).mean()),
            "fiftyTwoWeekHigh": float(df["High"].max()),
            "fiftyTwoWeekLow": float(df["Low"].min()),
            "marketCap": None,
            "stale": True,
        }

    _cache_put(key, quote)
    return quote


# ----------------------------------------------------------- batch quotes ---

_SPARK_QUOTES_URL = "https://query1.finance.yahoo.com/v7/finance/spark"  # v7 keeps each symbol's chart meta
_SPARK_MAX = 20  # Yahoo answers 400 above 20 symbols
_MAX_SINGLES = 3  # symbols one get_quotes call may retry on their own


def _single_quotes(symbols: list[str]) -> dict:
    """Quotes for symbols a batch answer left out, a few Yahoo calls at a time.
    The ones asked for longest ago go first, so every symbol gets its turn."""
    out, tries = {}, 0
    for s in sorted(symbols, key=lambda s: _cache_get(f"asked:{s}", STALE_TTL)[0] or 0):
        cached, fresh = _cache_get(f"quote:{s}", FRESH_TTL["quote"])
        if cached is not None and fresh:
            out[s] = cached
        elif tries < _MAX_SINGLES:
            tries += 1
            _cache_put(f"asked:{s}", time.time())
            out[s] = get_quote(s)
        elif cached is not None:
            out[s] = {**cached, "stale": True}
        else:
            out[s] = {"symbol": s, "error": "We couldn't get a price for this one yet. Try again in a minute."}
    return out


def get_quotes(symbols: list[str], ask: bool = True) -> dict:
    """Quotes plus a month of daily closes for many symbols, one throttled Yahoo
    call per 20 uncached symbols instead of one call each (and a chart call each
    for the closes). Same fields and previous-close rule as get_quote, whose
    cache it fills. Returns {"quotes": {sym: quote}, "closes": {sym: [close, ...]}}.
    With `ask` off it reads the cache only, for a caller that has just seen Yahoo fail."""
    out, todo, left_out = {}, [], []
    for s in symbols:
        cached, fresh = _cache_get(f"batch:{s}", FRESH_TTL["quote"])
        if cached is not None and fresh:
            out[s] = cached
        elif cached is None and is_unknown(s):
            out[s] = {"quote": unknown_quote(s), "closes": []}
        else:
            todo.append(s)

    for i in range(0, len(todo), _SPARK_MAX):
        chunk = todo[i:i + _SPARK_MAX]
        try:
            data = _get_json(_SPARK_QUOTES_URL, {"symbols": ",".join(chunk), "range": "1mo", "interval": "1d"}) if ask else {}
            answered = ask
        except Exception as exc:
            data, answered = {}, _is_404(exc)  # 404: Yahoo has none of these
        for result in (data.get("spark") or {}).get("result") or []:
            try:
                sym = result["symbol"]
                resp = result["response"][0]
                closes = (resp["indicators"]["quote"][0].get("close") or [])
                records = [{"t": pd.Timestamp(t, unit="s", tz="UTC").isoformat(), "c": float(c)}
                           for t, c in zip(resp.get("timestamp") or [], closes) if c is not None]
                quote = _quote_from(sym, records, resp.get("meta") or {})
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                _note(_SPARK_QUOTES_URL, exc)
                continue
            if sym not in chunk or not quote["regularMarketPrice"]:
                continue
            out[sym] = {"quote": quote, "closes": [r["c"] for r in records]}
            _cache_put(f"batch:{sym}", out[sym])
            _cache_put(f"quote:{sym}", quote)
        for s in chunk:
            if s in out:
                continue
            stale, _ = _cache_get(f"batch:{s}", FRESH_TTL["quote"])
            single, current = _cache_get(f"quote:{s}", FRESH_TTL["quote"])
            if single is not None and current:  # read on its own a moment ago, by an order for example
                out[s] = {"quote": single, "closes": (stale or {}).get("closes", [])}
            elif stale is not None:  # last good answer, marked so the UI shows its age
                out[s] = {"quote": {**stale["quote"], "stale": True}, "closes": stale["closes"]}
            elif answered:  # Yahoo answered without this one: try it on its own
                left_out.append(s)
            else:  # Yahoo is failing: don't add one throttled call per symbol on top
                out[s] = {"quote": {"symbol": s, "error": "Market data temporarily unavailable."}, "closes": []}

    out.update({s: {"quote": q, "closes": []} for s, q in _single_quotes(left_out).items()})
    return {"quotes": {s: out[s]["quote"] for s in symbols},
            "closes": {s: out[s]["closes"] for s in symbols}}


def get_quotes_together(key: str, symbols: list[str], patience: float) -> dict:
    """get_quotes for a page that many people open at once. They share one round of
    calls, or its failure. They wait for it in the threads that all routes share, so
    after `patience` seconds they get what is cached."""
    with _singleflight(key, patience) as flight:
        if flight.skip:
            return get_quotes(symbols, ask=False)
        got = get_quotes(symbols)
        if all("error" in q or q.get("stale") for q in got["quotes"].values()):
            flight.got_nothing()
        return got


# --------------------------------------------------------------- overview ---

OVERVIEW_SYMBOLS =['AAPL', 'MSFT', 'NVDA', 'TSLA', 'AMZN', 'META', 'GOOGL',
                    'JPM', 'V', 'WMT', 'JNJ', 'PG', 'XOM', 'BAC', 'MA']

# Static approximate caps (USD) used only for heatmap tile sizing when live
# caps are unavailable — sizing is cosmetic, not displayed as data.
_APPROX_CAPS = {
    'AAPL': 3.4e12, 'MSFT': 3.6e12, 'NVDA': 3.5e12, 'AMZN': 2.3e12,
    'GOOGL': 2.4e12, 'META': 1.6e12, 'TSLA': 1.1e12, 'JPM': 8e11,
    'V': 7e11, 'WMT': 8e11, 'JNJ': 4e11, 'PG': 4e11, 'XOM': 5e11,
    'BAC': 3.5e11, 'MA': 5e11,
}


def get_market_overview() -> dict:
    key = "overview"
    cached, fresh = _cache_get(key, FRESH_TTL["overview"])
    if cached is not None and fresh:
        return cached

    results = []
    try:
        # ONE batched spark request for all symbols
        data = _get_json(_SPARK_URL, {
            "symbols": ",".join(OVERVIEW_SYMBOLS),
            "range": "5d",
            "interval": "1d",
        })
        for sym in OVERVIEW_SYMBOLS:
            try:
                series = data.get(sym) or {}
                closes = [c for c in (series.get("close") or []) if c is not None]
                if len(closes) < 2:
                    continue
                curr, prev = float(closes[-1]), float(closes[-2])
                results.append({
                    "symbol": sym,
                    "price": curr,
                    "change": (curr - prev) / prev * 100,
                    "volume": 0,
                    "marketCap": _APPROX_CAPS.get(sym),
                })
            except Exception:
                continue
    except Exception:
        results = []

    if not results:
        if cached is not None:
            return cached
        return {"error": "We couldn't load US prices right now. Try again in a minute."}

    results = sorted(results, key=lambda x: x["change"], reverse=True)
    overview = {
        "top_gainers": results[:5],
        "top_losers": results[-5:],
        "most_active": sorted(results, key=lambda x: abs(x["change"]), reverse=True)[:5],
        "all_assets": results,
    }
    _cache_put(key, overview)
    return overview


# --------------------------------------------------------------- trending ---

def get_trending() -> list:
    """Trending US tickers with quotes; cached, stale-if-error."""
    key = "trending"
    cached, fresh = _cache_get(key, FRESH_TTL["overview"])
    if cached is not None and fresh:
        return cached

    try:
        data = _get_json("https://query1.finance.yahoo.com/v1/finance/trending/US",
                         {"count": 10})
        results = data.get('finance', {}).get('result', [{}])[0].get('quotes', [])
        symbols = [q.get('symbol') for q in results if q.get('symbol')][:8]
        quotes = []
        for sym in symbols:
            q = get_quote(sym)
            if 'error' not in q:
                quotes.append(q)
        if quotes:
            _cache_put(key, quotes)
            return quotes
    except Exception:
        pass

    return cached if cached is not None else []
