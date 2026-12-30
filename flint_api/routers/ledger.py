"""Accounts: the paper trading ledger (orders, positions, activity) and the
read-only real accounts of the user's broker connections (holdings, live
from the broker), plus performance.

Rules that protect the record:
- The server prices every order from a live quote; the client never sends a price.
- Stale quotes, and quotes older than the last session, are refused rather
  than filled. When the market is shut, an order fills at the last close and
  the answer says so.
- The account row is locked while an order is checked and written, so two
  concurrent sells cannot oversell and two buys cannot overspend.
- client_order_id makes a double-submitted order land once.
- Fills are append-only; positions and cash are derived from them.
- Real accounts never take orders: they aren't rows in the database at all,
  only broker connections held in the user's browser (broker_jar.py).
"""
import math
import re
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request, Response
from pydantic import BaseModel, Field, StringConstraints

import data_source
import pulse_engine

from .. import db, performance
from ..broker_jar import Jar
from ..brokers import ADAPTERS
from ..errors import AppError, Forbidden, NotFound, Unavailable
from .brokers import MAX_QUOTE_AGE
from .brokers import label as broker_label
from .brokers import live as live_broker
from ..ratelimit import limit
from ..security import Principal
from ..validators import Symbol

router = APIRouter(prefix="/accounts", tags=["ledger"])

# Exchanges that quote in minor units: (major currency, multiplier).
_MINOR_UNITS = {"GBp": ("GBP", Decimal("0.01")), "GBX": ("GBP", Decimal("0.01")),
                "ZAc": ("ZAR", Decimal("0.01")), "ILA": ("ILS", Decimal("0.01"))}
_MAX_QUOTED_POSITIONS = 50
# Below this, Yahoo's four decimals are too few for an exchange rate.
_SMALL_RATE = Decimal("0.1")
# With no index trade for this long, the market is shut (a holiday or an early close).
_QUIET = timedelta(minutes=30)


def _time(q: dict) -> datetime | None:
    at = q.get("regularMarketTime")
    return datetime.fromtimestamp(at, timezone.utc) if at else None


def _stopped(symbol: str, at: datetime) -> Unavailable:
    return Unavailable(f"{symbol} last traded on {at.day} {at:%B %Y}, before the latest market session, "
                       "so the order wasn't filled. Check the symbol, or try again once it trades.")


def _live_price(symbol: str, quotes: dict | None = None) -> tuple[Decimal, str, datetime | None]:
    """Price, currency and when it traded. `quotes` are ones already fetched, used instead of asking."""
    try:
        q = data_source.get_quote(symbol) if quotes is None else quotes.get(symbol)
    except Exception:
        q = None
    price = (q or {}).get("regularMarketPrice")
    if not q or q.get("error") or not isinstance(price, (int, float)) or not math.isfinite(price) or price <= 0:
        raise Unavailable("We couldn't get a live price for that symbol. Try again shortly.")
    if q.get("stale"):
        at = _time(q)
        if at and datetime.now(timezone.utc) - at > timedelta(seconds=MAX_QUOTE_AGE):
            raise _stopped(symbol, at)
        raise Unavailable("The latest price is out of date, so the order wasn't filled. Try again shortly.")
    currency = q.get("currency")
    if not currency:
        raise Unavailable(f"We couldn't tell which currency {symbol} trades in, so the order wasn't filled. Try again shortly.")
    value = Decimal(str(price))
    if currency in _MINOR_UNITS:
        currency, factor = _MINOR_UNITS[currency]
        value *= factor
    return value, currency.upper(), _time(q)


def _fx_quote(from_ccy: str, to_ccy: str, quotes: dict | None = None) -> tuple[Decimal, datetime | None]:
    """Units of to_ccy per one unit of from_ccy, from a live FX quote, and when it was quoted."""
    if from_ccy == to_ccy:
        return Decimal(1), None
    rate, _, at = _live_price(f"{from_ccy}{to_ccy}=X", quotes)
    if rate < _SMALL_RATE:  # INRUSD is quoted as 0.0108; 1 / USDINR is 0.0107718
        inverse, _, at = _live_price(f"{to_ccy}{from_ccy}=X", quotes)
        rate = (1 / inverse).quantize(Decimal("1e-10"))
    return rate, at


def _fx(from_ccy: str, to_ccy: str, quotes: dict | None = None) -> Decimal:
    return _fx_quote(from_ccy, to_ccy, quotes)[0]


def _batch(symbols: list[str]) -> dict:
    """Quotes by symbol, one Yahoo call per 20. Nothing at all if that fails."""
    try:
        return data_source.get_quotes(symbols)["quotes"]
    except Exception:
        return {}


def _market_closed(symbol: str, as_of: datetime | None) -> bool | None:
    """Whether the symbol's market is shut now; None for an exchange whose hours
    aren't known here. Raises if the price is older than the last session, which
    is read from the market's index so that holidays need no calendar."""
    if performance.is_crypto(symbol):
        return False
    now = datetime.now(timezone.utc)
    if symbol.endswith((".NS", ".BO")):
        market, index = "in", "^NSEI"
    elif re.search(r"[.=^]", symbol):
        market, index = None, None
    else:
        market, index = "us", "^GSPC"
    last = None
    if index:
        try:
            q = data_source.get_quote(index) or {}
            last = None if q.get("stale") else _time(q)  # an old copy says nothing about today
        except Exception:
            pass
    # Both sessions sit inside one UTC day, so UTC dates compare sessions.
    if as_of and last and as_of.date() < last.date():
        raise _stopped(symbol, as_of)
    if market is None:
        return None
    return pulse_engine.session(market)["state"] == "closed" or bool(last and now - last > _QUIET)


def _account(conn, account_id: UUID, *, lock: bool = False) -> dict:
    sql = "select id, name, currency, starting_cash, created_at, kind from accounts where id = %s"
    row = conn.execute(sql + (" for update" if lock else ""), (account_id,)).fetchone()
    if row is None:
        raise NotFound("Account not found.")
    return row


def _book(conn, account: dict) -> tuple[Decimal, dict]:
    """Replay fills (average-cost method). Returns cash and open positions,
    all money in the account currency."""
    cash = Decimal(account["starting_cash"])
    book: dict = {}
    fills = conn.execute(
        "select symbol, side, quantity, price, currency, fx_rate, fee from fills "
        "where account_id = %s order by filled_at, id", (account["id"],)).fetchall()
    for f in fills:
        p = book.setdefault(f["symbol"], {"quantity": Decimal(0), "cost": Decimal(0),
                                          "realized": Decimal(0), "currency": f["currency"]})
        gross = f["quantity"] * f["price"] * f["fx_rate"]
        fee = f["fee"] * f["fx_rate"]
        if f["side"] == "buy":
            cash -= gross + fee
            p["quantity"] += f["quantity"]
            p["cost"] += gross + fee
        else:
            avg = p["cost"] / p["quantity"] if p["quantity"] else Decimal(0)
            cost_out = avg * f["quantity"]
            p["realized"] += gross - fee - cost_out
            p["cost"] -= cost_out
            p["quantity"] -= f["quantity"]
            cash += gross - fee
    return cash, book


def _money(value: Decimal) -> str:
    return str(value.quantize(Decimal("0.0001")))


def _qty(value: Decimal) -> str:
    """100, not 1E+2."""
    return format(value.normalize(), "f")


# ------------------------------------------------------------------ routes --

@router.get("")
def list_accounts(request: Request, user: Principal = Depends(limit("standard"))):
    """Paper accounts from the database, then one real account per broker
    connection in this browser (its id is the connection id)."""
    with db.user_tx(user.user_id) as conn:
        rows = conn.execute("select id, name, currency, starting_cash, created_at, kind from accounts "
                            "order by created_at").fetchall()
    paper = [{"id": str(r["id"]), "name": r["name"], "kind": r["kind"], "currency": r["currency"],
              "starting_cash": _money(r["starting_cash"]), "created_at": r["created_at"], "broker": None, "sync": None}
             for r in rows]
    real = [{"id": c.id, "name": f"{broker_label(c)} {c.broker_user_id}"[:40], "kind": "real",
             "currency": ADAPTERS[c.broker].CURRENCY,
             "starting_cash": None, "created_at": c.connected_at, "broker": c.broker,
             "sync": {"connection_id": c.id, "status": c.status, "last_synced_at": None}}
            for c in Jar.of(request, user.user_id).connections()]
    return {"accounts": paper + real}


def _paper(account: dict) -> dict:
    if account["kind"] != "paper":
        raise Forbidden("Real accounts are read-only. Paper orders and positions live on paper accounts.")
    return account


@router.get("/{account_id}/positions")
def positions(account_id: UUID, user: Principal = Depends(limit("standard"))):
    with db.user_tx(user.user_id) as conn:
        account = _paper(_account(conn, account_id))
        cash, book = _book(conn, account)

    base = account["currency"]
    # Every price in one go, then every exchange rate, both ways round because _fx may need the other one.
    quotes = _batch([s for s, p in sorted(book.items()) if p["quantity"] > 0][:_MAX_QUOTED_POSITIONS])
    currencies = {_MINOR_UNITS.get(q["currency"], (q["currency"],))[0].upper()
                  for q in quotes.values() if q.get("currency")} - {base}
    quotes |= _batch([pair for c in sorted(currencies) for pair in (f"{c}{base}=X", f"{base}{c}=X")])
    open_positions, realized_total = [], Decimal(0)
    for symbol, p in sorted(book.items()):
        realized_total += p["realized"]
        if p["quantity"] <= 0:
            continue
        row = {"symbol": symbol, "quantity": _qty(p["quantity"]), "currency": p["currency"],
               "avg_cost": _money(p["cost"] / p["quantity"]), "cost_basis": _money(p["cost"]),
               "realized_pnl": _money(p["realized"]),
               "last_price": None, "fx_rate": None, "market_value": None, "unrealized_pnl": None, "price_unavailable": False}
        if len(open_positions) < _MAX_QUOTED_POSITIONS:
            try:
                price, ccy, _ = _live_price(symbol, quotes)
                rate = _fx(ccy, base, quotes)
                value = p["quantity"] * price * rate
                row.update(last_price=str(price), fx_rate=str(rate), market_value=_money(value),
                           unrealized_pnl=_money(value - p["cost"]))
            except Unavailable:
                row["price_unavailable"] = True
        open_positions.append(row)

    return {"account": {"id": str(account["id"]), "name": account["name"], "currency": base,
                        "starting_cash": _money(account["starting_cash"])},
            "cash": _money(cash), "realized_pnl": _money(realized_total),
            "positions": open_positions}


@router.get("/{account_id}/fills")
def fills(account_id: UUID, user: Principal = Depends(limit("standard")),
          limit_: Annotated[int, Query(alias="limit", ge=1, le=200)] = 50):
    with db.user_tx(user.user_id) as conn:
        _account(conn, account_id)
        rows = conn.execute(
            "select id, symbol, side, quantity, price, currency, fx_rate, fee, stop_price, note, filled_at "
            "from fills where account_id = %s order by filled_at desc limit %s",
            (account_id, limit_)).fetchall()
    return {"fills": [{**r, "id": str(r["id"]), **{k: format(r[k], "f") for k in ("quantity", "price", "fx_rate", "fee")},
                       "stop_price": str(r["stop_price"]) if r["stop_price"] is not None else None}
                      for r in rows]}


class OrderBody(BaseModel):
    symbol: Symbol
    side: Literal["buy", "sell"]
    quantity: Annotated[Decimal, Field(gt=0, le=Decimal("1e9"), max_digits=20, decimal_places=8)]
    stop_price: Annotated[Decimal | None, Field(gt=0, le=Decimal("1e12"), max_digits=24, decimal_places=8)] = None
    note: Annotated[str | None, StringConstraints(max_length=500)] = None
    client_order_id: UUID


@router.post("/{account_id}/orders", status_code=201)
def place_order(account_id: UUID, body: OrderBody, user: Principal = Depends(limit("write"))):
    """Paper market order, filled at the live price, or at the last close when
    the market is shut (`market_closed`, `price_as_of`)."""
    with db.user_tx(user.user_id) as conn:
        base = _paper(_account(conn, account_id))["currency"]

    # Network calls happen outside the locking transaction.
    price, ccy, as_of = _live_price(body.symbol)
    closed = _market_closed(body.symbol, as_of)
    fx = _fx(ccy, base)
    if body.side == "buy" and body.stop_price is not None and body.stop_price >= price:
        raise AppError("A stop for a buy must sit below the current price.")

    with db.user_tx(user.user_id) as conn:
        account = _account(conn, account_id, lock=True)
        existing = conn.execute("select id from fills where client_order_id = %s",
                                (body.client_order_id,)).fetchone()
        if existing:
            return {"fill_id": str(existing["id"]), "duplicate": True}

        cash, book = _book(conn, account)
        if body.side == "buy":
            needed = body.quantity * price * fx
            if needed > cash:
                raise AppError(f"Not enough paper cash. This order needs {_money(needed)} {base} "
                               f"and you have {_money(cash)} {base}.")
        else:
            held = book.get(body.symbol, {}).get("quantity", Decimal(0))
            if body.quantity > held:
                raise AppError(f"You can sell up to {_qty(held)} of {body.symbol}. "
                               "Short selling isn't available yet.")

        row = conn.execute(
            "insert into fills (user_id, account_id, symbol, side, quantity, price, currency, fx_rate, "
            "stop_price, note, client_order_id) values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
            "returning id, filled_at",
            (user.user_id, account_id, body.symbol, body.side, body.quantity, price, ccy, fx,
             body.stop_price, body.note, body.client_order_id)).fetchone()

    return {"fill_id": str(row["id"]), "duplicate": False, "symbol": body.symbol, "side": body.side,
            "quantity": _qty(body.quantity), "price": str(price), "currency": ccy, "fx_rate": str(fx),
            "filled_at": row["filled_at"], "market_closed": closed, "price_as_of": as_of}


# ---------------------------------------------------------- real holdings --

def _pct(num: Decimal, den: Decimal) -> str | None:
    return str((num / den * 100).quantize(Decimal("0.01"))) if den else None


@router.get("/{account_id}/holdings")
def holdings(account_id: UUID, request: Request, response: Response, user: Principal = Depends(limit("expensive"))):
    """A real account's holdings, live from the broker. Each row is in its own
    currency; `market_value_base` converts it to the user's base currency."""
    jar = Jar.of(request, user.user_id)
    c = jar.get(str(account_id))
    with db.user_tx(user.user_id) as conn:
        if c is None:
            _account(conn, account_id)
            raise AppError("Paper accounts show positions, not broker holdings.")
        base = conn.execute("select base_currency from users").fetchone()["base_currency"]
    rows, _, not_shown = live_broker(jar, c, positions=False)
    rows.sort(key=lambda r: r["symbol"])
    response.headers.update(jar.headers())
    as_of = datetime.now(timezone.utc)
    account = {"id": c.id, "name": f"{broker_label(c)} {c.broker_user_id}"[:40],
               "currency": ADAPTERS[c.broker].CURRENCY}

    rates: dict[str, Decimal | None] = {}
    fx: dict[str, dict] = {}
    for ccy in sorted({r["currency"] for r in rows}):
        try:
            rates[ccy], at = _fx_quote(ccy, base)
        except Unavailable:
            rates[ccy], at = None, None
        if ccy != base:
            fx[ccy] = {"rate": str(rates[ccy]) if rates[ccy] is not None else None, "as_of": at,
                       "source": "Yahoo Finance (delayed)"}

    # Cost is unknown for some brokers (crypto balances), and a price can be
    # missing; those parts are null and left out of totals rather than guessed.
    # The totals name the holdings they leave out. With nothing to add up, a
    # total is null, not zero.
    out, total_value, total_invested, total_pnl, total_base = [], Decimal(0), Decimal(0), Decimal(0), Decimal(0)
    base_complete, left_out, costed = True, [], 0
    for r in rows:
        price = r["last_price"]
        value = r["quantity"] * price if price is not None else None
        invested = r["quantity"] * r["avg_price"] if r["avg_price"] is not None else None
        pnl = value - invested if value is not None and invested is not None else None
        rate = rates.get(r["currency"])
        if value is None:
            left_out.append(r["broker_symbol"])
        else:
            total_value += value
        if pnl is not None:
            costed += 1
            total_invested += invested
            total_pnl += pnl
        if rate is None:
            base_complete = False
        elif value is not None:
            total_base += value * rate
        day = (_pct(r["last_price"] - r["close_price"], r["close_price"])
               if r["last_price"] is not None and r["close_price"] else None)
        out.append({"symbol": r["symbol"], "broker_symbol": r["broker_symbol"], "exchange": r["exchange"],
                    "isin": r["isin"], "quantity": _qty(r["quantity"]), "currency": r["currency"],
                    "margin_funded_quantity": _qty(r["margin_funded"]) if r["margin_funded"] else None,
                    "avg_price": _money(r["avg_price"]) if r["avg_price"] is not None else None,
                    "last_price": _money(r["last_price"]) if r["last_price"] is not None else None,
                    "price_unavailable": value is None,
                    "market_value": _money(value) if value is not None else None,
                    "invested": _money(invested) if invested is not None else None,
                    "unrealized_pnl": _money(pnl) if pnl is not None else None,
                    "unrealized_pnl_pct": _pct(pnl, invested) if pnl is not None else None,
                    "day_change_pct": day,
                    "fx_rate": str(rate) if rate is not None else None,
                    "market_value_base": _money(value * rate) if rate is not None and value is not None else None})

    priced = len(left_out) < len(rows) or not rows
    costed = costed or not rows
    return {"account": {"id": str(account["id"]), "name": account["name"], "kind": "real",
                        "currency": account["currency"]},
            "as_of": as_of,
            "base_currency": base,
            "fx": fx,
            "holdings": out,
            "not_shown": not_shown,
            "totals": {"market_value": _money(total_value) if priced else None,
                       "invested": _money(total_invested) if costed else None,
                       "unrealized_pnl": _money(total_pnl) if costed else None,
                       "unrealized_pnl_pct": _pct(total_pnl, total_invested),
                       "market_value_base": _money(total_base) if base_complete and priced else None,
                       "left_out": left_out}}


# ------------------------------------------------------------- performance --

@router.get("/{account_id}/performance")
def account_performance(account_id: UUID, request: Request, user: Principal = Depends(limit("expensive")),
                        period: Literal["1m", "3m", "6m", "1y", "ytd", "all"] = "6m"):
    if Jar.of(request, user.user_id).get(str(account_id)) is not None:
        # Broker data is never stored, so there is no history to measure.
        return {"account_id": str(account_id), "kind": "real", "currency": "INR", "period": period,
                "start": None, "end": None, "twr_pct": None, "xirr_pct": None, "series": [], "benchmark": None,
                "method": "Broker accounts are read live and nothing is stored, so there is no history to chart.",
                "xirr_note": "Performance over time is only kept for paper accounts."}
    today = date.today()
    with db.user_tx(user.user_id) as conn:
        account = _account(conn, account_id)
        start = performance.period_start(period, account["created_at"].date(), today)
        fills_ = conn.execute("select symbol, side, quantity, price, currency, fx_rate, fee, filled_at "
                              "from fills where account_id = %s", (account_id,)).fetchall()

    dates, values = performance.paper_values(account, fills_, start, today)
    flows = [0.0] * len(values)
    method = "Paper: the fill ledger replayed against daily closes. No deposits or withdrawals."

    result = {"account_id": str(account_id), "kind": account["kind"], "currency": account["currency"],
              "period": period, "start": dates[0].isoformat() if dates else None,
              "end": dates[-1].isoformat() if dates else None, "method": method}
    if len(dates) < 2:
        return {**result, "twr_pct": None, "xirr_pct": None,
                "xirr_note": "Not enough history yet.", "series": [], "benchmark": None}
    return {**result, **performance.summarise(dates, values, flows),
            "benchmark": performance.benchmark(account["currency"], dates, today)}
