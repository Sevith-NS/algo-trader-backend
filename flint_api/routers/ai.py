"""AI assistant chat and the multi-agent trading desk."""
import logging
from functools import partial
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends
from pydantic import BaseModel, Field, ValidationInfo, field_validator

import agents_desk
import ai_assistant
import llm_router

from .. import db, usage
from ..errors import Unavailable
from ..ratelimit import limit
from ..security import Principal, require_admin
from ..stores import DbJournalStore, DbResearchRuns
from ..validators import Symbol
from . import chats
from ._common import sse
from .portfolio import Position

router = APIRouter(tags=["ai"])

_MAX_CONTEXT_JSON = 20_000
_MAX_QUESTION = 4000
_MAX_ANSWER = 16_000  # what chat history keeps of a reply


def _bounded_context(value: dict | None) -> dict | None:
    """Free-form portfolio snapshots are forwarded to a billed model, so their
    serialised size is capped here (audit finding 2)."""
    import json
    if value is not None and len(json.dumps(value, default=str)) > _MAX_CONTEXT_JSON:
        raise ValueError("Portfolio snapshot is too large.")
    return value


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str

    @field_validator("content")
    @classmethod
    def _bounded(cls, value: str, info: ValidationInfo) -> str:
        """The app sends past answers back as they were, so a long one is cut here, not refused."""
        if info.data.get("role") == "assistant":
            return value[:_MAX_ANSWER]
        if len(value) > _MAX_QUESTION:
            raise ValueError(f"Keep a question under {_MAX_QUESTION} characters.")
        return value


class ChatBody(BaseModel):
    messages: Annotated[list[ChatMessage], Field(min_length=1, max_length=40)]
    portfolio: dict | None = None
    symbol: Symbol | None = None
    # The saved chat this turn continues; omitted, the turn starts a new one.
    thread_id: UUID | None = None
    # Server-Sent Events, the reply piece by piece; off, one JSON answer (older tabs).
    stream: bool = False

    _check_portfolio = field_validator("portfolio")(_bounded_context)


CurrencyCode = Annotated[str, Field(pattern=r"^[A-Za-z]{3}$")]


class DeskPosition(Position):
    currency: CurrencyCode | None = None
    # Account currency per unit of `currency`. Left out when the caller doesn't know it.
    fx_rate: Annotated[float, Field(gt=0, le=1e6)] | None = None


class DeskPortfolio(BaseModel):
    balance: Annotated[float, Field(ge=0, le=1e12)] = 0.0
    account_currency: CurrencyCode | None = None
    # The whole book, so its size is right: it is priced in batches of 20.
    positions: Annotated[list[DeskPosition], Field(max_length=100)] = []


class DeskBody(BaseModel):
    symbol: Symbol
    portfolio: DeskPortfolio | None = None
    stream: bool = True


def _markets(user_id: str) -> list:
    """The markets the user follows; [] when the store is down, so it never costs the answer."""
    try:
        with db.user_tx(user_id) as conn:
            return conn.execute("select markets from users").fetchone()["markets"] or []
    except Exception:
        logging.getLogger(__name__).exception("followed markets read failed")
        return []


def _keep(user_id: str, body: ChatBody, reply: str, background: BackgroundTasks) -> str | None:
    """Save the answered turn and return its chat id. History is a convenience:
    a store that is down never costs the reply."""
    thread_id = str(body.thread_id) if body.thread_id else None
    question = body.messages[-1]
    if question.role == "user":
        try:
            thread_id = chats.save_turn(user_id, body.thread_id, question.content, reply, body.symbol)
            if body.thread_id is None:  # a new chat gets its short title after the reply is sent
                background.add_task(chats.name_thread, user_id, thread_id, question.content, reply)
        except Exception:
            logging.getLogger(__name__).exception("chat history write failed")
    return thread_id


def _chat_events(user_id: str, body: ChatBody, background: BackgroundTasks):
    """`delta` frames as the model writes, then `done` with the chat id once the
    whole reply is saved; `error` instead if it fails (after any partial text)."""
    parts = []
    try:
        for piece in ai_assistant.chat_stream([m.model_dump() for m in body.messages], body.portfolio, body.symbol):
            parts.append(piece)
            yield {"type": "delta", "text": piece}
    except llm_router.AnswerCut:
        yield {"type": "error", "message": ai_assistant.CUT_OFF}
        return
    except Exception:
        logging.getLogger(__name__).exception("assistant stream failed")
        yield {"type": "error", "message": ai_assistant.UNAVAILABLE}
        return
    reply = "".join(parts).strip()
    if not reply:
        yield {"type": "error", "message": ai_assistant.UNAVAILABLE}
        return
    # The background task runs once this stream ends (FastAPI attaches it to the response).
    yield {"type": "done", "thread_id": _keep(user_id, body, reply, background)}


@router.post("/ai-chat")
def ai_chat(body: ChatBody, background: BackgroundTasks, user: Principal = Depends(limit("expensive"))):
    # Checked before the model is called, so a wrong id costs no model call.
    if body.thread_id is not None:
        chats.assert_owned(user.user_id, body.thread_id)
    if body.stream and not ai_assistant.configured():
        raise Unavailable("The assistant isn't configured yet.")
    usage.spend(user.user_id, "chat")
    # An INR account already says India; for the rest, the markets followed decide which listing a name means.
    if (body.portfolio or {}).get("currency") != "INR" and (markets := _markets(user.user_id)):
        body.portfolio = {**(body.portfolio or {}), "markets": markets}
    if body.stream:
        return sse(_chat_events(user.user_id, body, background))
    result = ai_assistant.chat(
        messages=[m.model_dump() for m in body.messages],
        portfolio=body.portfolio,
        symbol=body.symbol,
    )
    if "error" in result:
        raise Unavailable(result["error"])
    result["thread_id"] = _keep(user.user_id, body, result["reply"], background)
    return result


@router.post("/agents/run")
def agents_run(body: DeskBody, user: Principal = Depends(limit("agents"))):
    # The desk keeps notes only in this user's journal, and sizes with this
    # user's own risk-per-trade setting (None before onboarding).
    store = DbJournalStore(user.user_id)
    with db.user_tx(user.user_id) as conn:
        # The currency is for a page opened before the app sent it. With two in use, which one is meant is a guess.
        row = conn.execute("select risk_per_trade_pct, (select min(currency) from accounts "
                           "having count(distinct currency) = 1) as currency from users").fetchone()
    risk_pct = float(row["risk_per_trade_pct"]) if row and row["risk_per_trade_pct"] is not None else None
    runs = DbResearchRuns()
    portfolio = body.portfolio.model_dump(exclude_none=True) if body.portfolio else None
    if portfolio and row and row["currency"]:
        portfolio.setdefault("account_currency", row["currency"])
    refusal = partial(usage.refusal, user.user_id, "desk")
    if not body.stream:
        return agents_desk.run_desk_sync(body.symbol, portfolio=portfolio,
                                         store=store, risk_pct=risk_pct, runs=runs, refusal=refusal)
    return sse(agents_desk.run_desk(body.symbol, portfolio=portfolio,
                                    store=store, risk_pct=risk_pct, runs=runs, refusal=refusal))


@router.get("/agents/routing")
def agents_routing(user: Principal = Depends(limit("standard"))):
    """Operator diagnostics: where model calls are going. Admins only (audit finding 12)."""
    require_admin(user)
    return llm_router.status()
