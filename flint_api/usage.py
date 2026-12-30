"""Daily AI allowances, counted in Postgres.

ratelimit.py stops bursts, but its buckets live in one process: every new
server instance starts them full. These counts are shared by all instances and
follow the Indian calendar day.
"""
import logging
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import psycopg

from . import db
from .errors import RateLimited
from .settings import settings
from .stores import _TODAY

log = logging.getLogger("flint.api")

# feature -> (calls a user gets each day, what to call them)
ALLOWANCES = {"chat": (40, "chats"), "desk": (5, "desk runs"), "deep_dive": (10, "deep dives")}
# Every user together. 0 switches AI off.
DAILY_TOTAL = settings.ai_daily_total

# Checks and adds in one statement, so calls at the same moment can't both take
# the last one. A row comes back only from a count that had room.
_SPEND = """
with mine as (
  insert into ai_usage (user_id, day, feature, used) values (%(user)s, {today}, %(feature)s, 1)
  on conflict (user_id, day, feature) do update set used = ai_usage.used + 1 where ai_usage.used < %(allowance)s
  returning 1),
everyone as (
  insert into ai_usage_totals (day, used) select {today}, 1 from mine
  on conflict (day) do update set used = ai_usage_totals.used + 1 where ai_usage_totals.used < %(total)s
  returning 1)
select exists (select from mine) as mine, exists (select from everyone) as everyone"""

_failing = False


def _limited(message: str) -> RateLimited:
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    midnight = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return RateLimited(message, headers={"Retry-After": str(int((midnight - now).total_seconds()) + 1)})


def refusal(user_id: str, feature: str) -> str | None:
    """spend(), for an engine that only knows late whether it will call a model:
    the sentence to show when the allowance is used up, or None to go ahead."""
    try:
        spend(user_id, feature)
    except RateLimited as exc:
        return exc.message
    return None


def spend(user_id: str, feature: str) -> None:
    """Take one call from today's allowance, or raise RateLimited. If the count
    can't be kept, the call goes ahead: a limit must not take AI down."""
    global _failing
    allowance, name = ALLOWANCES[feature]
    if DAILY_TOTAL <= 0:
        raise RateLimited("AI answers are switched off right now. Everything else in Polaris still works.")
    try:
        with db.user_tx(user_id) as conn:
            row = conn.execute(_SPEND.format(today=_TODAY), {
                "user": user_id, "feature": feature, "allowance": allowance, "total": DAILY_TOTAL}).fetchone()
            # Raised inside the transaction, so a refused call takes nothing.
            if not row["mine"]:
                raise _limited(f"You've used your {allowance} {name} for today. You'll get more at midnight India time.")
            if not row["everyone"]:
                raise _limited("Polaris has reached its AI limit for today. Try again after midnight India time.")
        _failing = False
    except psycopg.Error as exc:
        if not _failing:  # once, not on every call until it is fixed
            log.error("AI allowances aren't being counted, so calls are unlimited cause=%s", type(exc).__name__)
        _failing = True
