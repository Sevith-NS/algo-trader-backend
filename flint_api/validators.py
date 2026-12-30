"""Input types validated at the edge, before any engine sees them.

A raw caller-chosen symbol used to become a cache key, a dict key and an
outbound URL across 13 routes (audit findings 5, 6, 9, 10). Constraining its
shape here bounds all of them at once.
"""
import re
from typing import Annotated

from fastapi import Query
from pydantic import AfterValidator, StringConstraints

from .errors import AppError

# Yahoo-style symbols: AAPL, BRK-B, RELIANCE.NS, M&M.NS, ^GSPC, EURUSD=X, GC=F, BTC-USD
SYMBOL_PATTERN = r"^[A-Za-z0-9^][A-Za-z0-9.\-=&^]{0,23}$"

Symbol = Annotated[
    str,
    StringConstraints(strip_whitespace=True, pattern=SYMBOL_PATTERN),
    AfterValidator(str.upper),
]

_MAX_SYMBOLS = 250  # our watchlists hold 100; a broker's lists can be longer
SymbolList = Annotated[str, Query(min_length=1, max_length=6000)]


def split_symbols(symbols: str) -> list[str]:
    """The symbols in a comma separated list, each of them once."""
    wanted = list(dict.fromkeys(s.strip().upper() for s in symbols.split(",") if s.strip()))
    if not 0 < len(wanted) <= _MAX_SYMBOLS or not all(re.fullmatch(SYMBOL_PATTERN, s) for s in wanted):
        raise AppError(f"Send 1 to {_MAX_SYMBOLS} symbols, separated by commas.")
    return wanted


# Registry ids (universes, screens, scopes, strategies) are closed sets checked
# by the engines; this only bounds their shape and length.
RegistryId = Annotated[str, StringConstraints(strip_whitespace=True,
                                              pattern=r"^[a-z0-9_\-]{1,48}$")]

MAX_SYMBOLS_PER_REQUEST = 12
