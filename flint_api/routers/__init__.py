"""Route modules. Each exposes `router`; `register` mounts them all under /api."""
from fastapi import FastAPI

_MODULES: list[str] = ["market", "symbol", "news", "portfolio", "backtest", "ai",
                     "me", "ledger", "watchlists", "journal", "brokers", "alerts", "chats", "public"]


def register(app: FastAPI) -> None:
    import importlib.util
    for name in _MODULES:
        module = importlib.import_module(f"{__name__}.{name}")
        app.include_router(module.router, prefix="/api")
    # The paid part isn't in this project. It's mounted where its folder is, and nothing is
    # caught here, because a mistake in it has to stop the server like any other.
    if importlib.util.find_spec("paid"):
        app.include_router(importlib.import_module("paid.routes").router, prefix="/api")
