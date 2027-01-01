"""Strategy definitions.

Every strategy is a function that takes the OHLCV frame plus keyword params and
returns a target-position Series in {-1, 0, +1}, aligned to the frame's index.

RULE: use only information available at that bar's close. The engine adds the
one-bar execution delay for you - do NOT shift signals yourself, or you will
double-count the delay and understate the strategy.

To port a Pine Script strategy, add a function here, decorate it with
@strategy("your_name", param=default, ...) and it appears in the Terminal's
strategy picker automatically. The mapping is nearly one-to-one:

    Pine                          ->  here
    ta.ema(close, 20)             ->  ind.ema(df["Close"], 20)
    ta.rsi(close, 14)             ->  ind.rsi(df["Close"], 14)
    ta.atr(14)                    ->  ind.atr(df["High"], df["Low"], df["Close"], 14)
    ta.crossover(a, b)            ->  ind.crossover(a, b)
    strategy.entry("L", long)     ->  set the target Series to +1 from here on
    strategy.close("L")           ->  set it back to 0
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import indicators as ind
from .errors import BacktestError

REGISTRY: dict[str, dict] = {}


def strategy(name: str, **default_params):
    def deco(fn):
        REGISTRY[name] = {"fn": fn, "params": default_params, "doc": (fn.__doc__ or "").strip()}
        return fn
    return deco


def risk_strategy(name: str, **default_params):
    """Register a strategy that sizes by risk instead of by a fixed slice.

    The function returns (Plan, Risk) from bt/riskengine.py rather than a
    target-position Series: per-bar entry flags plus the stop price each entry
    implies. Size, the scale-out and the trail are the engine's job.
    """
    def deco(fn):
        REGISTRY[name] = {"fn": fn, "params": default_params,
                          "doc": (fn.__doc__ or "").strip(), "engine": "risk"}
        return fn
    return deco


def _state_from_events(index, enter_long=None, exit_long=None,
                       enter_short=None, exit_short=None) -> pd.Series:
    """Turn discrete entry/exit events into a held position, the way Pine does:
    a position stays on until something closes it."""
    n = len(index)
    el = enter_long.to_numpy(bool) if enter_long is not None else np.zeros(n, bool)
    xl = exit_long.to_numpy(bool) if exit_long is not None else np.zeros(n, bool)
    es = enter_short.to_numpy(bool) if enter_short is not None else np.zeros(n, bool)
    xs = exit_short.to_numpy(bool) if exit_short is not None else np.zeros(n, bool)
    out = np.zeros(n, float)
    pos = 0
    for i in range(n):
        if pos == 1 and xl[i]:
            pos = 0
        elif pos == -1 and xs[i]:
            pos = 0
        if pos == 0:
            if el[i]:
                pos = 1
            elif es[i]:
                pos = -1
        elif pos == 1 and es[i]:
            pos = -1
        elif pos == -1 and el[i]:
            pos = 1
        out[i] = pos
    return pd.Series(out, index=index)


# --------------------------------------------------------------------------
# Reference strategies. Replace or add your own.
# --------------------------------------------------------------------------

@strategy("ema_cross", fast=20, slow=50)
def ema_cross(df, fast=20, slow=50):
    """Long when the fast EMA is above the slow EMA, short when below."""
    f, s = ind.ema(df["Close"], int(fast)), ind.ema(df["Close"], int(slow))
    return pd.Series(np.where(f > s, 1.0, np.where(f < s, -1.0, 0.0)), index=df.index).where(s.notna(), 0.0)


@strategy("sma_cross", fast=50, slow=200)
def sma_cross(df, fast=50, slow=200):
    """The golden cross. Long above, flat below."""
    f, s = ind.sma(df["Close"], int(fast)), ind.sma(df["Close"], int(slow))
    return pd.Series(np.where(f > s, 1.0, 0.0), index=df.index).where(s.notna(), 0.0)


@strategy("rsi", period=14, lower=30, upper=70)
def rsi_reversion(df, period=14, lower=30, upper=70):
    """Buy oversold, exit when RSI recovers past the upper band."""
    r = ind.rsi(df["Close"], int(period))
    return _state_from_events(df.index, enter_long=ind.crossover(r, float(lower)),
                              exit_long=ind.crossover(r, float(upper)))


@strategy("macd", fast=12, slow=26, signal=9)
def macd_strategy(df, fast=12, slow=26, signal=9):
    """Long on MACD line crossing above its signal line, flat on the cross down."""
    line, sig, _ = ind.macd(df["Close"], int(fast), int(slow), int(signal))
    return _state_from_events(df.index, enter_long=ind.crossover(line, sig),
                              exit_long=ind.crossunder(line, sig))


@strategy("supertrend", period=10, mult=3.0)
def supertrend_strategy(df, period=10, mult=3.0):
    """Follow the SuperTrend direction flip."""
    _, d = ind.supertrend(df["High"], df["Low"], df["Close"], int(period), float(mult))
    return d.replace(0.0, np.nan).ffill().fillna(0.0)


@strategy("donchian", entry=20, exit=10)
def donchian_breakout(df, entry=20, exit=10):
    """Turtle-style breakout: buy the N-bar high, exit on the M-bar low."""
    _, hi = ind.donchian(df["High"], df["Low"], int(entry))
    lo, _ = ind.donchian(df["High"], df["Low"], int(exit))
    return _state_from_events(
        df.index,
        enter_long=df["Close"] > hi.shift(1),
        exit_long=df["Close"] < lo.shift(1),
    )


@strategy("bbands", period=20, k=2.0)
def bbands_reversion(df, period=20, k=2.0):
    """Buy a close below the lower band, exit back at the middle band."""
    lo, mid, _ = ind.bbands(df["Close"], int(period), float(k))
    return _state_from_events(df.index, enter_long=ind.crossunder(df["Close"], lo),
                              exit_long=ind.crossover(df["Close"], mid))


TF_SECONDS = {
    "1m": 60, "2m": 120, "5m": 300, "15m": 900, "30m": 1800,
    "60m": 3600, "1h": 3600, "90m": 5400,
    "1d": 86_400, "5d": 432_000, "1wk": 604_800, "1mo": 2_592_000, "3mo": 7_776_000,
}


@strategy("ema_ribbon", len1=20, len2=50, len3=100, len4=200,
          min_strength=3, exit_strength=1, strict_below_min=30)
def ema_ribbon(df, len1=20, len2=50, len3=100, len4=200,
               min_strength=3, exit_strength=1, strict_below_min=30):
    """EMA 20/50/100/200 ribbon graded 0-4; demands the full stack below 30m."""
    e1 = ind.ema(df["Close"], int(len1))
    e2 = ind.ema(df["Close"], int(len2))
    e3 = ind.ema(df["Close"], int(len3))
    e4 = ind.ema(df["Close"], int(len4))
    c = df["Close"]

    # One point per alignment that has clicked into place.
    bull = ((c > e1).astype(int) + (e1 > e2).astype(int)
            + (e2 > e3).astype(int) + (e3 > e4).astype(int))
    bear = ((c < e1).astype(int) + (e1 < e2).astype(int)
            + (e2 < e3).astype(int) + (e3 < e4).astype(int))
    strength = (bull - bear).where(e4.notna(), 0).to_numpy()

    # Below the cutoff the ribbon must be perfectly stacked; above it, graded.
    interval = df.attrs.get("interval", "1d")
    tf_sec = TF_SECONDS.get(interval, 86_400)
    req = 4 if tf_sec < int(strict_below_min) * 60 else int(min_strength)
    exit_at = int(exit_strength)

    warm = int(max(len1, len2, len3, len4))
    n = len(df)
    long_sig = np.zeros(n, bool)
    short_sig = np.zeros(n, bool)
    ok = np.arange(n) > warm
    long_sig[ok] = strength[ok] >= req
    short_sig[ok] = strength[ok] <= -req

    # Entry needs a fresh trigger; the exit works off the live strength level.
    out = np.zeros(n, float)
    state = 0
    for i in range(1, n):
        ls, ss = long_sig[i], short_sig[i]
        fresh_l = ls and not long_sig[i - 1]
        fresh_s = ss and not short_sig[i - 1]
        if state == 0:
            if fresh_l:
                state = 1
            elif fresh_s:
                state = -1
        elif state == 1:
            if strength[i] <= exit_at:
                state = 0
            if fresh_s:
                state = -1
        else:
            if strength[i] >= -exit_at:
                state = 0
            if fresh_l:
                state = 1
        out[i] = state
    return pd.Series(out, index=df.index)


@strategy("buyhold")
def buy_and_hold(df):
    """Benchmark: in the market from the first bar to the last."""
    return pd.Series(1.0, index=df.index)


def get(name: str):
    if name not in REGISTRY:
        raise BacktestError(f"Unknown strategy {name!r}. Available: {', '.join(sorted(REGISTRY))}")
    return REGISTRY[name]


def resolve(name: str, overrides: dict | None = None) -> tuple[dict, dict]:
    """(registry entry, parameters with overrides applied)."""
    spec = get(name)
    params = dict(spec["params"])
    for k, v in (overrides or {}).items():
        if k not in params:
            raise BacktestError(f"{name} has no parameter {k!r}. Valid: {', '.join(params) or '(none)'}")
        params[k] = v
    return spec, params


def build(name: str, df: pd.DataFrame, overrides: dict | None = None) -> tuple[pd.Series, dict]:
    spec, params = resolve(name, overrides)
    sig = spec["fn"](df, **params)
    return sig.reindex(df.index).fillna(0.0), params


# ---------------------------------------------------------------------------
# Strategies that own their execution (risk sizing, scale-outs, per-leg exits)
# cannot be expressed as a {-1,0,+1} target series. They register an "engine"
# key and service.py hands the whole backtest to that module instead.
from . import swingpro as _swingpro          # noqa: E402

REGISTRY["swingpro_in"] = {
    "fn": None,
    "params": _swingpro.PARAMS,
    "doc": "Swing Pro IN - volume profile + order blocks + flow proxy, "
           "risk-sized, half off at 1.5R then Chandelier trail.",
    "engine": "swingpro",
    "costs": _swingpro.COSTS,
}


# ---------------------------------------------------------------------------
# The two worked examples that ship with the desktop tester's mystrategies.py.
# They live in the registry here rather than in a file on disk: there is no
# project root to import from inside a web service, and they are the templates
# both styles are explained by.
# ---------------------------------------------------------------------------

@strategy("ema_pullback", fast=21, slow=200, rsi_len=14, rsi_max=45, dip_within=10)
def ema_pullback(df, fast=21, slow=200, rsi_len=14, rsi_max=45, dip_within=10):
    """Buy the recovery from a pullback in an uptrend; exit back under the fast EMA."""
    close = df["Close"]
    ema_fast = ind.ema(close, int(fast))
    ema_slow = ind.ema(close, int(slow))
    rsi = ind.rsi(close, int(rsi_len))

    uptrend = close > ema_slow
    # The dip and the recovery are separate events - asking for both on the
    # same bar is close to a contradiction, and would give you zero trades.
    dipped = (rsi < float(rsi_max)).rolling(int(dip_within), min_periods=1).max().fillna(0).astype(bool)

    return _state_from_events(
        df.index,
        enter_long=uptrend & dipped & ind.crossover(close, ema_fast),
        exit_long=ind.crossunder(close, ema_fast),
    )


@risk_strategy(
    "atr_breakout",
    entry_len=55,          # breakout lookback
    trend_len=200,         # only trade above this EMA
    stop_lookback=10,      # the swing low the stop hides under
    stop_atr=1.0,          # ... plus this much ATR of room
    rr=2.0,                # take half off here, in R
    trail_atr=3.0,         # Chandelier distance for the runner
    trail_len=22,
    risk_pct=1.0,          # % of equity between entry and stop
    max_expo_pct=25.0,     # hard cap on position size
    max_hold=0,            # bars; 0 = no time stop
)
def atr_breakout(df, entry_len=55, trend_len=200, stop_lookback=10, stop_atr=1.0,
                 rr=2.0, trail_atr=3.0, trail_len=22, risk_pct=1.0,
                 max_expo_pct=25.0, max_hold=0):
    """Donchian breakout in an uptrend; stop under the swing low, half off at 2R."""
    from .riskengine import Plan, Risk

    close, high, low = df["Close"], df["High"], df["Low"]
    atr = ind.atr(high, low, close, 14)

    # The breakout level must exclude today, or the signal is trivially true.
    prior_high = high.rolling(int(entry_len), min_periods=int(entry_len)).max().shift(1)
    trend = ind.ema(close, int(trend_len))

    entry = (close > prior_high) & (close > trend)

    # Where the idea is wrong: under the recent swing low, with ATR of room.
    stop = low.rolling(int(stop_lookback), min_periods=1).min() - atr * float(stop_atr)

    # Chandelier trail for whatever is left after the partial comes off.
    trail = high.rolling(int(trail_len), min_periods=int(trail_len)).max() - atr * float(trail_atr)

    plan = Plan(
        long=entry.fillna(False).to_numpy(bool),
        stop_long=stop.to_numpy(float),
        trail_long=trail.to_numpy(float),
    )
    risk = Risk(
        risk_pct=float(risk_pct),
        max_expo_pct=float(max_expo_pct),
        rr1=float(rr),
        scale_out=0.5,
        max_hold=int(max_hold),
        breakeven=True,
        trail_after_t1=True,
    )
    return plan, risk
