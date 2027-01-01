"""Backtest fills, warm-up, and verdicts, on bars whose right answer is worked out by hand.

No network and no database. The market data layer is the only thing stubbed.
"""
import re

import numpy as np
import pandas as pd
import pytest

from backtest import analysis as A
from backtest import data as D
from backtest import engine as E
from backtest import metrics as M
from backtest import riskengine as RE
from backtest import service


def _bars(rows, start="2024-01-01", volume=1_000_000.0):
    """rows: (open, high, low, close) per bar."""
    df = pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"],
                      index=pd.bdate_range(start, periods=len(rows)), dtype=float)
    df["Volume"] = volume
    df.attrs["interval"] = "1d"
    return df


def _free(**kw):
    return E.Config(commission_bps=0.0, slippage_bps=0.0, **kw)


def _run(rows, target, **cfg):
    df = _bars(rows)
    return E.run(df, pd.Series(target, index=df.index, dtype=float), _free(**cfg))


FLAT = (100, 100, 100, 100)


@pytest.fixture
def serve(monkeypatch):
    """Make the data layer return one hand-built frame for the tested symbol."""
    def _serve(df, symbol="TEST"):
        monkeypatch.setattr(D, "load", lambda sym, interval="1d", **kw: D.Bars(
            ticker=symbol, interval="1d", df=df, range_="max", range_clamped=False))
    return _serve


# ---------------------------------------------------------- trailing stop ---

def _random_bars(n=6000, ticks=300, seed=11):
    """Fair prices: no drift, 1.5% daily moves, each bar built from its own 300 ticks."""
    vol = 0.015 / np.sqrt(ticks)
    steps = np.random.default_rng(seed).normal(-vol ** 2 / 2, vol, (n, ticks))
    path = 100 * np.exp(np.cumsum(steps.ravel())).reshape(n, ticks)
    o = np.concatenate([[100.0], path[:-1, -1]])
    return _bars(np.column_stack([o, np.maximum(o, path.max(1)), np.minimum(o, path.min(1)), path[:, -1]]))


@pytest.mark.parametrize("trail", [0.5, 2.0])
@pytest.mark.parametrize("side", [1, -1])
def test_trailing_stop_makes_nothing_on_random_prices(trail, side):
    # A fair price times any stop rule is still a fair bet, so the average trade
    # is worth 0. About 1,200 trades with a spread near 2% put the sampling
    # error near 0.06%, so 0.2% is over three errors wide.
    df = _random_bars()
    on = np.where(np.arange(len(df)) % 5 < 4, side, 0)     # four bars in, one bar out
    result = E.run(df, pd.Series(on, index=df.index, dtype=float),
                   _free(trailing_stop_pct=trail, allow_short=True))
    average = result.trades_df["ret_pct"].mean()
    assert len(result.trades) > 1000
    assert abs(average) < 0.2, f"average trade {average:.3f}% on prices with no edge"


def test_trailing_stop_ignores_the_high_of_the_bar_it_is_tested_on():
    # In at 100 with a 10% trail, so the stop is 90 for the whole entry bar.
    # That bar runs to 120 and dips to 105. The dip may have come first, so the
    # trade lives. The stop is then 108, and the next bar's low of 107 fills it.
    result = _run([FLAT, (100, 120, 105, 118), (115, 116, 107, 110), (110, 110, 110, 110)],
                  [1, 1, 1, 1], trailing_stop_pct=10.0)
    trade = result.trades[0]
    assert (trade.exit_reason, trade.bars_held) == ("stop", 1)
    assert trade.exit_price == pytest.approx(108.0)


def test_short_trailing_stop_ignores_the_low_of_the_bar_it_is_tested_on():
    # Short at 100 with a 10% trail, so the stop is 110. The bar falls to 80 and
    # bounces to 95. Only then does the stop move to 88, hit by the next high of 89.
    result = _run([FLAT, (100, 100, 80, 85), (85, 89, 84, 88), (88, 88, 88, 88)],
                  [-1, -1, -1, -1], trailing_stop_pct=10.0, allow_short=True)
    trade = result.trades[0]
    assert (trade.exit_reason, trade.bars_held) == ("stop", 1)
    assert trade.exit_price == pytest.approx(88.0)


# ------------------------------------------------------------------- gaps ---

@pytest.mark.parametrize("side, bar, cfg, reason, price", [
    # long from 100, stop at 95, next open 80: the first price you can get is 80
    (1, (80, 82, 78, 81), {"stop_loss_pct": 5.0}, "stop", 80.0),
    # short from 100, stop at 105, next open 120
    (-1, (120, 122, 118, 121), {"stop_loss_pct": 5.0}, "stop", 120.0),
    # long from 100, target 110, next open 118: a resting sell gets the better open
    (1, (118, 120, 117, 119), {"take_profit_pct": 10.0}, "target", 118.0),
    # short from 100, target 90, next open 82
    (-1, (82, 83, 80, 81), {"take_profit_pct": 10.0}, "target", 82.0),
])
def test_a_gap_fills_at_the_open(side, bar, cfg, reason, price):
    result = _run([FLAT, FLAT, bar, bar], [side] * 4, allow_short=True, **cfg)
    trade = result.trades[0]
    assert trade.exit_reason == reason
    assert trade.exit_price == pytest.approx(price)
    assert trade.ret_pct == pytest.approx((price - 100.0) * side)


# --------------------------------------------------------- after a stop ---

def test_a_stopped_trade_is_not_bought_back_while_the_signal_is_unchanged():
    # In at 100, stopped at 95, and the price never leaves 94 after that.
    # The loss is 5% once. Buying back at 94 would add more trades.
    result = _run([FLAT, FLAT, (99, 99, 94, 94)] + [(94, 94, 94, 94)] * 5, [1] * 8,
                  stop_loss_pct=5.0)
    assert [t.exit_reason for t in result.trades] == ["stop"]
    assert result.equity.iloc[-1] == pytest.approx(95_000.0)


def test_a_new_signal_trades_again_after_a_target():
    # In at 100 and out at the 110 target on bar 2. The signal drops at bar 3's
    # close and returns at bar 4's close, so the next buy is at bar 5's open.
    result = _run([FLAT, FLAT, (100, 111, 100, 110)] + [(110, 110, 110, 110)] * 4,
                  [1, 1, 1, 0, 1, 1, 1], take_profit_pct=10.0)
    assert [t.exit_reason for t in result.trades] == ["target", "end-of-data"]
    assert result.trades[1].entry_time == result.bars.index[5]


def test_a_flip_to_short_after_a_stop_is_a_new_signal():
    # Stopped out of the long on bar 2. The signal at that close is short, so
    # the short opens at bar 3's open.
    result = _run([FLAT, FLAT, (99, 99, 94, 94), (94, 94, 94, 94), (94, 94, 94, 94)],
                  [1, 1, -1, -1, -1], stop_loss_pct=5.0, allow_short=True)
    assert [(t.direction, t.exit_reason) for t in result.trades] == [(1, "stop"), (-1, "end-of-data")]
    assert result.trades[1].entry_time == result.bars.index[3]


# --------------------------------------------------------------- ATR stop ---

def test_atr_stop_uses_only_the_range_known_at_the_open():
    # Every earlier bar spans 99 to 101, so ATR is 2.00 when bar 4 opens at 100
    # and a 1x stop is 98. Bar 4 then swings from 90 to 110. Its own range of 20
    # would put the stop at 100 - (2*2 + 20)/3 = 92.
    calm = (100, 101, 99, 100)
    result = _run([calm] * 4 + [(100, 110, 90, 100), calm], [0, 0, 0, 1, 1, 1],
                  atr_stop_mult=1.0, atr_period=3)
    assert result.trades[0].exit_price == pytest.approx(98.0)


# ------------------------------------------------- entries at the next open ---

def test_risk_engine_buys_at_the_open_after_the_signal():
    # Signal at bar 1's close of 100 with the stop at 90. Bar 2 opens at 102, so
    # that is the price paid. Risk per share is 12, and 1% of 100,000 is 1,000,
    # so 83 shares. The 1.5R target is 102 + 18 = 120, hit on bar 3 for half (42).
    df = _bars([FLAT, FLAT, (102, 103, 101, 102), (110, 121, 109, 115), (115, 116, 114, 115)])
    plan = RE.Plan(long=np.array([0, 1, 0, 0, 0], bool), stop_long=np.full(5, 90.0))
    result = RE.simulate(df, plan, RE.Risk(), _free())
    first, rest = result.trades
    assert first.entry_time == df.index[2]
    assert (first.entry_price, first.shares + rest.shares) == (102.0, 83.0)
    assert (first.exit_reason, first.exit_price, first.shares) == ("L1:target", 120.0, 42.0)


def test_risk_engine_uses_the_stop_known_at_the_signal():
    # The strategy's stop is 90 at the signal's close and 97 a bar later. Buying at
    # bar 1's open can only use the 90, so a dip to 95 on that bar doesn't sell.
    df = _bars([FLAT, (100, 100, 95, 100), FLAT, FLAT])
    plan = RE.Plan(long=np.array([1, 0, 0, 0], bool), stop_long=np.array([90.0, 97.0, 97.0, 97.0]))
    result = RE.simulate(df, plan, RE.Risk(rr1=0), _free())
    assert [(t.exit_reason, t.shares) for t in result.trades] == [("L2:end-of-data", 100.0)]


def test_risk_engine_stop_is_live_on_the_entry_bar():
    # Bought at bar 1's open of 100 with the stop at 90. The same bar trades down
    # to 85 after the open, so the stop fills at 90.
    df = _bars([FLAT, (100, 100, 85, 88), (88, 88, 88, 88)])
    plan = RE.Plan(long=np.array([1, 0, 0], bool), stop_long=np.full(3, 90.0))
    result = RE.simulate(df, plan, RE.Risk(rr1=0), _free())
    assert [(t.exit_reason, t.exit_price, t.bars_held) for t in result.trades] == [("L2:stop", 90.0, 0)]


def test_risk_engine_skips_an_entry_that_opens_below_its_stop():
    df = _bars([FLAT, (88, 89, 87, 88), (88, 88, 88, 88)])
    plan = RE.Plan(long=np.array([1, 0, 0], bool), stop_long=np.full(3, 90.0))
    assert RE.simulate(df, plan, RE.Risk(), _free()).trades == []


# ----------------------------------------------------------------- warm-up ---

def _rising(n):
    """Up 0.1% a bar, so the fast average is above the slow one as soon as both exist."""
    c = 100 * 1.001 ** np.arange(n)
    return _bars(np.column_stack([c, c * 1.002, c * 0.998, c]), start="2015-01-01")


def test_hold_out_starts_with_its_averages_already_warm(serve):
    # 1,000 bars, the last 300 held back. The 200-day average exists from bar 199,
    # so the strategy is long all through the hold-out. It buys at the second bar's
    # open and is sold at the last close, which leaves 298 of 300 bars in the market.
    serve(_rising(1000))
    out = service.run({"symbol": "TEST", "strategy": "sma_cross", "benchmark": "none", "oos_frac": 0.3})
    held = out["oos"]["out_of_sample"]["summary"]
    assert held["bars"] == 300
    assert held["n_trades"] == 1
    assert held["exposure"] == pytest.approx(298 / 300)


def test_hold_out_warms_up_the_risk_engine_too(serve):
    # With no wicks, every close beats the last 55 highs, so every bar signals and
    # the hold-out's first buy is at its second bar's open.
    df = _rising(1000)
    df["High"] = df["Low"] = df["Open"] = df["Close"]
    serve(df)
    out = service.run({"symbol": "TEST", "strategy": "atr_breakout", "benchmark": "none", "oos_frac": 0.3})
    held = out["oos"]["out_of_sample"]["summary"]
    assert held["exposure"] == pytest.approx(298 / 300)


def test_hold_out_atr_stop_works_from_its_first_trade(serve):
    # Bars span 99 to 101, so ATR is 2 and a 2x stop is 96. Bar 205 falls to 90.
    # ATR needs 14 bars, so a cold start would hold the trade with no stop at all.
    rows = [(100, 101, 99, 100)] * 300
    rows[205] = (100, 101, 90, 100)
    serve(_bars(rows))
    out = service.run({"symbol": "TEST", "strategy": "buyhold", "benchmark": "none", "oos_frac": 1 / 3,
                       "atr_stop_mult": 2.0, "commission_bps": 0, "slippage_bps": 0})
    held = out["oos"]["out_of_sample"]["summary"]
    assert held["exit_mix"] == {"stop": 1}
    assert held["total_return"] == pytest.approx(-0.04)


def test_walk_forward_folds_trade_a_slow_strategy(serve):
    # 1,250 bars in 5 folds of 170. The 200-day average can't exist inside 170
    # bars, but it can with the bars before them, so every fold is long and wins.
    serve(_rising(1250))
    events = list(service.walk_forward({"symbol": "TEST", "strategy": "sma_cross", "grid": "fast=50", "folds": 5}))
    done = events[-1]
    assert [f["out_of_sample"]["trades"] for f in done["folds"]] == [1] * 5
    assert all(f["out_of_sample"]["cagr"] > 0 for f in done["folds"])
    assert done["verdict"]["level"] == "good"


def test_walk_forward_with_no_trades_does_not_call_it_a_loss(serve):
    serve(_bars([FLAT] * 1250, start="2015-01-01"))
    last = list(service.walk_forward({"symbol": "TEST", "strategy": "ema_cross", "grid": "fast=10:20:10", "folds": 5}))[-1]
    assert last["type"] == "error" and "nothing to test" in last["message"] and "lost" not in last["message"]


def _walk(**req):
    """The last event of a walk-forward of a slow strategy: it needs a 200-day average."""
    return list(service.walk_forward({"symbol": "TEST", "strategy": "sma_cross", "grid": "fast=10:50:10",
                                      "folds": 5, **req}))[-1]


def test_walk_forward_training_is_as_warm_as_the_test_after_it(serve):
    # The price grows at one pace, so every window earns the same. With a cold start
    # the training windows sat out half their bars, and the folds "earned 206%" of them.
    serve(_rising(1250))
    done = _walk()
    assert 0.8 < done["efficiency"] < 1.25, done["verdict"]


def test_a_fold_with_nothing_to_fit_on_is_left_out_and_counted(serve):
    # 500 bars in folds of 158 training and 68 test bars. The first has no 200-day average yet.
    serve(_rising(500))
    done = _walk()
    assert [f["fold"] for f in done["folds"]] == [2, 3, 4, 5]
    assert all(f["in_sample"]["trades"] for f in done["folds"])
    assert "1 of 5 folds" in done["verdict"]["text"] and "training" in done["verdict"]["text"]


def test_a_setting_that_never_traded_is_not_the_best_one(serve, monkeypatch):
    """Its Sharpe of 0 beats every setting that lost money."""
    serve(_rising(1250))
    real = service._sweep_row
    monkeypatch.setattr(service, "_sweep_row", lambda bars, strategy, base, combo, *a, **kw: {
        **real(bars, strategy, base, combo, *a, **kw),
        "sharpe": 0.0 if combo["fast"] == 10 else -combo["fast"] / 100, "trades": int(combo["fast"] != 10)})
    assert [f["params"]["fast"] for f in _walk()["folds"]] == [20] * 5


def test_walk_forward_trades_the_best_training_setting(serve, monkeypatch):
    serve(_rising(1250))
    real = service._sweep_row
    monkeypatch.setattr(service, "_sweep_row", lambda bars, strategy, base, combo, *a, **kw: {
        **real(bars, strategy, base, combo, *a, **kw), "sharpe": float(combo["fast"] == 30)})
    assert [f["params"]["fast"] for f in _walk()["folds"]] == [30] * 5


def test_walk_forward_scores_only_the_bars_after_training(serve):
    serve(_rising(1250))
    done = _walk()
    assert done["stitched_equity"]["points"][0]["t"] == done["folds"][0]["out_of_sample"]["start"]


# ---------------------------------------------------------------- verdicts ---

def _oos(before, after, trades=(20, 10)):
    return A.oos_verdict({"cagr": before, "n_trades": trades[0]}, {"cagr": after, "n_trades": trades[1]})


def _sweep(sharpes, cagrs=None, trades=None):
    return A.sweep_verdict([
        {"sharpe": s, "cagr": (cagrs or sharpes)[i], "trades": (trades or [9] * len(sharpes))[i]}
        for i, s in enumerate(sharpes)])


VERDICTS = [
    # hold-out: yearly return before, then held back
    (lambda: _oos(0.12, 0.10), "good", "The edge holds up"),
    (lambda: _oos(0.12, 0.02), "warn", "well under half"),
    (lambda: _oos(0.12, -0.05), "bad", "lost money on the held-back bars"),
    (lambda: _oos(-0.12, 0.01), "warn", "didn't make money on the earlier bars"),
    (lambda: _oos(-0.12, -0.05), "warn", "didn't make money on either part"),
    (lambda: _oos(0.12, 0.0, (20, 0)), "warn", "no trades on the held-back bars"),
    (lambda: _oos(0.0, 0.10, (0, 10)), "warn", "no trades on the earlier bars"),
    (lambda: _oos(0.0, 0.0, (0, 0)), "warn", "no trades at all"),
    # sweep: one Sharpe per combination
    (lambda: _sweep([-0.2, -0.3, -0.25]), "bad", "No combination"),
    (lambda: _sweep([0.9, -0.1, -0.2]), "bad", "At least half"),
    (lambda: _sweep([2.0, 0.3, 0.2]), "bad", "far above the typical one"),
    (lambda: _sweep([1.0, 0.9, 0.8]), "good", "similar across"),
    # a Sharpe can be above zero while the money still shrinks, when swings are large
    (lambda: _sweep([0.10, 0.09, 0.08], cagrs=[-0.02, -0.03, -0.04]), "bad", "lost money"),
    (lambda: _sweep([1.0]), "warn", "Only one combination"),
    (lambda: _sweep([0.0, 0.0], trades=[0, 0]), "warn", "No combination made a trade"),
    # the two idle combinations say nothing about the three that traded
    (lambda: _sweep([1.0, 0.9, 0.8, 0.0, 0.0, 0.0], trades=[9, 9, 9, 0, 0, 0]), "good", "similar across"),
    # walk-forward: efficiency, winning folds, folds, folds that traded
    (lambda: A.walk_forward_verdict(-0.5, 0, 5, 5), "bad", "No fold made money"),
    (lambda: A.walk_forward_verdict(-0.5, 4, 5, 5), "bad", "4 of 5 folds made money, but the others lost at least as much"),
    (lambda: A.walk_forward_verdict(None, 4, 5, 5), "warn", "training windows didn't make money"),
    (lambda: A.walk_forward_verdict(None, 0, 5, 5), "bad", "No fold made money"),
    (lambda: A.walk_forward_verdict(0.2, 3, 5, 5), "warn", "20%"),
    (lambda: A.walk_forward_verdict(0.9, 1, 5, 5), "warn", "Only 1 of 5 folds made money"),
    (lambda: A.walk_forward_verdict(0.9, 4, 5, 5), "good", "4 of 5 folds"),
    (lambda: A.walk_forward_verdict(0.9, 3, 5, 3), "good", "2 of 5 folds made no trades"),
    (lambda: A.walk_forward_verdict(None, 0, 5, 0), "warn", "No fold made a trade"),
    (lambda: A.walk_forward_verdict(0.9, 3, 4, 4, 1), "good", "1 of 5 folds was left out"),
    (lambda: A.walk_forward_verdict(0.9, 3, 3, 3, 2), "good", "2 of 5 folds were left out"),
]


@pytest.mark.parametrize("verdict, level, says", VERDICTS)
def test_the_verdict_sentence_agrees_with_the_numbers(verdict, level, says):
    verdict = verdict()
    assert says in verdict["text"]
    assert verdict["level"] == level
    # The house style for text a person reads. It explains, and never says how much to buy.
    assert not re.search(r"[—:;!]|please|accordingly", verdict["text"], re.I)


REFUSALS = [
    (lambda: A.parse_grid("fast=1:9999:1"), "9,999 values"),
    (lambda: A.combinations({"a": range(100), "b": range(100)}), "10,000 combinations"),
    (lambda: list(service.walk_forward({"symbol": "TEST", "strategy": "ema_cross", "folds": 5, "range": "2y",
                                        "grid": "fast=5:44:1,slow=50:89:1"})), "8,005 backtests"),
    (lambda: A.walk_forward_windows(100, 5, 0.7), "30 training and 13 test bars"),
    (lambda: D.load("NOPE.NS", "1d", range_="1y"), "NOPE.NS"),
    # The loader can't tell an outage from a wrong symbol, so the sentence has to fit both.
    (lambda: D.load("NOPE.NS", "1d", range_="1y"), "or try again in a minute"),
    (lambda: D.load("NEW.NS", "1d", range_="1y"), "only 5 bars"),
]


@pytest.mark.parametrize("ask, says", REFUSALS)
def test_a_refusal_says_why_in_plain_sentences(monkeypatch, ask, says):
    day = {"o": 1, "h": 1, "l": 1, "c": 1, "v": 1}
    monkeypatch.setattr(D.data_source, "get_ohlc", lambda symbol, **kw: [
        {"t": t.isoformat(), **day} for t in pd.bdate_range("2024-01-01", periods={"NOPE.NS": 0, "NEW.NS": 5}.get(symbol, 400))])
    with pytest.raises((A.BacktestError, D.InsufficientData)) as refused:
        ask()
    assert says in str(refused.value)
    assert not re.search(r"[—:;!]|please", str(refused.value), re.I), refused.value


def test_too_few_trades_to_shuffle_is_said_plainly():
    note = A.monte_carlo(_run([FLAT] * 40, [0] * 40), {})["note"]
    assert "fewer than 10 trades" in note.lower() and not re.search(r"[—;!]|please", note, re.I)


# -------------------------------------------------------------- strategies ---

def _swing_market(n=1200):
    """An uptrend with ordinary noise, wicks, and volume bursts, so swing rules find dips to buy."""
    rng = np.random.default_rng(0)
    c = 500 * np.exp(0.0007 * np.arange(n) + np.cumsum(rng.normal(0, 0.012, n)))
    o = np.concatenate([[c[0]], c[:-1]]) * np.exp(rng.normal(0, 0.002, n))
    wick = 1 + np.abs(rng.normal(0, 0.006, (2, n)))
    return _bars(np.column_stack([o, np.maximum(o, c) * wick[0], np.minimum(o, c) / wick[1], c]),
                 start="2018-01-01", volume=rng.lognormal(16, 0.6, n))


def test_every_listed_strategy_can_trade(monkeypatch):
    # A picker entry that can never trade reads as "no trades worth taking".
    # The index climbs more slowly than the stock, and its fear gauge sits at 15.
    market = _swing_market()
    c = 5000 * 1.0002 ** np.arange(len(market))
    frames = {"TEST": market, "^GSPC": _bars(np.column_stack([c, c, c, c]), start="2018-01-01"),
              "^VIX": _bars([(15, 15, 15, 15)] * len(market), start="2018-01-01")}

    def load(sym, interval="1d", **kw):
        if interval != "1d":
            raise D.InsufficientData("no hourly bars")
        return D.Bars(ticker=sym, interval="1d", df=frames[sym], range_="max", range_clamped=False)

    monkeypatch.setattr(D, "load", load)
    idle = []
    for spec in service.list_strategies():
        out = service.run({"symbol": "TEST", "strategy": spec["name"], "benchmark": "none"})
        if out["summary"]["n_trades"] == 0:
            idle.append(spec["name"])
    assert idle == []


@pytest.mark.parametrize("symbol, wants", [
    ("AAPL", {"^GSPC", "^VIX"}), ("RELIANCE.NS", {"^NSEI", "^INDIAVIX"}), ("^NSEBANK", {"^NSEI", "^INDIAVIX"})])
def test_swingpro_compares_a_stock_with_its_own_market(monkeypatch, symbol, wants):
    df, asked = _swing_market(300), set()

    def load(sym, interval="1d", **kw):
        asked.add(sym)
        return D.Bars(ticker=sym, interval="1d", df=df, range_="max", range_clamped=False)

    monkeypatch.setattr(D, "load", load)
    out = service.run({"symbol": symbol, "strategy": "swingpro_in", "benchmark": "none"})
    assert asked - {symbol} == wants
    assert out["params"]["benchmark"] in wants
    # A choice the user typed still wins.
    out = service.run({"symbol": symbol, "strategy": "swingpro_in", "benchmark": "none", "params": {"market": "in"}})
    assert out["params"]["benchmark"] == "^NSEI"


@pytest.mark.parametrize("symbol, index", [
    ("RELIANCE.NS", "^NSEI"), ("TCS.BO", "^NSEI"), ("^NSEBANK", "^NSEI"), ("^CNXIT", "^NSEI"), ("AAPL", "^GSPC")])
def test_every_check_agrees_on_a_symbols_own_market(symbol, index):
    assert service.default_benchmark(symbol) == index


# ------------------------------------------------------------ bar dates ---

def _serve_records(monkeypatch, stamps, price):
    """Bars as data_source gives them, each stamped with the exchange's own offset."""
    monkeypatch.setattr(D.data_source, "get_ohlc", lambda symbol, **kw: [
        {"t": t, **dict.fromkeys("ohlc", price(i)), "v": 1.0} for i, t in enumerate(stamps)])


def test_a_month_of_an_indian_share_is_not_dated_the_month_before(monkeypatch):
    # Yahoo stamps it at midnight in Mumbai, which is still the last day of the old month in UTC.
    # The price doubles in March 2023.
    _serve_records(monkeypatch, [f"{2022 + m // 12}-{m % 12 + 1:02d}-01T00:00:00+05:30" for m in range(48)],
                   lambda m: 100.0 if m < 14 else 200.0)
    out = service.run({"symbol": "RELIANCE.NS", "strategy": "buyhold", "interval": "1mo", "benchmark": "none",
                       "start": "2023-01-01", "end": "2025-12-31"})
    assert out["bars"] == 36
    assert [(row["year"], m) for row in out["monthly"] for m, v in row["months"].items() if v and v > 0.5] == [(2023, "Mar")]


def test_intraday_bars_stay_in_utc(monkeypatch):
    """The web app reads them as UTC, and two markets' hours only line up there."""
    day = pd.date_range("2026-12-23T09:15:00+05:30", periods=40, freq="15min")
    _serve_records(monkeypatch, [t.isoformat() for t in day], lambda i: 100.0)
    assert D.load("RELIANCE.NS", "15m", range_="1mo").df.index[0] == pd.Timestamp("2026-12-23 03:45")


# ------------------------------------------------------------ buy and hold ---

def test_buy_and_hold_pays_for_one_round_trip_like_the_strategy_does():
    # The price never moves, so costs are all there is to lose. A side is 3 bps of
    # commission and 2 of slippage, and a round trip is two sides, so 0.1%.
    df = _bars([FLAT] * 40)
    stats = M.compute(E.run(df, pd.Series(0.0, index=df.index), E.Config(commission_bps=3.0, slippage_bps=2.0)))
    assert stats["bh_total"] == pytest.approx(-0.001)
    assert stats["bh_cagr"] < 0
    assert stats["alpha_cagr"] == pytest.approx(-stats["bh_cagr"])


# --------------------------------------------------------- monthly returns ---

def test_monthly_returns_include_the_first_month():
    # 100 at the start, 110 at the end of January, 121 at the end of February.
    # January is +10%, February is +10%, and the year so far is +21%.
    equity = pd.Series([100.0, 110.0, 115.0, 121.0],
                       index=pd.to_datetime(["2024-01-02", "2024-01-31", "2024-02-15", "2024-02-29"]))
    row = M.monthly_table(equity).loc[2024]
    assert row["Jan"] == pytest.approx(0.10)
    assert row["Feb"] == pytest.approx(0.10)
    assert row["Year"] == pytest.approx(0.21)
    assert M.periodic_returns(equity, "YE").tolist() == pytest.approx([0.21])
