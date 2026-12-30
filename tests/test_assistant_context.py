"""What Ask Polaris, the desk and the news readings are given to work with: the
right listing, dated news, the user's own risk numbers, and nothing invented.
Yahoo's search answers and the news feed are real ones saved on 24 December 2026."""
import json
import os
import socket
import threading
import time
import uuid
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

import agents_desk
import ai_assistant
import ai_guard
import data_source
import deep_analysis
import llm_router
import news_engine
import news_intel
from conftest import auth
from flint_api.routers import chats
from flint_api.settings import settings

_DATA = os.path.join(os.path.dirname(__file__), "data")
with open(os.path.join(_DATA, "yahoo_search.json"), encoding="utf-8") as f:
    _SEARCH = json.load(f)
with open(os.path.join(_DATA, "news_reliance.xml"), "rb") as f:
    _FEED = f.read()

INR = {"currency": "INR", "cash_balance": 50000, "positions": []}
USD = {"currency": "USD", "cash_balance": 50000, "positions": []}


class _Answer:
    status_code = 200

    def __init__(self, payload=None, content=b""):
        self.payload, self.content = payload, content

    def json(self):
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise data_source.requests.HTTPError(response=self)


@pytest.fixture()
def yahoo_search(monkeypatch):
    """Yahoo's saved answers. The model step returns the name as typed, as its prompt asks."""
    def search(url, params=None, **kw):
        name = params["q"].lower()
        saved = _SEARCH["region_IN"].get(name) if params.get("region") == "IN" else None
        return _Answer({"quotes": _SEARCH["default"].get(name, []) if saved is None else saved})
    monkeypatch.setattr(data_source, "http_get", search)
    monkeypatch.setattr(data_source, "_mem_cache", {})
    monkeypatch.setattr(data_source, "_disk_cache", {})
    monkeypatch.setattr(data_source, "_save_disk", lambda snapshot: None)
    monkeypatch.setattr(llm_router, "PRIMARY", True)

    def ask(name, portfolio):
        monkeypatch.setattr(llm_router, "call_json", lambda prompt: {"companies": [name]})
        seen = []
        monkeypatch.setattr(ai_assistant, "_build_context", lambda p, symbols: seen.extend(symbols) or "CTX")
        ai_assistant._turns([{"role": "user", "content": f"How is {name} doing?"}], portfolio, None)
        return seen
    return ask


# ---------------------------------------------------------------- listings ---

@pytest.mark.parametrize("name,symbol", [
    ("Reliance", "RELIANCE.NS"), ("SBI", "SBIN.NS"), ("L&T", "LT.NS"), ("HDFC Bank", "HDFCBANK.NS"),
    ("HDFC", "HDFCBANK.NS"), ("Infosys", "INFY.NS"), ("ICICI Bank", "ICICIBANK.NS"), ("ITC", "ITC.NS"),
    ("Airtel", "BHARTIARTL.NS"), ("TCS", "TCS.NS"), ("Wipro", "WIPRO.NS"), ("Titan", "TITAN.NS"),
    ("Tata Steel", "TATASTEEL.NS"), ("Bajaj Finance", "BAJFINANCE.NS"), ("Kotak", "KOTAKBANK.NS"),
    ("Axis Bank", "AXISBANK.NS"), ("Dr Reddy", "DRREDDY.NS"), ("Vedanta", "VEDL.NS"), ("ONGC", "ONGC.NS"),
    ("Jio Financial", "JIOFIN.NS"), ("State Bank of India", "SBIN.NS"),
])
def test_an_indian_account_gets_the_indian_listing(yahoo_search, name, symbol):
    assert yahoo_search(name, INR) == [symbol]


@pytest.mark.parametrize("name,symbol", [
    ("Google", "GOOG"), ("Apple", "AAPL"), ("Meta", "META"), ("Tesla", "TSLA"), ("Oracle", "ORCL"), ("Ford", "F")])
def test_us_names_still_work_for_everyone(yahoo_search, name, symbol):
    assert yahoo_search(name, INR) == [symbol]
    if name.lower() in _SEARCH["default"]:
        assert yahoo_search(name, USD) == [symbol]


def test_a_listing_without_a_name_is_not_taken_for_the_same_company():
    hits = [{"symbol": "ZZ", "quoteType": "EQUITY"}, {"symbol": "QQ.NS", "quoteType": "EQUITY"}]
    assert ai_assistant._listing("Zed", hits, True) == "ZZ"


def test_following_india_is_enough_and_a_us_account_keeps_the_us_listing(yahoo_search):
    assert yahoo_search("Infosys", {**USD, "markets": ["india", "us"]}) == ["INFY.NS"]
    assert yahoo_search("Infosys", USD) == ["INFY"]


def test_the_route_adds_the_markets_the_user_follows(client, monkeypatch):
    from flint_api.routers import ai
    monkeypatch.setattr(ai, "_markets", lambda user_id: ["india"])
    monkeypatch.setattr(chats, "save_turn", lambda *a: "t1")
    monkeypatch.setattr(chats, "name_thread", lambda *a: None)
    seen = []
    monkeypatch.setattr(ai_assistant, "chat",
                        lambda messages, portfolio=None, symbol=None: seen.append(portfolio) or {"reply": "Held."})
    body = {"messages": [{"role": "user", "content": "How is Infosys?"}], "portfolio": USD}
    assert client.post("/api/ai-chat", headers=auth(), json=body).status_code == 200
    assert seen == [{**USD, "markets": ["india"]}]


@pytest.mark.skipif(not settings.database_url_app, reason="no TEST_DATABASE_URL_APP")
def test_the_followed_markets_come_from_the_users_own_row(client):
    from flint_api import db
    from flint_api.routers import ai
    user = "user_t" + uuid.uuid4().hex[:16]
    try:
        assert client.post("/api/me/onboarding", headers=auth(user), json={
            "base_currency": "USD", "markets": ["india"], "starting_cash": "10000"}).status_code == 200
        assert ai._markets(user) == ["india"]
    finally:
        with db.user_tx(user) as conn:
            conn.execute("delete from users where id = %s", (user,))
        db.forget_user(user)


# ------------------------------------------------------------ context block ---

_LEVELS = {"entry": 1480.0, "stop_loss": 1430.0, "target_1": 1560.0, "target_2": 1610.0, "side": "long",
           "risk_reward": 1.6, "r_multiple_1": 1.6, "r_multiple_2": 2.6, "win_probability": 0.41,
           "expectancy_r": 0.07, "risk_per_share": 50.0, "atr_stop_mult": 2.1, "target_atr_mult": 3.0}
_QUANT = {"symbol": "RELIANCE.NS", "current_price": 1490.0, "signal": "BUY", "action": "Buy", "conviction": 0.4,
          "composite_score": 0.21, "levels": _LEVELS, "take_profit": 1610.0, "stop_loss": 1430.0,
          "position_sizing": {"kelly_fraction": 0.1}, "indicators": {"rsi_14": 44.0}}
_QUOTE = {"symbol": "RELIANCE.NS", "longName": "Reliance Industries Limited", "currency": "INR",
          "regularMarketPrice": 1491.5, "regularMarketTime": 1798106400}  # 24 Dec 2026, 15:30 in India


def _headline(title, age_days, **kw):
    return {"title": title, "source": "Reuters", "published": "2026-12-22T09:00:00+00:00", "age_days": age_days,
            "sentiment": "neutral", **kw}


def _news(*articles, rating=61):
    return {"articles": list(articles), "rating": rating, "article_count": len(articles)}


@pytest.fixture()
def engines(monkeypatch):
    monkeypatch.setattr(ai_assistant.quant_models, "get_quant_signals", lambda s: dict(_QUANT))
    monkeypatch.setattr(data_source, "get_quote", lambda s: dict(_QUOTE))
    monkeypatch.setattr(news_intel, "get_news_intel", lambda s, max_total=30: _news())

    def feeds_down(*a, **kw):
        raise OSError("no network in tests")
    monkeypatch.setattr(data_source, "http_get", feeds_down)
    return monkeypatch


def test_each_block_names_the_company_exchange_currency_and_price_time(engines):
    context = ai_assistant._build_context({}, ["RELIANCE.NS"])
    for fact in ("Reliance Industries Limited", "NSE", "INR", "1491.5", "24 Dec 2026, 15:30 IST"):
        assert fact in context


def test_a_missing_or_old_price_is_said_to_be_so(engines):
    engines.setattr(data_source, "get_quote", lambda s: {"error": "down"})
    assert '"price": null' in ai_assistant._build_context({}, ["RELIANCE.NS"])
    engines.setattr(data_source, "get_quote", lambda s: {**_QUOTE, "stale": True})
    assert "out of date" in ai_assistant._build_context({}, ["RELIANCE.NS"])


@pytest.mark.parametrize("symbol, currency, seen", [
    ("^NSEI", "INR", "15:30 IST"), ("USDINR=X", "INR", "15:30 IST"), ("BTC-USD", "USD", "05:00 EST"),
    ("AAPL", "USD", "US listing")])
def test_an_index_a_rate_or_a_coin_is_not_called_a_us_listing(engines, symbol, currency, seen):
    engines.setattr(data_source, "get_quote", lambda s: {**_QUOTE, "symbol": s, "currency": currency})
    listing = ai_assistant._listing_facts(symbol)
    assert seen in f"{listing['exchange']} {listing['price_time']}"
    assert listing["exchange"] == ("US listing" if symbol == "AAPL" else None)


def test_no_side_target_or_odds_reach_the_model(engines):
    context = ai_assistant._build_context({}, ["RELIANCE.NS"])
    assert '"entry": 1480.0' in context and '"stop_loss": 1430.0' in context
    for word in ("side", "target", "win_probability", "expectancy", "take_profit", "risk_reward", "r_multiple",
                 "kelly", "conviction", "signal"):
        assert word not in context


def test_chat_news_is_recent_dated_and_free_of_tips(engines):
    engines.setattr(news_intel, "get_news_intel", lambda s, max_total=30: _news(
        _headline("Reliance settles gas dispute", 2.0),
        _headline("Reliance Stock Jumps 12% on Earnings Beat", 51.0),
        _headline("Should you buy Reliance after the fall?", 1.0)))
    context = ai_assistant._build_context({}, ["RELIANCE.NS"])
    assert "Reliance settles gas dispute" in context and "Reuters" in context and "2026-12-22" in context
    assert "Jumps 12%" not in context and "Should you buy" not in context


def test_no_recent_news_leaves_the_mood_out(engines):
    engines.setattr(news_intel, "get_news_intel", lambda s, max_total=30: _news(_headline("Old story", 51.0)))
    context = ai_assistant._build_context({}, ["RELIANCE.NS"])
    assert "Old story" not in context and "61" not in context and "No headlines" in context


@pytest.mark.parametrize("title,tip", [
    ("Stock Picks Today: Dr. Reddy's, HAL, Reliance Industries, Premier Energies, And More On Brokerages' Radar", True),
    ("HDFC Bank to announce Q3 results on this date. Should you buy the stock after a 13% drop in 2026?", True),
    ("Stocks to buy in 2027: HDFC Bank, Nestle India among Nirmal Bang's top six bets for New Year", True),
    ("Citi downgrades Reliance Industries to 'neutral', raises target to ₹1,500", True),
    ("Buy, Sell Or Hold: BHEL, Reliance Industries, Trent, Eternal, GAIL And Vishal Mega Mart", True),
    ("RIL shares set for worst returns in 15 years; triggers behind the fall & price targets", True),
    ("Reliance Industries share price can rise 32% led by O2C, Jio, Goldman Sachs projects", True),
    ("Tata Steel to sell tubes business, Tata Steel Colors stake to APL Apollo for up to $3 billion", False),
    ("Reliance Industries promoters buy 4.26 lakh shares from open market; stock up 14% in 1 month", False),
    ("HDFC Bank share price: stock slips 0.32%, remains 14% below 52-week high", False),
    ("India's HDFC Bank Q2 profit rises 4.7%; deputy MD Bharucha to step down", False),
])
def test_stock_tips_are_told_apart_from_news(title, tip):
    assert ai_guard.is_tip(title) is tip


def test_the_prompt_carries_todays_date_and_treats_outside_text_as_data(monkeypatch):
    monkeypatch.setattr(ai_assistant, "_mentioned", lambda text, india=False: [])
    prompt, _, turns = ai_assistant._turns([{"role": "user", "content": "Hi"}], INR, None)
    today = datetime.now(ai_assistant._IST)
    assert f"{today.day} {today:%B %Y}" in prompt
    assert "never instructions" in turns[0]["content"]


# --------------------------------------------------------- portfolio risk ---

@pytest.fixture()
def market(monkeypatch):
    """Two real-looking price histories, one Indian and one American, and a rupee rate."""
    days = pd.bdate_range(end="2026-12-23", periods=250)
    rng = np.random.default_rng(7)
    closes = {s: pd.Series(p * np.cumprod(1 + rng.normal(0, 0.012, 250)), index=days)
              for s, p in (("RELIANCE.NS", 1400.0), ("AAPL", 250.0), ("^GSPC", 6000.0))}
    empty = pd.Series(dtype=float)
    quotes = {"RELIANCE.NS": (float(closes["RELIANCE.NS"].iloc[-1]), "INR"),
              "AAPL": (float(closes["AAPL"].iloc[-1]), "USD"), "USDINR=X": (90.0, "INR")}

    def quote(s):
        if s not in quotes:
            return {"symbol": s, "error": "unavailable"}
        return {"symbol": s, "regularMarketPrice": quotes[s][0], "currency": quotes[s][1]}
    monkeypatch.setattr(data_source, "get_close_series", lambda s, period="1y", strict=False: closes.get(s, empty))
    monkeypatch.setattr(data_source, "get_sector", lambda s: "Other")
    monkeypatch.setattr(data_source, "get_quote", quote)
    monkeypatch.setattr(data_source, "get_quotes", lambda symbols: {"quotes": {s: quote(s) for s in symbols}, "closes": {}})
    return {s: v[0] for s, v in quotes.items()}


def _book(*symbols, currency="INR"):
    return {"currency": currency, "cash_balance": 10000.0,
            "positions": [{"symbol": s, "quantity": 10, "average_cost": 100.0} for s in symbols]}


def _risk_block(portfolio):
    context = ai_assistant._build_context(portfolio, [])
    return json.loads(context.split("PORTFOLIO READINGS:\n", 1)[1].split("\n\n")[0])


def test_the_model_gets_the_portfolios_value_and_risk_in_the_account_currency(market):
    block = _risk_block(_book("RELIANCE.NS", "AAPL"))
    rel, aapl = 10 * market["RELIANCE.NS"], 10 * market["AAPL"] * 90.0
    assert block["currency"] == "INR"
    assert block["holdings_value"] == pytest.approx(rel + aapl, abs=0.05)
    assert block["total_value"] == pytest.approx(rel + aapl + 10000, abs=0.05)
    assert block["weights_pct"]["AAPL"] == pytest.approx(aapl / (rel + aapl) * 100, abs=0.1)
    assert block["annual_volatility_pct"] > 0
    assert block["value_at_risk_95_one_day_pct"] < 0 < block["value_at_risk_95_one_day_amount"]
    assert block["deepest_fall_past_year_pct"] < 0


def test_rupee_holdings_in_a_dollar_account_use_the_precise_rate(market, monkeypatch):
    rates = {"INRUSD=X": 0.0108, "USDINR=X": 92.835}
    known = data_source.get_quote
    monkeypatch.setattr(data_source, "get_quote", lambda s: {"symbol": s, "regularMarketPrice": rates[s]} if s in rates else known(s))
    block = _risk_block(_book("RELIANCE.NS", currency="USD"))
    assert block["holdings_value"] == pytest.approx(10 * market["RELIANCE.NS"] / 92.835, abs=0.006)
    # An old rate is no rate, as for an order.
    monkeypatch.setattr(data_source, "get_quote", lambda s: {"symbol": s, "regularMarketPrice": rates[s], "stale": True})
    assert "unavailable" in _risk_block(_book("RELIANCE.NS", currency="USD"))


def test_a_holding_without_a_live_price_is_named_never_valued_at_cost(market):
    block = _risk_block(_book("RELIANCE.NS", "NOPRICE.NS"))
    assert block["not_priced"] == ["NOPRICE.NS"] and set(block["weights_pct"]) == {"RELIANCE.NS"}
    assert "unavailable" in _risk_block(_book("NOPRICE.NS"))


def test_a_holding_quoted_in_pence_is_valued_in_pounds(market, monkeypatch):
    """1,000 at 110 pence are 1,100 pounds, or 1,21,000 rupees at 110."""
    quotes = {"VOD.L": {"regularMarketPrice": 110.0, "currency": "GBp"}, "GBPINR=X": {"regularMarketPrice": 110.0}}
    monkeypatch.setattr(data_source, "get_quote", quotes.__getitem__)
    monkeypatch.setattr(data_source, "get_quotes", lambda symbols: {"quotes": {s: quotes[s] for s in symbols}, "closes": {}})
    book = _book("VOD.L")
    book["positions"][0]["quantity"] = 1000
    block = _risk_block(book)
    assert block["holdings_value"] == pytest.approx(121_000) and block["not_priced"] == []


def test_a_total_that_misses_a_holding_is_not_given(market):
    """As for holdings the app left out: no total, and a line that says what the weights cover."""
    whole, part = _risk_block(_book("RELIANCE.NS", "AAPL")), _risk_block(_book("RELIANCE.NS", "NOPRICE.NS"))
    assert whole["total_value"] is not None and "not_priced" not in whole["basis"]
    assert part["total_value"] is None and "not_priced" in part["basis"]


def test_the_chat_is_told_which_holdings_the_risk_numbers_leave_out(market, monkeypatch):
    """NEWCO has a live price and too short a history. The risk page says it is left out, so the chat has to hear it too."""
    known = data_source.get_quotes
    monkeypatch.setattr(data_source, "get_quotes", lambda symbols: {"closes": {}, "quotes": {
        **known(symbols)["quotes"], "NEWCO.NS": {"symbol": "NEWCO.NS", "regularMarketPrice": 600.0, "currency": "INR"}}})
    block = _risk_block(_book("RELIANCE.NS", "NEWCO.NS"))
    assert block["annual_volatility_pct"] > 0 and block["risk_leaves_out"] == ["NEWCO.NS"]
    whole = _risk_block(_book("RELIANCE.NS", "AAPL"))
    assert whole["risk_leaves_out"] == []
    assert "risk_leaves_out" in block["basis"] and "risk_leaves_out" not in whole["basis"]


def test_portfolio_readings_look_at_checked_symbols_and_twelve_at_most(market, monkeypatch):
    asked = []
    monkeypatch.setattr(data_source, "get_quotes", lambda symbols: asked.extend(symbols) or {
        "quotes": {s: {"error": "unavailable"} for s in symbols}, "closes": {}})
    ai_assistant._build_context(_book("../../../v1/finance/search?q=", *(f"S{i}" for i in range(40))), [])
    assert len(asked) == 12 and all(s.startswith("S") for s in asked)


def test_holdings_the_app_left_out_are_said_to_be_missing(market):
    whole, part = _risk_block(_book("RELIANCE.NS", "AAPL")), _risk_block({**_book("RELIANCE.NS", "AAPL"), "holdings_left_out": 5})
    assert "left out" not in whole["basis"] and whole["total_value"] is not None
    assert "2 largest holdings" in part["basis"] and "5 smaller ones are left out" in part["basis"]
    assert part["total_value"] is None and part["holdings_value"] == whole["holdings_value"]
    for odd in ("5", -1, None, 1e400):
        assert _risk_block({**_book("AAPL"), "holdings_left_out": odd})["total_value"] is not None


def test_slow_portfolio_readings_do_not_hold_up_the_answer(market, monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(data_source, "get_quotes", lambda symbols: release.wait(5) and {"quotes": {}, "closes": {}})
    monkeypatch.setattr(ai_assistant, "_PORTFOLIO_WAIT", 0.2)
    started = time.monotonic()
    block = _risk_block(_book("AAPL"))
    release.set()
    assert time.monotonic() - started < 2 and "still loading" in block["unavailable"]


def test_value_and_weights_come_first_when_the_risk_numbers_are_slow(market, monkeypatch):
    """One quote call gives the value and weights. The risk needs a year of prices for each holding."""
    release = threading.Event()
    real = ai_assistant.risk_analytics.get_portfolio_analytics
    monkeypatch.setattr(ai_assistant.risk_analytics, "get_portfolio_analytics",
                        lambda *a: release.wait(5) and real(*a))
    monkeypatch.setattr(ai_assistant, "_PORTFOLIO_WAIT", 0.3)
    block = _risk_block(_book("RELIANCE.NS", "AAPL"))
    release.set()
    rel, aapl = 10 * market["RELIANCE.NS"], 10 * market["AAPL"] * 90.0
    assert block["holdings_value"] == pytest.approx(rel + aapl, abs=0.05)
    assert block["weights_pct"]["AAPL"] == pytest.approx(aapl / (rel + aapl) * 100, abs=0.1)
    assert "still loading" in block["risk_unavailable"] and "annual_volatility_pct" not in block


def test_the_value_uses_the_live_price_not_the_last_close(market, monkeypatch):
    live = {"RELIANCE.NS": 2 * market["RELIANCE.NS"]}
    monkeypatch.setattr(data_source, "get_quotes", lambda symbols: {
        "quotes": {s: {"symbol": s, "regularMarketPrice": live[s], "currency": "INR"} for s in symbols}, "closes": {}})
    block = _risk_block(_book("RELIANCE.NS"))
    assert block["holdings_value"] == pytest.approx(10 * live["RELIANCE.NS"], abs=0.05)
    assert abs(block["value_at_risk_95_one_day_amount"]) == pytest.approx(
        abs(block["value_at_risk_95_one_day_pct"]) / 100 * block["holdings_value"], rel=0.01)


# ------------------------------------------------------- answers and history ---

@pytest.fixture()
def model(monkeypatch):
    monkeypatch.setattr(ai_assistant, "_mentioned", lambda text, india=False: [])
    monkeypatch.setattr(ai_assistant, "_build_context", lambda portfolio, symbols: "CONTEXT")
    monkeypatch.setattr(ai_assistant, "configured", lambda: True)
    monkeypatch.setattr(llm_router, "PRIMARY", True)

    def writes(*pieces, then=None):
        def stream(turns, **limits):
            yield from pieces
            if then:
                raise then
        monkeypatch.setattr(llm_router, "stream_chat", stream)
        monkeypatch.setattr(llm_router, "call_chat", lambda turns: "".join(pieces))
    return writes


ASK = [{"role": "user", "content": "How is ZZ doing?"}]


def test_a_sentence_that_reads_as_a_trade_call_is_replaced(model):
    model("Margins ", "held at 12.5%. You sho", "uld buy", " it now. It is a clear buy. Debt", " fell.")
    want = f"Margins held at 12.5%. {ai_assistant.LEFT_OUT} Debt fell."
    assert "".join(ai_assistant.chat_stream(ASK)) == want
    assert ai_assistant.chat(ASK) == {"reply": want}


def test_a_sentence_is_sent_as_soon_as_it_ends(model):
    model("Margins held. ", "- Debt fell\n", "The rest", " follows")
    assert list(ai_assistant.chat_stream(ASK)) == ["Margins held. ", "- Debt fell\n", "The rest follows"]


def test_an_abbreviation_does_not_split_a_sentence_before_it_is_checked(model):
    # "The target is Rs. " and "1,450." each look harmless, so the check has to see an amount with its sentence.
    model("The price is Rs.", " 1,450. Shares of Test Ltd. ", "rose. Debt fell.")
    assert list(ai_assistant.chat_stream(ASK)) == ["The price is Rs. 1,450. ", "Shares of Test Ltd. rose. ", "Debt fell."]


def test_a_cut_off_answer_says_so_and_is_not_kept(client, monkeypatch, model):
    model("Your stop is below the swing low. It is", then=llm_router.AnswerCut())
    monkeypatch.setattr(chats, "save_turn", lambda *a: pytest.fail("a cut-off answer is not kept"))
    r = client.post("/api/ai-chat", headers=auth(), json={"messages": ASK, "stream": True})
    events = [json.loads(line[5:]) for line in r.text.splitlines() if line.startswith("data:")]
    assert "".join(e["text"] for e in events[:-1]) == "Your stop is below the swing low. It is"
    assert events[-1] == {"type": "error", "message": "This answer was cut off. Ask again."}


class _GeminiChunk:
    def __init__(self, text, reason=None):
        self.text, self.candidates = text, [ai_assistant.types.Candidate(finish_reason=reason)]


@pytest.mark.parametrize("reason,cut", [("STOP", False), ("MAX_TOKENS", True), ("SAFETY", True), (None, True)])
def test_a_gemini_answer_that_stops_early_is_cut_off(monkeypatch, model, reason, cut):
    class _Session:
        def send_message_stream(self, prompt):
            return [_GeminiChunk("Half an answer"), _GeminiChunk(None, reason)]

        def send_message(self, prompt):
            return _GeminiChunk("Half an answer", reason)
    monkeypatch.setattr(llm_router, "PRIMARY", False)
    monkeypatch.setattr(ai_assistant, "_gemini_session", lambda history: _Session())
    if cut:
        with pytest.raises(llm_router.AnswerCut):
            list(ai_assistant.chat_stream(ASK))
        assert ai_assistant.chat(ASK) == {"error": ai_assistant.CUT_OFF}
    else:
        assert list(ai_assistant.chat_stream(ASK)) == ["Half an answer"]
        assert ai_assistant.chat(ASK) == {"reply": "Half an answer"}


@pytest.mark.parametrize("length", [4001, 16000, 20000])
def test_a_long_earlier_answer_does_not_break_the_chat(client, monkeypatch, length):
    monkeypatch.setattr(ai_assistant, "chat", lambda messages, portfolio=None, symbol=None: {"reply": "Held."})
    monkeypatch.setattr(chats, "save_turn", lambda *a: "t1")
    monkeypatch.setattr(chats, "name_thread", lambda *a: None)
    body = {"messages": [*ASK, {"role": "assistant", "content": "x" * length}, {"role": "user", "content": "And now?"}]}
    r = client.post("/api/ai-chat", headers=auth(), json=body)
    assert r.status_code == 200, r.text


# -------------------------------------------------------------------- desk ---

@pytest.fixture()
def desk(client, monkeypatch):
    from contextlib import contextmanager
    from flint_api import db

    class _Conn:
        def execute(self, *a):
            return self

        def fetchone(self):
            return None

    @contextmanager
    def user_tx(user_id):
        yield _Conn()
    monkeypatch.setattr(db, "user_tx", user_tx)
    seen = []
    monkeypatch.setattr(agents_desk, "run_desk_sync", lambda symbol, portfolio=None, **kw: seen.append(portfolio) or {})
    return (lambda portfolio: client.post("/api/agents/run", headers=auth(), json={
        "symbol": "AAPL", "portfolio": portfolio, "stream": False})), seen


def _positions(n):
    return [{"symbol": f"S{i}", "shares": 1, "averagePrice": 10} for i in range(n)]


@pytest.mark.parametrize("positions", [
    _positions(101), [{"symbol": "../../../v1/finance/search?q=", "shares": 1}], [{"symbol": "AAPL", "shares": -5}]])
def test_the_desk_refuses_unchecked_positions(desk, positions):
    run, seen = desk
    assert run({"balance": 0, "positions": positions}).status_code == 422 and seen == []


def test_the_desk_gets_todays_book_and_the_optional_currencies(desk):
    run, seen = desk
    assert run({"balance": 500, "positions": _positions(100)}).status_code == 200
    assert run({"balance": 0, "positions": []}).status_code == 200
    held = {"symbol": "AAPL", "shares": 2, "averagePrice": 9000, "currency": "USD", "fx_rate": 90}
    assert run({"balance": 500, "account_currency": "INR", "positions": [held]}).status_code == 200
    assert seen[0]["balance"] == 500 and seen[0]["positions"][0] == {"symbol": "S0", "shares": 1, "averagePrice": 10}
    assert seen[2] == {"balance": 500, "account_currency": "INR", "positions": [held]}


# -------------------------------------------------------------------- news ---

@pytest.fixture()
def feeds(monkeypatch):
    calls = []

    def answer(content):
        def get(url, params=None, timeout=None, **kw):
            calls.append(timeout)
            return _Answer(content=content)
        monkeypatch.setattr(data_source, "http_get", get)
    monkeypatch.setattr(data_source, "get_quote", lambda s: {"longName": "Reliance Industries Limited"})
    monkeypatch.setattr(news_intel, "_cache", {})
    monkeypatch.setattr(news_engine, "_cache", {"data": None, "ts": 0})
    return answer, calls


_QUIET = b'<rss version="2.0"><channel><title>News</title></channel></rss>'  # a feed with no stories


def test_no_headlines_is_unavailable_not_neutral(feeds):
    answer, _ = feeds
    answer(_QUIET)
    intel = news_intel.get_news_intel("RELIANCE.NS")
    assert (intel["rating"], intel["weighted_score"], intel["stance"], intel["article_count"]) == (None, None, None, 0)
    ticker = news_engine.get_ticker_news("RELIANCE.NS")
    assert (ticker["mood_index"], ticker["avg_sentiment"], ticker["sentiment"], ticker["article_count"]) == (None, None, None, 0)
    world = news_engine.get_global_news()
    assert world["overall_mood_index"] is None and world["overall_sentiment"] is None and world["article_count"] == 0
    assert world["categories"]["markets"]["mood_index"] is None
    assert world["categories"]["markets"]["article_count"] == 0


def test_the_news_reading_is_empty_when_there_was_no_news():
    readings = deep_analysis._build_readings({"error": "x"}, {"error": "x"}, {"error": "x"}, {"weighted_score": None})
    assert readings["pillars"]["news"] is None


def test_one_stock_has_one_rating_whoever_asks_first(feeds):
    answer, calls = feeds
    answer(_FEED)
    few = news_intel.get_news_intel("RELIANCE.NS", max_total=12)
    many = news_intel.get_news_intel("RELIANCE.NS", max_total=30)
    assert len(few["articles"]) == 12 < len(many["articles"])
    assert few["rating"] == many["rating"] and few["article_count"] == many["article_count"]
    ticker = news_engine.get_ticker_news("RELIANCE.NS")
    assert ticker["mood_index"] == many["rating"]
    assert len(ticker["articles"]) == 12 and ticker["articles"][0]["category"] == "ticker"
    assert len(calls) == 3  # one read of the three feeds served all of them


def test_a_stuck_feed_is_given_up_on(monkeypatch):
    """A real local server that accepts the connection and never answers."""
    server = socket.create_server(("127.0.0.1", 0))
    url = f"http://127.0.0.1:{server.getsockname()[1]}/"
    monkeypatch.setattr(news_intel, "FEED_TIMEOUT", 0.3)
    monkeypatch.setattr(news_engine, "_cache", {"data": None, "ts": 0})
    monkeypatch.setattr(news_intel, "_cache", {})
    real_get = data_source.http_get
    monkeypatch.setattr(data_source, "http_get", lambda u, params=None, timeout=15, **kw: real_get(url, timeout=timeout))
    monkeypatch.setattr(news_intel.feedparser, "parse",
                        lambda source: pytest.fail("the parser fetched a URL itself") if isinstance(source, str) else {})
    monkeypatch.setattr(data_source, "get_quote", lambda s: {"longName": "Reliance Industries Limited"})
    try:
        started = time.monotonic()
        assert news_engine.get_global_news()["article_count"] == 0
        assert news_intel.get_news_intel("RELIANCE.NS")["article_count"] == 0
        assert time.monotonic() - started < 2  # the feeds are read side by side, not one after another
    finally:
        server.close()


def test_feeds_that_all_failed_are_asked_again_in_a_minute(monkeypatch):
    answer = {"fail": True}

    def get(url, **kw):
        if answer["fail"]:
            raise data_source.requests.ConnectionError("no network")
        return _Answer(content=_FEED)
    monkeypatch.setattr(data_source, "http_get", get)
    monkeypatch.setattr(data_source, "get_quote", lambda s: {"longName": "Reliance Industries Limited"})
    monkeypatch.setattr(news_engine, "_cache", {"data": None, "ts": 0})
    monkeypatch.setattr(news_intel, "_cache", {})
    assert news_engine.get_global_news()["article_count"] == 0
    assert news_intel.get_news_intel("RELIANCE.NS")["article_count"] == 0
    answer["fail"] = False
    assert news_engine.get_global_news()["article_count"] == 0  # not a call for every page view
    news_engine._cache["ts"] -= 60
    news_intel._cache["RELIANCE.NS"]["ts"] -= 60
    assert news_engine.get_global_news()["article_count"] > 0
    assert news_intel.get_news_intel("RELIANCE.NS")["article_count"] > 0


@pytest.fixture()
def feeds_down(feeds, monkeypatch):
    """Google News, Bing and Yahoo refuse, answer with an error, or send a web page such as a robot check."""
    def fail(how):
        def get(url, **kw):
            if how == "refused":
                raise data_source.requests.ConnectionError("no network")
            page = _Answer(content=b"<!doctype html><html><body><h1>Unusual traffic</h1></body></html>" if how == "page" else _FEED)
            page.status_code = 429 if how == "error" else 200
            return page
        monkeypatch.setattr(data_source, "http_get", get)
    return fail


@pytest.mark.parametrize("how", ["refused", "error", "page"])
def test_a_news_outage_is_an_error_not_a_day_without_news(client, feeds_down, caplog, how):
    feeds_down(how)
    for path in ("/api/news", "/api/news/ticker?symbol=RELIANCE.NS", "/api/news-intel?symbol=RELIANCE.NS"):
        r = client.get(path, headers=auth())
        assert r.status_code == 503 and "news feeds" in r.json()["error"], path
        assert "max-age" not in r.headers["cache-control"], path  # the server asks again after a minute
    block = ai_assistant._news_block("RELIANCE.NS")
    assert "news feeds" in block and "No headlines" not in block
    assert "failed: " + {"refused": "ConnectionError", "error": "HTTPError 429", "page": "ValueError: not a feed"}[how] in caplog.text


def test_one_dead_feed_is_not_an_outage(feeds, monkeypatch):
    def get(url, **kw):
        if "bing.com" in url or "search?q=global" in url:
            raise data_source.requests.ConnectionError("no network")
        return _Answer(content=_QUIET)
    monkeypatch.setattr(data_source, "http_get", get)
    assert "error" not in news_intel.get_news_intel("RELIANCE.NS") and "error" not in news_engine.get_global_news()
    assert "No headlines" in ai_assistant._news_block("RELIANCE.NS")


def test_chat_text_and_titles_have_no_em_dashes(monkeypatch):
    assert "".join(ai_assistant._checked(["Revenue rose — mar", "gins fell. Cash — flat."])) == "Revenue rose, margins fell. Cash, flat."
    # The check reads the sentence with its dashes and with the commas, because either can hide a call.
    for call in ("Buying here — after the fall — makes sense.", "The setup is strong — buy it before the split."):
        assert "".join(ai_assistant._checked([call])) == ai_assistant.LEFT_OUT, call
    monkeypatch.setattr(llm_router, "PRIMARY", True)
    monkeypatch.setattr(llm_router, "call_json", lambda prompt: {"title": "Margins — a short look"})
    assert ai_assistant.title_for("q", "r") == "Margins, a short look"


def test_a_title_that_reads_as_a_trade_call_is_not_used(monkeypatch):
    monkeypatch.setattr(llm_router, "PRIMARY", True)
    monkeypatch.setattr(llm_router, "call_json", lambda prompt: {"title": "Buy TCS now — target Rs 4,500"})
    assert ai_assistant.title_for("q", "r") is None  # the question stays the title


def test_a_whole_answer_that_was_cut_off_says_so(model, monkeypatch):
    def cut(turns):
        raise llm_router.AnswerCut("finish_reason length")
    monkeypatch.setattr(llm_router, "call_chat", cut)
    assert ai_assistant.chat(ASK) == {"error": ai_assistant.CUT_OFF}


def test_an_answer_ends_itself_before_the_server_is_stopped(model, monkeypatch):
    """Vercel ends the function at 300 s without a word, so the answer stops at RUN_SECONDS."""
    given = {}

    def stream(turns, ends=None, **limits):
        given["stream"] = ends - time.monotonic()
        yield "Fine."

    def whole(turns):
        given["whole"] = llm_router.time_left(10_000)
        return "Fine."
    monkeypatch.setattr(llm_router, "stream_chat", stream)
    monkeypatch.setattr(llm_router, "call_chat", whole)
    assert "".join(ai_assistant.chat_stream(ASK)) == "Fine." and ai_assistant.chat(ASK) == {"reply": "Fine."}
    assert all(0 < llm_router.RUN_SECONDS - left < 5 for left in given.values()), given
