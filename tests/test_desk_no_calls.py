"""The research desk explains and never advises (product decision 2026-10-19).
No model is called: _call_json is replaced with a fake that answers each
prompt, including with injected verdict fields the desk must drop."""
import json

import pytest

import agents_desk

_FUND = {"health": {"score": 70, "grade": "B"}, "valuation": {"premium_to_own_history_pct": 10},
         "trends": {"revenue_cagr": 0.12}, "years": []}
_TECH = {"phase": "markup", "volume_read": "confirming", "price": 100.0}
_QUANT = {"current_price": 100.0, "composite_score": 0.3, "signal": "STRONG BUY", "conviction": 0.9,
          "position_sizing": {"recommended_fraction": 0.2}, "factors": {"rsi": 0.1}, "indicators": {},
          "levels": {"entry": 100.0, "stop_loss": 95.0, "target_1": 110.0, "target_2": 120.0, "side": "long",
                     "atr_stop_mult": 1.0}}
_NEWS = {"company": "Test Co", "stance": "neutral", "weighted_score": 0.0, "articles": []}


class _Store:
    def __init__(self):
        self.saved = []

    def entries(self):
        return self.saved

    def append(self, entry):
        self.saved.append(entry)
        return entry


def _fake_call(prompt, model):
    # Every seat also tries to smuggle a call through; none may survive.
    smuggled = {"stance": "BUY", "conviction_10": 9, "size_pct": 20, "action": "BUY", "winner": "BULL"}
    if "desk's summary" in prompt:
        return {**smuggled, "summary": "Margins held.", "what_to_watch": ["Q3 results"],
                "plan_explained": "Stop is 1.0x ATR below entry."}
    if "structured debate" in prompt:
        return {**smuggled, "argument": "Revenue grew 12%.", "evidence": "12%", "rebuts": "Revenue grew 12%."}
    return {**smuggled, "report": "Healthy.", "score": 0.4, "confidence": 0.8, "key_points": ["Cash rose with sales."]}


class _Runs:
    """research_runs in memory, every row today's. The JSON round trip stands in for jsonb."""

    def __init__(self):
        self.rows = {}

    def latest(self, kind, symbol, variant=""):
        payload = self.rows.get((kind, symbol, variant))
        return {"payload": payload, "day": "2026-10-28", "today": True} if payload else None

    def put(self, kind, symbol, variant, payload):
        self.rows.setdefault((kind, symbol, variant), json.loads(json.dumps(payload, default=str)))


def _run(monkeypatch, portfolio, risk_pct, runs=None, call=_fake_call, quant=_QUANT, news=_NEWS, store=None,
         quote={"regularMarketPrice": 100.0, "currency": "USD"}):
    monkeypatch.setattr(agents_desk, "_GEMINI_KEY", "test")
    monkeypatch.setattr(agents_desk, "_call_json", call)
    monkeypatch.setattr(agents_desk.fundamentals, "get_fundamentals", lambda s: _FUND)
    monkeypatch.setattr(agents_desk.deep_analysis, "get_technical_structure", lambda s: _TECH)
    monkeypatch.setattr(agents_desk.quant_models, "get_quant_signals", lambda s: quant)
    monkeypatch.setattr(agents_desk.news_intel, "get_news_intel", lambda s, max_total=20: news)
    monkeypatch.setattr(agents_desk.ml_models, "get_ml_insights", lambda s: {"fear_greed_index": 50})
    monkeypatch.setattr(agents_desk.data_source, "get_quotes", lambda symbols: {"quotes": {s: quote for s in symbols}})
    monkeypatch.setattr(agents_desk.data_source, "get_quote", lambda s: quote)
    store = store or _Store()
    events = list(agents_desk.run_desk("TEST", portfolio=portfolio, rounds=1, store=store,
                                       risk_pct=risk_pct, runs=runs))
    return events, store


_BANNED = {"signal", "action", "conviction", "conviction_10", "winner", "size_pct",
           "position_sizing", "decision"}
# News carries a headline-tone "stance" in the context event; no agent may output one.
_AGENT_EVENTS = {"analyst", "debate", "summary", "rules"}


def _keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _keys(v)


def test_no_event_or_note_carries_a_call(monkeypatch):
    events, store = _run(monkeypatch, {"balance": 10000, "positions": [], "account_currency": "USD"}, 1.0)

    kinds = [e["type"] for e in events]
    assert kinds[-1] == "done" and "summary" in kinds and "rules" in kinds
    assert not {"judge", "trade_plan", "risk", "verdict"} & set(kinds)
    for e in events:
        assert not _BANNED & set(_keys(e)), e["type"]
        if e["type"] in _AGENT_EVENTS:
            assert "stance" not in e, e["type"]
    assert not _BANNED & set(_keys(store.saved[0]))
    assert store.saved[0]["summary"] == "Margins held."


def test_the_debate_is_one_exchange_where_caution_answers_strength(monkeypatch):
    events, _ = _run(monkeypatch, None, None)
    turns = [e for e in events if e["type"] == "debate"]
    assert [t["side"] for t in turns] == ["BULL", "BEAR"]
    # The opener has nothing to answer, so a "rebuts" from the model is dropped.
    assert turns[0]["rebuts"] is None and turns[1]["rebuts"] == "Revenue grew 12%."


def test_rules_are_arithmetic_on_the_users_risk(monkeypatch):
    events, _ = _run(monkeypatch, {"balance": 10000, "positions": [], "account_currency": "USD"}, 1.0)
    rules = next(e for e in events if e["type"] == "rules")
    # 1% of 10,000 = 100 at risk; 5 per share between entry 100 and stop 95 -> 20 shares.
    assert rules["shares"] == 20 and rules["risk_amount"] == 100.0
    assert rules["pct_of_equity_after"] == 20.0 and rules["capped_by_cash"] is False


def test_rules_explain_what_is_missing(monkeypatch):
    events, _ = _run(monkeypatch, None, None)
    rules = next(e for e in events if e["type"] == "rules")
    assert rules["shares"] is None and rules["notes"]


def _model_events(events):
    # A live run streams cards as they land and a replay in seat order, so compare as a set.
    return sorted(json.dumps(e, sort_keys=True) for e in events if e["type"] in ("analyst", "debate", "summary"))


def test_a_shared_run_replays_without_the_model_and_sizes_for_each_user(monkeypatch):
    runs = _Runs()
    first, _ = _run(monkeypatch, {"balance": 10000, "positions": [], "account_currency": "USD"}, 1.0, runs=runs)

    def no_model(prompt, model):
        raise AssertionError("a saved run must not call the model")

    second, store = _run(monkeypatch, {"balance": 50000, "positions": [], "account_currency": "USD"}, 2.0, runs=runs, call=no_model)

    assert _model_events(second) == _model_events(first)
    rules = next(e for e in second if e["type"] == "rules")
    # The second user's own rule: 2% of 50,000 = 1,000 at risk, 5 per share -> 200 shares.
    assert rules["risk_pct"] == 2.0 and rules["shares"] == 200
    context = next(e for e in second if e["type"] == "context")
    first_context = next(e for e in first if e["type"] == "context")
    assert context["portfolio"]["total_equity"] == 50000 and context["as_of"] == first_context["as_of"]
    assert len(store.saved) == 1 and second[-1]["type"] == "done"
    assert "portfolio" not in set(_keys(runs.rows[("desk", "TEST", "1")]))  # no user data is shared


def _story(i, title=None):
    return {"title": title or f"Test Co headline {i}", "source": "Mint", "published": "2026-12-23T06:00:00Z",
            "link": f"https://example.com/{i}", "sentiment": "neutral", "sentiment_score": 0.0}


def test_a_run_lists_the_headlines_the_ai_was_given(monkeypatch):
    """The reader sees what the text was written from: every headline in the prompts, and none that was kept out."""
    news = {**_NEWS, "articles": [_story(0, "Brokers raise target on Test Co"), *(_story(i) for i in range(1, 13))]}
    prompts = []

    def call(prompt, model):
        prompts.append(prompt)
        return _fake_call(prompt, model)

    runs = _Runs()
    events, _ = _run(monkeypatch, None, None, runs=runs, call=call, news=news)
    sources = next(e for e in events if e["type"] == "context")["sources"]

    assert sources["profile"] is None and len(sources["news"]) == 10
    assert sources["news"][0] == {"title": "Test Co headline 1", "outlet": "Mint",
                                  "published": "2026-12-23T06:00:00Z", "link": "https://example.com/1"}
    given = "\n".join(prompts)
    assert all(json.dumps(n["title"]) in given for n in sources["news"])
    assert "Test Co headline 11" not in given and "raise target" not in given

    # Whoever opens the saved run sees what its text was written from, not today's news.
    replay, _ = _run(monkeypatch, None, None, runs=runs)
    assert next(e for e in replay if e["type"] == "context")["sources"] == sources


def test_a_run_without_news_lists_no_headlines(monkeypatch):
    for news in (_NEWS, {"error": "The news feeds couldn't be reached.", "failed": True}):
        events, _ = _run(monkeypatch, None, None, news=news)
        assert next(e for e in events if e["type"] == "context")["sources"] == {"profile": None, "news": []}


def test_the_desk_stops_when_no_analyst_can_file(monkeypatch):
    def down(prompt, model):
        raise agents_desk.llm_router.RouterUnavailable("down")

    runs = _Runs()
    events, store = _run(monkeypatch, None, None, runs=runs, call=down)

    kinds = [e["type"] for e in events]
    assert kinds[-1] == "error" and kinds.count("analyst") == 4
    assert "debate" not in kinds and "summary" not in kinds
    assert not runs.rows and not store.saved


def test_a_run_with_a_failed_seat_is_not_shared(monkeypatch):
    def flaky(prompt, model):
        if "You are the News Analyst" in prompt:
            raise ValueError("unparseable")
        return _fake_call(prompt, model)

    runs = _Runs()
    events, _ = _run(monkeypatch, None, None, runs=runs, call=flaky)

    assert events[-1]["type"] == "done" and not runs.rows


@pytest.mark.parametrize("missing", ["quant", "news"])
def test_a_run_made_while_a_source_was_down_is_not_shared(monkeypatch, missing):
    """The seats file their cards without it, so the run looks complete. Shared, everyone would get it until midnight."""
    down = {"error": "We couldn't load this right now. Try again in a minute.", "failed": True}
    runs = _Runs()
    events, _ = _run(monkeypatch, None, None, runs=runs, **{missing: down})
    assert events[-1]["type"] == "done" and not runs.rows

    never = {"error": "There isn't enough price history for this."}  # a new listing: tomorrow is no different
    _run(monkeypatch, None, None, runs=runs, **{missing: never})
    assert ("desk", "TEST", "1") in runs.rows


def test_a_quota_error_fails_the_seat_at_once(monkeypatch):
    tries = []

    class _Models:
        def generate_content(self, **kw):
            tries.append(kw)
            raise RuntimeError("429 RESOURCE_EXHAUSTED")

    class _Client:
        models = _Models()

    def no_gateway(prompt):
        raise agents_desk.llm_router.RouterUnavailable("absent")

    router = agents_desk.llm_router
    monkeypatch.setattr(agents_desk, "_GEMINI_KEY", "test")
    monkeypatch.setattr(agents_desk, "_get_client", lambda: _Client())
    monkeypatch.setattr(router, "PRIMARY", False)
    monkeypatch.setattr(router, "call_json", no_gateway)
    monkeypatch.setattr(agents_desk.time, "sleep", lambda s: pytest.fail("a quota error must not back off"))
    router.clear_bench(agents_desk._ROUTE_SCOPE)
    try:
        with pytest.raises(RuntimeError):
            agents_desk._call_json("prompt", "model")
        # The next seat, inside the bench window, must not knock on Gemini again.
        with pytest.raises(router.RouterUnavailable):
            agents_desk._call_json("prompt", "model")
        assert len(tries) == 1
    finally:
        router.clear_bench(agents_desk._ROUTE_SCOPE)
