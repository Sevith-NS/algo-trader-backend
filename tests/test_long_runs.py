"""Vercel stops a function after 300 seconds without a word to the browser. A sweep,
a desk run and a deep dive all have to stop themselves first, keep what they have
and say what happened. A stub provider answers on a local port; no model is called."""
import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import google.genai  # noqa: F401  (loaded here, so its import doesn't use up a run's 1.5 s)
import pytest

import agents_desk
import deep_analysis
import llm_router
import ml_models
from backtest import service
from conftest import ROOT
from test_ai_guard import _Rows
from test_backtest_engine import _rising, serve  # noqa: F401  (serve is a fixture)
from test_desk_no_calls import _fake_call, _run, _Runs

# ------------------------------------------------------------------ sweeps ---

GRID = {"symbol": "TEST", "strategy": "sma_cross", "grid": "fast=10:50:10", "folds": 5}  # 5 combinations


@pytest.fixture()
def slow_runs(serve, monkeypatch):  # noqa: F811
    """Real backtests on a clock that says each one took `seconds`."""
    clock, real = SimpleNamespace(now=1000.0, seconds=0.0), service.run_strategy

    def run_strategy(*a, **kw):
        clock.now += clock.seconds
        return real(*a, **kw)
    serve(_rising(1250))
    monkeypatch.setattr(service, "run_strategy", run_strategy)
    monkeypatch.setattr(service, "time", SimpleNamespace(time=time.time, monotonic=lambda: clock.now))
    return clock


def test_a_sweep_that_runs_out_of_time_ends_with_the_rows_so_far(slow_runs):
    slow_runs.seconds = 100  # the third run ends at 300 s
    events = list(service.optimize(GRID))
    done = events[-1]
    assert done["type"] == "done" and len(done["rows"]) == 3
    assert (done["partial"], done["runs_done"], done["runs_total"]) == (True, 3, 5)
    # Three of five can't show whether the settings are stable, so nothing is concluded from them.
    assert done["verdict"]["level"] == "warn" and "ran out of time after 3 of 5" in done["verdict"]["text"]


def test_a_sweep_that_finishes_is_not_partial(slow_runs):
    slow_runs.seconds = 60  # the last run ends at 300 s, but nothing is left to do
    done = list(service.optimize({**GRID, "grid": "fast=10:40:10"}))[-1]
    assert (done["partial"], done["runs_done"], done["runs_total"]) == (False, 4, 4)
    assert "ran out of time" not in done["verdict"]["text"]


def test_a_walk_forward_that_runs_out_of_time_gives_no_verdict_on_the_strategy(slow_runs):
    slow_runs.seconds = 15  # 6 runs a fold, so 240 s ends inside the third
    events = list(service.walk_forward(GRID))
    done = events[-1]
    assert done["type"] == "done" and [f["fold"] for f in done["folds"]] == [1, 2]
    assert (done["partial"], done["runs_done"], done["runs_total"]) == (True, 16, 30)
    assert done["efficiency"] is None
    assert done["verdict"]["level"] == "warn" and "ran out of time after 2 of 5 folds" in done["verdict"]["text"]


def test_a_walk_forward_that_finishes_is_not_partial(slow_runs):
    done = list(service.walk_forward(GRID))[-1]
    assert (done["partial"], done["runs_done"], done["runs_total"]) == (False, 30, 30)
    assert done["verdict"]["level"] == "good" and done["efficiency"] is not None


def test_a_walk_forward_with_no_finished_fold_says_it_ran_out_of_time(slow_runs):
    slow_runs.seconds = 100
    last = list(service.walk_forward(GRID))[-1]
    assert last["type"] == "error" and "ran out of time" in last["message"]


# ------------------------------------------------------------ a slow model ---

class _Provider(BaseHTTPRequestHandler):
    """Gemini and the gateway on one port. `server.slow(prompt)` picks the calls that hang."""

    def log_message(self, *a):
        pass

    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(200, {"data": []})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = body["messages"][0]["content"] if "messages" in body else body["contents"][0]["parts"][0]["text"]
        self.server.asked.append((prompt, self.headers.get("X-Server-Timeout")))
        if self.server.slow(prompt):
            self.server.over.wait(6)
            return  # hangs up with no answer
        if self.server.down(prompt):
            return self._send(503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "overloaded"}})
        text = json.dumps(self.server.answer(prompt))
        self._send(200, {"choices": [{"message": {"content": text}}],
                         "candidates": [{"content": {"role": "model", "parts": [{"text": text}]}}]})


@pytest.fixture(params=["gemini", "gateway"])
def model(request, monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Provider)
    server.asked, server.over, server.down = [], threading.Event(), lambda prompt: False
    server.slow, server.answer = lambda prompt: False, lambda prompt: _fake_call(prompt, None)
    server.gateway = request.param == "gateway"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", url)
    monkeypatch.setattr(agents_desk, "_client", None)
    monkeypatch.setattr(deep_analysis, "_GEMINI_KEY", None if server.gateway else "test")
    monkeypatch.setattr(llm_router, "ENABLED", server.gateway)
    monkeypatch.setattr(llm_router, "PRIMARY", server.gateway)
    monkeypatch.setattr(llm_router, "BASE_URL", url + "/v1")
    monkeypatch.setattr(llm_router, "_probe", {"ts": 0.0, "ok": False})
    monkeypatch.setattr(llm_router, "RUN_SECONDS", 1.5, raising=False)
    monkeypatch.setattr(llm_router, "MIN_CALL_SECONDS", 0.1, raising=False)
    yield server
    server.over.set()
    server.shutdown()
    server.server_close()


def _desk(monkeypatch, runs):
    """One desk run with the engines stubbed and the real model call. Returns events, journal and seconds."""
    began = time.monotonic()
    events, store = _run(monkeypatch, None, 1.0, runs=runs, call=agents_desk._call_json)
    return events, store, time.monotonic() - began


@pytest.mark.parametrize("stuck, written", [
    ("Fundamentals Analyst", ["analyst"] * 3),
    ("Case for caution in", ["analyst"] * 4 + ["debate"]),
    ("write the desk's summary", ["analyst"] * 4 + ["debate"] * 2),
])
def test_a_desk_run_that_takes_too_long_says_so_and_keeps_what_was_written(model, monkeypatch, stuck, written):
    model.slow = lambda prompt: stuck in prompt
    runs = _Runs()
    events, store, seconds = _desk(monkeypatch, runs)
    assert [e["type"] for e in events if e["type"] in ("analyst", "debate", "summary")] == written
    assert not any(e.get("error") for e in events)
    assert events[-1]["type"] == "error" and "took too long" in events[-1]["message"]
    assert seconds < 3.5
    assert not runs.rows and not store.saved  # an unfinished run is neither shared nor noted
    if model.gateway:
        assert llm_router._probe["ok"]  # our own limit doesn't make the gateway look dead to the next user


def test_a_desk_run_does_not_wait_past_its_end_to_try_a_busy_model_again(model, monkeypatch):
    model.down = lambda prompt: True
    events, _, seconds = _desk(monkeypatch, _Runs())
    assert events[-1]["type"] == "error" and "took too long" in events[-1]["message"]
    assert seconds < 3.5


@pytest.mark.parametrize("fault", ["slow", "down"])  # it hangs, or it's busy and the wait would pass the end
@pytest.mark.parametrize("field, last", [("summary", "error"), ("going_well", "done")])
def test_a_summary_that_could_not_be_asked_for_again_is_never_shared(model, monkeypatch, field, last, fault):
    """97.31 isn't in the data, so the field is dropped and asked for again, with no time left for that."""
    model.answer = lambda prompt: ({**_fake_call(prompt, None), field: "Margins reached 97.31%."}
                                   if "desk's summary" in prompt else _fake_call(prompt, None))
    setattr(model, fault, lambda prompt: "Your last answer was rejected" in prompt)
    runs = _Runs()
    events, store, _ = _desk(monkeypatch, runs)
    assert events[-1]["type"] == last and not runs.rows
    assert bool(store.saved) is (last == "done")


def test_a_desk_run_in_good_time_still_finishes_and_is_shared(model, monkeypatch):
    monkeypatch.setattr(llm_router, "RUN_SECONDS", 240.0, raising=False)
    runs = _Runs()
    events, store, _ = _desk(monkeypatch, runs)
    assert events[-1]["type"] == "done" and runs.rows and store.saved
    if not model.gateway:
        assert {limit for _, limit in model.asked} == {"60"}  # the usual limit while there is time


@pytest.mark.parametrize("model", ["gemini"], indirect=True)
def test_a_model_call_gets_only_the_time_that_is_left(model, monkeypatch):
    monkeypatch.setattr(agents_desk, "_GEMINI_KEY", "test")
    with llm_router.ends_at(time.monotonic() + 30):
        agents_desk._call_json("prompt", "model")
    assert model.asked[0][1] == "30"
    monkeypatch.setattr(llm_router, "MIN_CALL_SECONDS", 10.0)  # Gemini refuses a limit under 10 s
    with llm_router.ends_at(time.monotonic() + 9), pytest.raises(llm_router.OutOfTime):
        agents_desk._call_json("prompt", "model")
    assert len(model.asked) == 1


# --------------------------------------------------------------- deep dive ---

_FULL = {k: "Margins held." for k in deep_analysis._NARRATIVE_KEYS}


def _dive(monkeypatch, runs):
    news = {"company": "Test Co", "stance": "neutral", "rating": 50, "confidence": "low", "weighted_score": 0.0,
            "article_count": 0, "distinct_outlets": 0, "breakdown": {}, "articles": []}
    monkeypatch.setattr(deep_analysis.fundamentals, "get_fundamentals", lambda s: {"error": "x"})
    monkeypatch.setattr(deep_analysis, "get_technical_structure", lambda s: {"error": "x"})
    monkeypatch.setattr(deep_analysis.quant_models, "get_quant_signals", lambda s: {"composite_score": 0.31})
    monkeypatch.setattr(deep_analysis.news_intel, "get_news_intel", lambda s, max_total=20: news)
    monkeypatch.setattr(deep_analysis, "_company_profile", lambda s: None)
    began = time.monotonic()
    return deep_analysis.get_deep_analysis("ZZ", include_ai=True, runs=runs), time.monotonic() - began


def test_a_deep_dive_that_takes_too_long_says_so(model, monkeypatch):
    model.slow = lambda prompt: True
    runs = _Rows()
    out, seconds = _dive(monkeypatch, runs)
    assert out["narrative"] is None and "took too long" in out["narrative_note"]
    assert seconds < 3.5 and not runs.rows


def test_a_deep_dive_keeps_its_first_answer_when_the_second_takes_too_long(model, monkeypatch):
    model.answer = lambda prompt: {**_FULL, "one_liner": "Buy TEST now below Rs 100, target Rs 145"}
    model.slow = lambda prompt: "Your last answer was rejected" in prompt
    runs = _Rows()
    out, seconds = _dive(monkeypatch, runs)
    assert "one_liner" not in out["narrative"] and out["narrative"]["bull_case"] == "Margins held."
    assert "left out" in out["narrative_note"]
    assert seconds < 3.5 and ("teardown", "ZZ", "") not in runs.rows


# -------------------------------------------------------------- cold start ---

def test_scipy_is_loaded_only_by_the_one_function_that_needs_it(monkeypatch):
    code = "import sys, ml_models; print('scipy.optimize' in sys.modules)"
    out = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert out.stdout.strip() == "False", out.stderr
    prices = {"A": _rising(300)["Close"], "B": _rising(300)["Close"][::-1].set_axis(_rising(300).index),
              "^GSPC": _rising(300)["Close"]}
    monkeypatch.setattr(ml_models.data_source, "get_close_series", lambda s, period: prices[s])
    weights = [a["optimal_weight"] for a in ml_models.portfolio_optimization(["A", "B"])["asset_details"].values()]
    assert sum(weights) == pytest.approx(1)
