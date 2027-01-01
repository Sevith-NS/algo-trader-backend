"""Moving between AI providers: Gemini out of quota sends the desk to the
gateway and back again, and an answer the gateway cut short is never passed
off as whole. A stub gateway answers on a local port; no model is called."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer

import pytest
import requests

import agents_desk
import llm_router

QUOTA = ("429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded "
         "your current quota', 'details': [{'retryDelay': '47s'}]}}")
SCOPE = agents_desk._ROUTE_SCOPE


class _Gateway(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, payload):
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send({"data": [{"id": "auto"}]})

    def do_POST(self):
        self.server.chats += 1
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        text = json.dumps({"report": "from the fallback"})
        if self.server.fenced:  # not every provider behind the gateway honours response_format
            text = f"```json\n{text}\n```"
        self._send({"choices": [{"message": {"content": text}}]})


@pytest.fixture()
def desk(monkeypatch):
    """A stub gateway and a stub Gemini. `gemini.ok` decides whether Gemini has quota left."""
    server = HTTPServer(("127.0.0.1", 0), _Gateway)
    server.chats, server.fenced = 0, False
    threading.Thread(target=server.serve_forever, daemon=True).start()

    class gemini:
        ok, calls, gateway = False, 0, server

        class models:
            @staticmethod
            def generate_content(**kw):
                gemini.calls += 1
                if not gemini.ok:
                    raise RuntimeError(QUOTA)
                return type("R", (), {"text": json.dumps({"report": "from gemini"})})

    monkeypatch.setattr(llm_router, "ENABLED", True)
    monkeypatch.setattr(llm_router, "PRIMARY", False)
    monkeypatch.setattr(llm_router, "BASE_URL", f"http://127.0.0.1:{server.server_address[1]}/v1")
    monkeypatch.setattr(llm_router, "_probe", {"ts": 0.0, "ok": False})
    monkeypatch.setattr(agents_desk, "_GEMINI_KEY", "test")
    monkeypatch.setattr(agents_desk, "_get_client", lambda: gemini)
    monkeypatch.setattr(agents_desk.time, "sleep", lambda s: pytest.fail("a quota error must not back off"))
    llm_router.clear_bench(SCOPE)
    yield gemini
    llm_router.clear_bench(SCOPE)
    server.shutdown()
    server.server_close()


def _ask():
    return agents_desk._call_json("prompt", "model")["report"]


def test_the_gateway_stays_idle_while_gemini_answers(desk):
    desk.ok = True
    assert _ask() == "from gemini"
    assert desk.gateway.chats == 0 and not llm_router.primary_benched(SCOPE)


def test_a_quota_error_moves_the_run_to_the_gateway_for_as_long_as_gemini_asked(desk):
    assert [_ask() for _ in range(4)] == ["from the fallback"] * 4
    assert desk.calls == 1  # the later seats never knock on Gemini
    assert 44 < llm_router.bench_remaining(SCOPE) <= 47


def test_a_fenced_answer_still_parses(desk):
    desk.gateway.fenced = True
    assert _ask() == "from the fallback"


def test_traffic_returns_to_gemini_once_the_bench_lapses(desk):
    _ask()
    llm_router.clear_bench(SCOPE)
    desk.ok, chats = True, desk.gateway.chats
    assert _ask() == "from gemini" and desk.gateway.chats == chats


def test_a_short_quota_error_cannot_release_a_long_bench():
    llm_router.bench_primary("x", seconds=600)
    llm_router.bench_primary("x", seconds=5)
    assert llm_router.bench_remaining("x") > 590
    llm_router.clear_bench("x")


def test_with_no_gateway_the_seat_fails_after_one_try(desk, monkeypatch):
    monkeypatch.setattr(llm_router, "BASE_URL", "http://127.0.0.1:1/v1")
    with pytest.raises(RuntimeError, match="RESOURCE_EXHAUSTED"):
        _ask()
    assert desk.calls == 1
    llm_router.clear_bench(SCOPE)
    ctx = {"symbol": "AAPL", "company": "Apple", "fundamentals": {"health": {}}, "technical": {}, "quant": {}, "news": {}, "ml": {}}
    card = agents_desk._run_analyst(agents_desk._ANALYSTS[0], ctx)
    assert card["score"] == 0.0 and "busy" in card["error"]


def test_a_gateway_that_hangs_is_left_alone_for_the_rest_of_the_run(desk, monkeypatch):
    posts = []

    def hang(*a, **kw):
        posts.append(kw["timeout"])
        raise requests.ReadTimeout("no answer")
    monkeypatch.setattr(llm_router.requests, "post", hang)
    for _ in range(3):
        with pytest.raises(llm_router.RouterUnavailable):
            llm_router.call_json("prompt")
    assert len(posts) == 1


# ---------------------------------------------------------- cut-off answers ---

def _delta(text=None, finish=None):
    return "data: " + json.dumps({"choices": [{"delta": {"content": text} if text else {}, "finish_reason": finish}]})


class _Stream:
    status_code, headers, text = 200, {"content-type": "text/event-stream"}, ""

    def __init__(self, lines, drop=False):
        self.lines, self.drop = lines, drop

    def iter_lines(self):
        yield from (line.encode() for line in self.lines)
        if self.drop:
            raise requests.exceptions.ChunkedEncodingError("connection broken")

    def iter_content(self, size):
        yield self.text.encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _read(monkeypatch, resp):
    monkeypatch.setattr(llm_router, "ENABLED", True)
    monkeypatch.setattr(llm_router, "is_available", lambda force=False: True)
    monkeypatch.setattr(llm_router.requests, "post", lambda *a, **kw: resp)
    pieces = []
    for piece in llm_router.stream_chat([]):
        pieces.append(piece)
        _read.pieces = pieces
    return pieces


@pytest.mark.parametrize("resp", [
    _Stream([_delta("Margins held, but")]),                                             # ended with no finish at all
    _Stream([_delta("Margins held, but")], drop=True),                                  # connection dropped
    _Stream([_delta("Margins held, but"), _delta(finish="length"), "data: [DONE]"]),    # ran out of length
    _Stream([_delta("Margins held, but"), _delta(finish="content_filter"), "data: [DONE]"]),
])
def test_an_answer_that_was_cut_off_says_so_after_its_last_piece(monkeypatch, resp):
    with pytest.raises(llm_router.AnswerCut):
        _read(monkeypatch, resp)
    assert _read.pieces == ["Margins held, but"]


def test_a_cut_answer_from_a_gateway_that_does_not_stream_says_so_too(monkeypatch):
    class _Body(_Stream):
        headers = {"content-type": "application/json"}
        text = json.dumps({"choices": [{"message": {"content": "Margins held, but"}, "finish_reason": "length"}]})
    with pytest.raises(llm_router.AnswerCut):
        _read(monkeypatch, _Body([]))
    assert _read.pieces == ["Margins held, but"]


@pytest.mark.parametrize("lines", [
    [_delta("Whole."), "data: [DONE]"], [_delta("Whole."), _delta(finish="stop"), "data: [DONE]"],
    [_delta("Whole."), _delta(finish="stop")],
])
def test_a_finished_answer_is_not_called_cut_off(monkeypatch, lines):
    assert _read(monkeypatch, _Stream(lines)) == ["Whole."]


def test_a_connection_lost_before_the_first_piece_can_still_fall_back(monkeypatch):
    with pytest.raises(llm_router.FallbackFailed):
        _read(monkeypatch, _Stream([], drop=True))


# ---------------------------------------------------- kept alive, no answer ---

class _Stuck(BaseHTTPRequestHandler):
    """Sends keep-alives for as long as somebody listens, as OpenRouter does while a model
    is queued. With `beat` None it goes silent instead."""
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_GET(self):  # the probe still gets its answer
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.send_response(200)
        self.server.posts += 1
        self.close_connection = True
        self.send_header("Content-Type", self.server.kind)
        self.send_header(*(("Transfer-Encoding", "chunked") if self.server.chunked else ("Connection", "close")))
        self.end_headers()
        try:
            for piece in (*self.server.first, *[self.server.beat] * 200):
                if piece is not None:
                    self.wfile.write(f"{len(piece):x}\r\n".encode() + piece + b"\r\n" if self.server.chunked else piece)
                    self.wfile.flush()
                time.sleep(0.02)
        except OSError:
            pass  # the caller gave up, which is the point


@pytest.fixture()
def stuck(monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Stuck)
    server.daemon_threads, server.block_on_close = True, False
    server.kind, server.first, server.beat = "text/event-stream", (), b": keep-alive\n\n"
    server.chunked, server.posts = True, 0
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(llm_router, "ENABLED", True)
    monkeypatch.setattr(llm_router, "_probe", {"ts": time.time(), "ok": True})
    monkeypatch.setattr(llm_router, "BASE_URL", f"http://127.0.0.1:{server.server_address[1]}")
    monkeypatch.setattr(llm_router, "MIN_CALL_SECONDS", 0.0)
    yield server
    server.shutdown()
    server.server_close()


def test_a_chat_that_never_gets_its_first_word_falls_back(stuck):
    started = time.monotonic()
    with pytest.raises(llm_router.RouterUnavailable):
        list(llm_router.stream_chat([], timeout=0.3))
    assert time.monotonic() - started < 1.5


def test_a_chat_that_stops_halfway_ends_with_its_run(stuck):
    stuck.first = ((_delta("Margins held, but") + "\n\n").encode(),)
    pieces, started = [], time.monotonic()
    with pytest.raises(llm_router.AnswerCut):
        for piece in llm_router.stream_chat([], timeout=5, ends=started + 0.4):
            pieces.append(piece)
    assert pieces == ["Margins held, but"] and time.monotonic() - started < 1.5


_WORDS = ((_delta("Margins held.") + "\n\n").encode(),) * 40  # they take 0.8 s to send


@pytest.mark.parametrize("kind, chunked, first, beat", [
    ("text/event-stream", True, _WORDS, None),                  # silent after a few words
    ("text/event-stream", False, _WORDS, b":\n"),               # kept alive without chunks
    ("application/json", True, (), b"\n"),                      # one body that never ends
    ("application/json", True, (), None),                       # and one that never starts
])
def test_no_kind_of_hang_outlasts_the_run(stuck, kind, chunked, first, beat):
    stuck.kind, stuck.chunked, stuck.first, stuck.beat = kind, chunked, first, beat
    started = time.monotonic()
    with pytest.raises((llm_router.AnswerCut, llm_router.RouterUnavailable)):
        list(llm_router.stream_chat([], ends=started + 1))
    assert time.monotonic() - started < 1.4


def test_a_gateway_that_goes_silent_after_its_headers_is_left_alone_too(stuck):
    stuck.kind, stuck.beat = "application/json", None
    for _ in range(3):
        with pytest.raises(llm_router.RouterUnavailable):
            llm_router.call_json("prompt", timeout=0.3)
    assert stuck.posts == 1


def test_a_web_page_instead_of_an_answer_can_still_fall_back(stuck):
    stuck.kind, stuck.first, stuck.beat = "text/html", (b"<html>Sign in to continue</html>",), b""
    with pytest.raises(llm_router.FallbackFailed):
        list(llm_router.stream_chat([]))


def test_a_whole_answer_that_never_comes_is_given_up_on(stuck):
    stuck.kind, stuck.beat = "application/json", b"\n"
    started = time.monotonic()
    with pytest.raises(llm_router.RouterUnavailable):
        llm_router.call_json("prompt", timeout=0.3)
    assert time.monotonic() - started < 1.5
    llm_router._probe["ok"] = True  # it counted as down after that
    started = time.monotonic()
    with llm_router.ends_at(started + 0.3), pytest.raises(llm_router.OutOfTime):
        llm_router.call_json("prompt")
    assert time.monotonic() - started < 1.5


def test_a_whole_chat_answer_that_ran_out_of_length_is_cut_too(stuck):
    stuck.kind = "application/json"
    stuck.first, stuck.beat = (b"\n", json.dumps({"choices": [
        {"message": {"content": "Your biggest risk is that"}, "finish_reason": "length"}]}).encode()), b""
    with pytest.raises(llm_router.AnswerCut):
        llm_router.call_chat([{"role": "user", "content": "hi"}])
