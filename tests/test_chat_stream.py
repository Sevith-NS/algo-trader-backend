"""Ask Polaris streams its reply: the gateway's SSE deltas are read as they
come, the Gemini fallback is used only before the first piece, and the route
saves the whole reply (and names a new chat) once the stream is done."""
import json
import time

import pytest

import ai_assistant
import llm_router
from conftest import auth
from flint_api.routers import chats

ASK = {"messages": [{"role": "user", "content": "How is ZZ doing?"}], "stream": True}


class _Resp:
    """A requests response that streams the given lines."""

    def __init__(self, lines, content_type="text/event-stream", status=200, text=""):
        self.lines, self.status_code, self.text = lines, status, text
        self.headers = {"content-type": content_type}

    def iter_lines(self):
        return (line.encode() for line in self.lines)

    def iter_content(self, size):
        yield self.text.encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture()
def gateway(monkeypatch):
    monkeypatch.setattr(llm_router, "ENABLED", True)
    monkeypatch.setattr(llm_router, "is_available", lambda force=False: True)

    def answer(resp):
        monkeypatch.setattr(llm_router.requests, "post", lambda *a, **kw: resp)
    return answer


def test_gateway_deltas_come_out_as_they_arrive(gateway):
    gateway(_Resp([": keep-alive", 'data: {"choices":[{"delta":{"role":"assistant"}}]}',
                   'data: {"choices":[{"delta":{"content":"Margins "}}]}', "",
                   'data: {"choices":[{"delta":{"content":"held at ₹12."}}]}', "data: [DONE]"]))
    assert list(llm_router.stream_chat([])) == ["Margins ", "held at ₹12."]


def test_gateway_errors_and_whole_answers(gateway):
    gateway(_Resp(['data: {"error":{"message":"upstream quota"}}']))
    with pytest.raises(llm_router.FallbackFailed):
        list(llm_router.stream_chat([]))
    gateway(_Resp([], status=502, text="bad gateway"))
    with pytest.raises(llm_router.FallbackFailed):
        list(llm_router.stream_chat([]))
    # A gateway that ignores stream:true sends one JSON body: still an answer.
    gateway(_Resp([], content_type="application/json", text='{"choices":[{"message":{"content":" Whole. "}}]}'))
    assert list(llm_router.stream_chat([])) == ["Whole."]


class _Chunk:
    def __init__(self, text, reason=None):
        self.text, self.candidates = text, [ai_assistant.types.Candidate(finish_reason=reason)]


@pytest.fixture()
def assistant(monkeypatch):
    monkeypatch.setattr(ai_assistant, "_mentioned", lambda text, india=False: [])
    monkeypatch.setattr(ai_assistant, "_build_context", lambda portfolio, symbols: "CONTEXT")
    monkeypatch.setattr(llm_router, "PRIMARY", True)
    gemini = []

    class _Session:
        def send_message_stream(self, prompt):
            gemini.append(prompt)
            return [_Chunk("From "), _Chunk(None), _Chunk("Gemini.", "STOP")]
    monkeypatch.setattr(ai_assistant, "_client", object())
    monkeypatch.setattr(ai_assistant, "_gemini_session", lambda history: _Session())
    return gemini


def test_falls_back_to_gemini_only_before_the_first_piece(monkeypatch, assistant):
    def absent(turns, **limits):
        raise llm_router.RouterUnavailable("down")
        yield  # a generator, like the real one
    monkeypatch.setattr(llm_router, "stream_chat", absent)
    assert list(ai_assistant.chat_stream(ASK["messages"])) == ["From Gemini."]  # held until the sentence ends
    assert "CONTEXT" in assistant[0]

    def cut(turns, **limits):
        yield "Half an "
        raise llm_router.FallbackFailed("dropped")
    monkeypatch.setattr(llm_router, "stream_chat", cut)
    pieces = []
    with pytest.raises(llm_router.FallbackFailed):
        for piece in ai_assistant.chat_stream(ASK["messages"]):
            pieces.append(piece)
    assert pieces == ["Half an "] and len(assistant) == 1  # no second voice mid-answer


def test_the_backup_model_always_has_time_to_answer(monkeypatch, assistant):
    """Reading the data can take a minute or two. A gateway that then stays silent must not use up the rest."""
    clock, limits, reading = [0.0], [], [0.0]

    def turns(*a):
        clock[0] += reading[0]
        return "CONTEXT", [], []

    def silent(turns, timeout=None, ends=None):
        limits.append(timeout)
        clock[0] += min(timeout, ends - clock[0])
        raise llm_router.RouterUnavailable("silent")
        yield
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(ai_assistant, "_turns", turns)
    monkeypatch.setattr(llm_router, "stream_chat", silent)
    monkeypatch.setattr(llm_router, "RUN_SECONDS", 240)
    monkeypatch.setattr(llm_router, "REQUEST_TIMEOUT", 180)
    for reading[0] in (0, 100, 200):
        assert "".join(ai_assistant.chat_stream(ASK["messages"])) == "From Gemini."
    assert limits == [180, 80, 10]  # a quarter of the run stays for the backup model

    monkeypatch.setattr(ai_assistant, "_client", None)  # no backup, so the gateway can have all of it
    with pytest.raises(llm_router.RouterUnavailable):
        list(ai_assistant.chat_stream(ASK["messages"]))
    assert limits[-1] == 40


def test_a_backup_answer_that_does_not_end_is_stopped(monkeypatch, assistant):
    """Vercel stops the function at 300 seconds and the text is lost, so the run has to end first."""
    clock, reading = [0.0], [0.0]

    class _Endless:
        def send_message_stream(self, prompt):
            assistant.append(prompt)
            for _ in range(20):
                clock[0] += 50
                yield _Chunk("More. ")

    def turns(*a):
        clock[0] += reading[0]
        return "CONTEXT", [], []
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(ai_assistant, "_turns", turns)
    monkeypatch.setattr(ai_assistant, "_gemini_session", lambda history: _Endless())
    monkeypatch.setattr(llm_router, "PRIMARY", False)
    monkeypatch.setattr(llm_router, "RUN_SECONDS", 240)
    with pytest.raises(llm_router.AnswerCut):
        list(ai_assistant.chat_stream(ASK["messages"]))
    assert clock[0] == 250 and len(assistant) == 1

    reading[0] = 235  # five seconds left: too few for an answer, so none is started
    with pytest.raises(llm_router.OutOfTime):
        list(ai_assistant.chat_stream(ASK["messages"]))
    assert len(assistant) == 1


def _events(r):
    return [json.loads(line[5:]) for line in r.text.splitlines() if line.startswith("data:")]


def test_route_streams_then_saves_and_names_the_chat(client, monkeypatch):
    monkeypatch.setattr(ai_assistant, "configured", lambda: True)
    monkeypatch.setattr(ai_assistant, "chat_stream", lambda messages, portfolio=None, symbol=None: iter(["Margins ", "held."]))
    saved, named = [], []
    monkeypatch.setattr(chats, "save_turn", lambda *a: saved.append(a) or "thread-1")
    monkeypatch.setattr(chats, "name_thread", lambda *a: named.append(a))

    r = client.post("/api/ai-chat", headers=auth(), json=ASK)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    assert _events(r) == [{"type": "delta", "text": "Margins "}, {"type": "delta", "text": "held."},
                          {"type": "done", "thread_id": "thread-1"}]
    assert saved[0][2:4] == ("How is ZZ doing?", "Margins held.")
    assert named == [("user_test_a", "thread-1", "How is ZZ doing?", "Margins held.")]


def test_route_ends_a_failed_stream_with_an_error_and_saves_nothing(client, monkeypatch):
    def broken(messages, portfolio=None, symbol=None):
        yield "Half"
        raise RuntimeError("model went away")
    monkeypatch.setattr(ai_assistant, "configured", lambda: True)
    monkeypatch.setattr(ai_assistant, "chat_stream", broken)
    monkeypatch.setattr(chats, "save_turn", lambda *a: pytest.fail("a broken reply is not kept"))

    events = _events(client.post("/api/ai-chat", headers=auth(), json=ASK))
    assert events == [{"type": "delta", "text": "Half"}, {"type": "error", "message": ai_assistant.UNAVAILABLE}]

    monkeypatch.setattr(ai_assistant, "configured", lambda: False)
    assert client.post("/api/ai-chat", headers=auth(), json=ASK).status_code == 503
