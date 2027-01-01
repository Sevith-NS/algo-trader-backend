"""
Fallback LLM transport via OmniRoute, engaged only when Gemini is out of quota.

Flint talks to Gemini directly for everything: it is the cheapest path, the
prompts are tuned for it, and it is the only provider the rest of the backend
knows about. The one thing it cannot do is survive its own rate limit — a
trading-desk run is ~14 model calls, which will exhaust a free-tier per-minute
quota mid-debate and leave half the seats empty.

OmniRoute (https://github.com/diegosouzapw/OmniRoute) is an OpenAI-compatible
local gateway that fans out across many providers. This module wires it in as a
STRICT FALLBACK, on purpose:

  - Direct Gemini is always tried first. Nothing routes through OmniRoute while
    Gemini is answering.
  - A 429 / RESOURCE_EXHAUSTED benches Gemini for a cooldown window (honouring
    the retryDelay Gemini itself returns), and only then does traffic move over.
  - When the cooldown lapses the next call goes back to Gemini, so the fallback
    never quietly becomes the default.
  - If OmniRoute is not installed or not running, every function here degrades
    to "unavailable" and the caller behaves exactly as it did before.

OMNIROUTE_PRIMARY=1 flips the order for any OpenAI-compatible server, such as a
local Ollama model: every call goes there first and Gemini becomes the fallback.

Availability is probed lazily and cached, so an absent gateway costs one failed
connection per minute rather than one per model call.
"""
import contextvars
import json
import os
import re
import threading
import time
from contextlib import contextmanager

import requests
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), '.env'))

# Local gateway. OmniRoute serves an OpenAI-compatible surface on :20128.
BASE_URL = os.environ.get("OMNIROUTE_BASE_URL", "http://127.0.0.1:20128/v1").rstrip("/")
API_KEY = os.environ.get("OMNIROUTE_API_KEY", "")
# "auto" is OmniRoute's own scoring combo — it picks a live provider per call.
MODEL = os.environ.get("OMNIROUTE_MODEL", "auto")
# Hard off-switch. Absent or "1" leaves the fallback armed but dormant.
ENABLED = os.environ.get("OMNIROUTE_ENABLED", "1") != "0"
PRIMARY = ENABLED and os.environ.get("OMNIROUTE_PRIMARY", "0") == "1"
# Sent only when set: "none" turns thinking off on Ollama's thinking models,
# which the desk's short JSON answers do not need. Other gateways may reject it.
REASONING_EFFORT = os.environ.get("OMNIROUTE_REASONING_EFFORT", "")

REQUEST_TIMEOUT = float(os.environ.get("OMNIROUTE_TIMEOUT", "180"))

# How long Gemini stays benched after a quota error when it does not say.
_DEFAULT_COOLDOWN = 90.0
_MAX_COOLDOWN = 3600.0

# Availability probe cache: an absent gateway must not cost a TCP connect per call.
_PROBE_TTL_OK = 300.0
_PROBE_TTL_FAIL = 60.0

_lock = threading.Lock()
_probe = {"ts": 0.0, "ok": False}
# Monotonic counters. run_desk snapshots these either side of a run to report
# which provider actually answered, without passing a collector through every
# agent function (the analysts and risk seats run on pool threads).
_stats = {"fallback_calls": 0, "fallback_failures": 0, "bench_events": 0}
# Per-scope bench state, so separate callers can hold separate views of the
# same upstream if they ever run on different keys.
_benched: dict = {}

_RETRY_DELAY_RE = re.compile(r"['\"]?retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s")


class RouterUnavailable(RuntimeError):
    """OmniRoute is disabled, not installed, or not answering."""


class AnswerCut(Exception):
    """The stream stopped before the model finished. The pieces already sent
    are real but incomplete, so they must not be saved or shown as whole."""


# --------------------------------------------------------------- run limit ---

# Vercel stops a function at 300 s without a word to the reader. A run of several
# model calls ends itself first, so each call gets only the time that is left.
RUN_SECONDS = 240.0
# Gemini refuses a limit under 10 s, and few answers arrive in less.
MIN_CALL_SECONDS = 10.0

_run_ends = contextvars.ContextVar("run_ends", default=None)


class OutOfTime(RuntimeError):
    """The run these model calls belong to has no time left."""


@contextmanager
def ends_at(moment: float | None):
    """Model calls inside this block, on this thread, stop at `moment` (time.monotonic)."""
    token = _run_ends.set(moment)
    try:
        yield
    finally:
        _run_ends.reset(token)


def time_left(most: float) -> float:
    """Seconds the next call may take, `most` at best. Raises OutOfTime when too few are left."""
    ends = _run_ends.get()
    if ends is None:
        return most
    left = ends - time.monotonic()
    if left < MIN_CALL_SECONDS:
        raise OutOfTime("The run is out of time.")
    return min(most, left)


def pause(seconds: float):
    """Wait before another try, unless the run would be over by then."""
    ends = _run_ends.get()
    if ends is not None and ends - time.monotonic() - seconds < MIN_CALL_SECONDS:
        raise OutOfTime("The run is out of time.")
    time.sleep(seconds)


# ------------------------------------------------------------- quota state ---

def parse_retry_delay(exc) -> float | None:
    """Seconds Gemini asked us to wait, from its own 429 payload.

    Gemini returns {"retryDelay": "52s"} inside the error details; honouring it
    beats guessing, and it is the difference between a 60s per-minute window and
    a multi-hour daily exhaustion.
    """
    match = _RETRY_DELAY_RE.search(str(exc))
    if not match:
        return None
    try:
        return max(0.0, min(_MAX_COOLDOWN, float(match.group(1))))
    except ValueError:
        return None


def bench_primary(scope: str, exc=None, seconds: float | None = None) -> float:
    """Mark the primary provider out of quota. Returns the epoch it comes back."""
    wait = seconds if seconds is not None else parse_retry_delay(exc)
    if wait is None:
        wait = _DEFAULT_COOLDOWN
    until = time.time() + max(1.0, min(_MAX_COOLDOWN, wait))
    with _lock:
        # Never shorten an existing bench: a later per-minute 429 must not
        # release a provider that a daily exhaustion parked for an hour.
        _benched[scope] = max(_benched.get(scope, 0.0), until)
        _stats["bench_events"] += 1
        return _benched[scope]


def primary_benched(scope: str) -> bool:
    with _lock:
        until = _benched.get(scope, 0.0)
    return time.time() < until


def bench_remaining(scope: str) -> float:
    with _lock:
        until = _benched.get(scope, 0.0)
    return max(0.0, until - time.time())


def clear_bench(scope: str):
    with _lock:
        _benched.pop(scope, None)


def counters() -> dict:
    with _lock:
        return dict(_stats)


# ------------------------------------------------------------ availability ---

def _headers() -> dict:
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"
    return headers


def is_available(force: bool = False) -> bool:
    """Is the local gateway up? Cached — a missing gateway is the common case."""
    if not ENABLED:
        return False
    now = time.time()
    with _lock:
        age = now - _probe["ts"]
        ttl = _PROBE_TTL_OK if _probe["ok"] else _PROBE_TTL_FAIL
        if not force and _probe["ts"] and age < ttl:
            return _probe["ok"]

    ok = False
    try:
        resp = requests.get(f"{BASE_URL}/models", headers=_headers(), timeout=4)
        # Any answered request proves the gateway is listening; a 401 means it
        # is up and wants a key, which is a configuration problem, not absence.
        ok = resp.status_code < 500
    except requests.RequestException:
        ok = False

    with _lock:
        _probe["ts"] = time.time()
        _probe["ok"] = ok
    return ok


# ------------------------------------------------------------------- call ---

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


def _strip_fence(text: str) -> str:
    """Unwrap a ```json fence.

    OmniRoute fans out across many models and not all of them honour
    response_format, so the fence Gemini's JSON mode never produces does show up
    here. Cheaper to strip than to lose the whole seat.
    """
    match = _FENCE_RE.match(text)
    return match.group(1) if match else text


def _hang_up(resp):
    """Wake a read that is waiting for bytes. Closing the answer from another thread wouldn't."""
    try:
        resp.raw.shutdown()
    except (ValueError, RuntimeError, OSError):
        pass  # it had ended by itself


@contextmanager
def _until(resp, moment: float | None):
    """Reading `resp` stops at `moment` (time.monotonic), whether bytes still come or
    not. The request's own limit can't do this, because it starts again with every byte."""
    if moment is None:
        yield
        return
    timer = threading.Timer(max(0.0, moment - time.monotonic()), _hang_up, (resp,))
    timer.daemon = True
    timer.start()
    try:
        yield timer
    finally:
        timer.cancel()


def _body(resp, until: float) -> str:
    """The whole answer, or requests.Timeout at `until` (time.monotonic)."""
    with resp, _until(resp, until):
        try:
            body = b"".join(resp.iter_content(1024))
        except requests.RequestException:
            if time.monotonic() < until:
                raise
        if time.monotonic() >= until:
            raise requests.Timeout("The answer took too long.")
    return body.decode("utf-8", "replace")


def _decode(text: str) -> dict:
    """Read one completion, whether the gateway honoured stream:false or not.

    Belt and braces: `stream: False` is set on every request, but OmniRoute
    fans out across many upstreams and a build that streams anyway would
    otherwise fail JSON parsing on the first `data:` frame. Reassembling the
    deltas costs a few lines and removes a whole class of silent failure.
    """
    text = text.lstrip()
    if not text.startswith("data:"):
        return json.loads(text)

    content, payload, finish = [], {}, None
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue  # ": x-omniroute-*" comment lines carry telemetry, not content
        chunk = line[5:].strip()
        if not chunk or chunk == "[DONE]":
            continue
        try:
            payload = json.loads(chunk)
        except json.JSONDecodeError:
            continue
        for choice in payload.get("choices") or []:
            finish = choice.get("finish_reason") or finish
            piece = (choice.get("delta") or {}).get("content")
            if isinstance(piece, str):
                content.append(piece)
    return {"choices": [{"message": {"content": "".join(content)}, "finish_reason": finish}]}


# The gateway's own upstreams have quotas too, and OmniRoute rotates providers
# between attempts — so a 429 from the gateway is usually worth another try,
# unlike a 429 from a single-provider API.
_CALL_ATTEMPTS = 3
_CALL_BACKOFF = 3.0
_GATEWAY_RETRY_CODES = (408, 429, 500, 502, 503, 504)


class FallbackFailed(RuntimeError):
    """The gateway was reachable but could not produce an answer.

    Distinct from RouterUnavailable (gateway absent) so callers can tell
    "no fallback installed" apart from "the fallback itself failed", and never
    misattribute the latter to the primary provider.
    """


def call_json(prompt: str, model: str | None = None, timeout: float | None = None) -> dict:
    """One JSON-mode turn through OmniRoute's OpenAI-compatible endpoint.

    Raises RouterUnavailable when the gateway is off or unreachable, so callers
    can fall back to their existing behaviour. Raises FallbackFailed when the
    gateway answered but could not deliver, after exhausting its own retries.
    """
    return _complete([{"role": "user", "content": prompt}], True, model, timeout)


def call_chat(messages: list, model: str | None = None, timeout: float | None = None) -> str:
    """One plain-text turn over a system/user/assistant history. Same errors as
    call_json, and AnswerCut when the model stopped before it finished."""
    return _complete(messages, False, model, timeout)


def _lines(resp):
    """The stream's lines, up to where the connection dropped if it did."""
    try:
        yield from resp.iter_lines()
    except requests.RequestException:
        return


def stream_chat(messages: list, model: str | None = None, timeout: float | None = None,
                ends: float | None = None):
    """call_chat, yielded piece by piece as the gateway writes it.

    Raises RouterUnavailable or FallbackFailed before the first piece, as
    call_chat does, so the caller can still fall back. No retries: a half-sent
    answer can't be taken back, so an error after the first piece ends it.
    Raises AnswerCut after the last piece when the answer didn't finish: the
    connection dropped, the model ran out of length or was filtered, or `ends`
    (time.monotonic) came. `ends` is passed in, because each piece of a
    streamed reply runs in its own context, where ends_at isn't seen.
    """
    if not ENABLED:
        raise RouterUnavailable("OmniRoute fallback is disabled (OMNIROUTE_ENABLED=0).")
    if not is_available():
        raise RouterUnavailable(
            f"OmniRoute is not answering at {BASE_URL}. Start it with `omniroute start`.")
    payload = {"model": model or MODEL, "messages": messages, "stream": True}
    if REASONING_EFFORT:
        payload["reasoning_effort"] = REASONING_EFFORT
    with ends_at(ends):
        wait = time_left(timeout or REQUEST_TIMEOUT)
    first_word_by = time.monotonic() + wait
    try:
        resp = requests.post(f"{BASE_URL}/chat/completions", json=payload, headers=_headers(),
                             timeout=wait, stream=True)
    except requests.RequestException as exc:
        with _lock:
            _probe["ts"] = 0.0
            _stats["fallback_failures"] += 1
        raise RouterUnavailable(f"OmniRoute request failed: {exc}") from exc

    if resp.status_code >= 400 or "text/event-stream" not in resp.headers.get("content-type", ""):
        # An error, or a gateway that ignored stream:true and sent one JSON body.
        try:
            text = _body(resp, first_word_by)
        except requests.RequestException as exc:
            raise RouterUnavailable(f"OmniRoute request failed: {exc}") from exc
        try:
            choice = (_decode(text).get("choices") or [{}])[0] if resp.status_code < 400 else {}
        except ValueError:  # a web page, such as a sign-in page in front of the gateway
            choice = {}
        content, finish = (choice.get("message") or {}).get("content"), choice.get("finish_reason")
        if not isinstance(content, str) or not content.strip():
            with _lock:
                _stats["fallback_failures"] += 1
            raise FallbackFailed(f"OmniRoute could not answer (HTTP {resp.status_code}: {text[:160]})")
        yield content.strip()
        if finish not in (None, "stop"):
            raise AnswerCut(f"The answer ended early (finish_reason {finish}).")
        return
    sent = done = False
    finish = None
    with resp, _until(resp, first_word_by) as no_word_yet, _until(resp, ends):
        for raw in _lines(resp):
            line = raw.decode("utf-8", "replace").strip()  # never requests' charset guess
            if not line.startswith("data:"):
                continue  # blank separators and ": keep-alive" comments
            chunk = line[5:].strip()
            if chunk == "[DONE]":
                done = True
                break
            try:
                frame = json.loads(chunk)
            except json.JSONDecodeError:
                continue
            if frame.get("error"):  # some upstreams report a failure as a data frame
                raise FallbackFailed(f"OmniRoute stream failed: {str(frame['error'])[:160]}")
            for choice in frame.get("choices") or []:
                finish = choice.get("finish_reason") or finish
                piece = (choice.get("delta") or {}).get("content")
                if isinstance(piece, str) and piece:
                    sent = True
                    no_word_yet.cancel()
                    yield piece
    if not sent:
        if time.monotonic() >= first_word_by:
            raise RouterUnavailable(f"OmniRoute kept the connection open for {wait:.0f} s without an answer.")
        raise FallbackFailed("OmniRoute sent an empty answer.")
    with _lock:
        _stats["fallback_calls"] += 1
    if finish != "stop" and (finish or not done):
        raise AnswerCut(f"The stream ended early (finish_reason {finish}).")


def _complete(messages: list, json_mode: bool, model: str | None, timeout: float | None):
    if not ENABLED:
        raise RouterUnavailable("OmniRoute fallback is disabled (OMNIROUTE_ENABLED=0).")
    if not is_available():
        raise RouterUnavailable(
            f"OmniRoute is not answering at {BASE_URL}. Start it with `omniroute start`.")

    payload = {
        "model": model or MODEL,
        "messages": messages,
        # OmniRoute streams by default even when the client did not ask, which
        # yields SSE frames where an OpenAI client expects one JSON object.
        # The desk wants a whole answer per seat, so opt out explicitly.
        "stream": False,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    if REASONING_EFFORT:
        payload["reasoning_effort"] = REASONING_EFFORT
    delay = _CALL_BACKOFF
    last = "unknown error"
    for attempt in range(_CALL_ATTEMPTS):
        wait = time_left(timeout or REQUEST_TIMEOUT)
        until = time.monotonic() + wait
        try:
            resp = requests.post(f"{BASE_URL}/chat/completions", json=payload, headers=_headers(),
                                 timeout=wait, stream=True)
            text = _body(resp, until)
        except requests.RequestException as exc:
            time_left(0)  # cut short by the run's own limit, which says nothing about the gateway
            # A gateway that just went away should be re-probed, not trusted. One that
            # hung can still answer a probe, so it counts as down for a minute, or a
            # desk run would wait on it again at every stage.
            hung = isinstance(exc, requests.Timeout)
            with _lock:
                _probe.update({"ts": time.time(), "ok": False} if hung else {"ts": 0.0})
                _stats["fallback_failures"] += 1
            raise RouterUnavailable(f"OmniRoute request failed: {exc}") from exc

        if resp.status_code >= 400:
            last = f"HTTP {resp.status_code}: {text[:160]}"
            if resp.status_code in _GATEWAY_RETRY_CODES and attempt < _CALL_ATTEMPTS - 1:
                pause(delay)
                delay *= 2
                continue
            break

        try:
            choices = _decode(text).get("choices") or []
            if not choices:
                raise ValueError("no choices in the response")
            content = (choices[0].get("message") or {}).get("content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError("empty message content")
            parsed = json.loads(_strip_fence(content)) if json_mode else content.strip()
            if json_mode and not isinstance(parsed, dict):
                raise ValueError("non-object JSON payload")
        except (ValueError, json.JSONDecodeError) as exc:
            # A different upstream on the next attempt may well format correctly.
            last = f"unusable response: {exc}"
            if attempt < _CALL_ATTEMPTS - 1:
                pause(delay)
                delay *= 2
                continue
            break

        with _lock:
            _stats["fallback_calls"] += 1
        finish = choices[0].get("finish_reason")
        if not json_mode and finish not in (None, "stop"):
            raise AnswerCut(f"The answer ended early (finish_reason {finish}).")
        return parsed

    with _lock:
        _stats["fallback_failures"] += 1
    raise FallbackFailed(f"OmniRoute could not answer ({last})")


def status() -> dict:
    """Diagnostic snapshot for the /api/agents/routing route."""
    return {
        "enabled": ENABLED,
        "primary": PRIMARY,
        "base_url": BASE_URL,
        "model": MODEL,
        "has_key": bool(API_KEY),
        "available": is_available(),
        "benched": {scope: round(bench_remaining(scope), 1) for scope in list(_benched)},
        "counters": counters(),
    }
