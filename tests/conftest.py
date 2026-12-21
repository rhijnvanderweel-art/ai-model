"""Shared test helpers: a fake OpenAI-compatible model server and a running Muse engine."""

from __future__ import annotations

import http.client
import json
import select
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.server import Engine, start_server  # noqa: E402
from engine.settings import DEFAULTS, deep_merge  # noqa: E402

API_KEY = "muse-test-key-123"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class FakeBackend:
    """Pretends to be KoboldCpp: records every request and answers with a canned reply."""

    def __init__(self):
        self.requests: list[dict] = []  # the replies Muse asked for
        self.plan_requests: list[dict] = []  # the private planning requests, kept apart
        self.plan_reply = "Just happened: the door opened.\nSpotlight: Mara, startled.\nEnd on: her look."
        self.plan_think_seconds = 0.0
        self.aborts: list[dict] = []
        self.token_counts: list[dict] = []
        self.reply = "She sets the cup down. \"You're late.\" A pause. \"Again.\""
        self.finish_reason = "stop"
        self.status = 200
        self.error_body = b'{"error": {"message": "model exploded"}}'
        self.json_even_when_streaming = False
        self.chunk_delay = 0.0
        self.think_seconds = 0.0  # silence before answering, like a slow PC (or a queued request)
        self.hangups = 0  # times Muse hung up while the model was still thinking
        self.token_count_value = None  # None = derive from text length
        backend = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def _think(self, seconds: float | None = None) -> bool:
                """Stay silent for a while. Like KoboldCpp, notice if Muse hangs up meanwhile."""
                deadline = time.time() + (backend.think_seconds if seconds is None else seconds)
                while time.time() < deadline:
                    readable, _, _ = select.select([self.connection], [], [], 0.02)
                    if readable:
                        try:
                            gone = self.connection.recv(1, socket.MSG_PEEK) == b""
                        except OSError:
                            gone = True
                        if gone:
                            backend.hangups += 1
                            self.close_connection = True
                            return False
                return True

            def _json(self, status, obj):
                data = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if self.path.endswith("/api/extra/abort"):
                    backend.aborts.append(body)
                    return self._json(200, {"success": "true"})
                if self.path.endswith("/api/extra/tokencount"):
                    backend.token_counts.append(body)
                    text = json.dumps(body.get("messages", body.get("prompt", "")))
                    value = backend.token_count_value or len(text) // 4
                    return self._json(200, {"value": value})
                messages = body.get("messages") or [{}]
                if any("Don't write the reply yet" in str(m.get("content", "")) for m in messages):
                    backend.plan_requests.append(body)
                    if backend.plan_think_seconds and not self._think(backend.plan_think_seconds):
                        return
                    if backend.status != 200:
                        return self._json(backend.status, json.loads(backend.error_body))
                    plan = backend.plan_reply
                    started = str(messages[-1].get("content", "")) if messages[-1].get("role") == "assistant" else ""
                    if started and plan.startswith(started):  # like KoboldCpp: only the rest of a started answer
                        plan = plan[len(started):]
                    return self._json(200, {"choices": [{"index": 0, "finish_reason": "stop",
                                                         "message": {"role": "assistant", "content": plan}}]})
                backend.requests.append(body)
                if backend.think_seconds and not self._think():
                    return
                if backend.status != 200:
                    self.send_response(backend.status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(backend.error_body)))
                    self.end_headers()
                    self.wfile.write(backend.error_body)
                    return
                if body.get("stream") and not backend.json_even_when_streaming:
                    # Like KoboldCpp: SSE without a content length, keep-alive header.
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    words = backend.reply.split(" ")
                    try:
                        for i, word in enumerate(words):
                            piece = word if i == 0 else " " + word
                            event = {"id": "x", "object": "chat.completion.chunk", "choices": [
                                {"index": 0, "delta": {"content": piece}, "finish_reason": None}]}
                            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                            self.wfile.flush()
                            if backend.chunk_delay:
                                time.sleep(backend.chunk_delay)
                        end = {"id": "x", "object": "chat.completion.chunk", "choices": [
                            {"index": 0, "delta": {}, "finish_reason": backend.finish_reason}]}
                        self.wfile.write(f"data: {json.dumps(end)}\n\ndata: [DONE]\n\n".encode())
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    self.close_connection = True
                    return
                self._json(200, {
                    "id": "chatcmpl-1", "object": "chat.completion", "model": "koboldcpp/test",
                    "choices": [{"index": 0, "finish_reason": backend.finish_reason,
                                 "message": {"role": "assistant", "content": backend.reply}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                })

        self.port = free_port()
        self.server = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.port}/v1/chat/completions"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def backend():
    fake = FakeBackend()
    yield fake
    fake.close()


class MuseUnderTest:
    def __init__(self, settings: dict, root: Path):
        self.logs: list[str] = []
        self.engine = Engine(settings, root, log=self.logs.append)
        self.port = free_port()
        self.server, _ = start_server(self.engine, "127.0.0.1", self.port)

    def request(self, method, path, body=None, headers=None, raw_body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        hdrs = {"Content-Type": "application/json"}
        hdrs.update(headers or {})
        data = raw_body if raw_body is not None else (json.dumps(body).encode() if body is not None else None)
        conn.request(method, path, body=data, headers=hdrs)
        resp = conn.getresponse()
        payload = resp.read()
        conn.close()
        return resp, payload

    def chat(self, body, key=API_KEY, path="/v1/chat/completions"):
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        served = self.engine.requests_served
        resp, payload = self.request("POST", path, body, headers)
        if resp.status == 200:
            # Logging/saving happens just after the last byte is sent; wait for it.
            deadline = time.time() + 5
            while self.engine.requests_served <= served and time.time() < deadline:
                time.sleep(0.01)
        return resp, payload

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def make_muse(tmp_path, backend):
    started: list[MuseUnderTest] = []

    def factory(**overrides) -> MuseUnderTest:
        (tmp_path / "lorebooks").mkdir(exist_ok=True)
        settings = deep_merge(DEFAULTS, {
            "backend": {"url": backend.url, "type": "koboldcpp"},
            "server": {"api_key": API_KEY},
            "roleplay": {
                "director_prompt": str(ROOT / "prompts" / "director.md"),
                "reminder": str(ROOT / "prompts" / "reminder.md"),
                "banned_phrases": str(ROOT / "prompts" / "banned_phrases.txt"),
                "lorebooks_folder": str(tmp_path / "lorebooks"),
                "chats_folder": str(tmp_path / "chats"),
                "planner_prompt": str(ROOT / "prompts" / "planner.md"),
                # Most tests look at the reply request alone; the planning tests switch this on.
                "plan_scenes": False,
            },
        })
        settings = deep_merge(settings, overrides)
        muse = MuseUnderTest(settings, tmp_path)
        started.append(muse)
        return muse

    yield factory
    for muse in started:
        muse.close()


def janitor_body(user_text="*I push the door open.* Hey. Sorry I'm late.", **extra):
    """Roughly what Janitor AI sends: card as system, the bot's greeting, then the chat."""
    body = {
        "model": "muse",
        "messages": [
            {"role": "system", "content": "Mara's Persona: a tired barista who hides her kindness behind sarcasm."},
            {"role": "assistant", "content": "*The café is empty except for Mara, wiping the same spot on the counter.*"},
            {"role": "user", "content": user_text},
        ],
        "temperature": 0.8,
        "max_tokens": 300,
    }
    body.update(extra)
    return body


def read_sse(payload: bytes) -> tuple[str, list[str]]:
    """Return (joined content, raw data lines) from an SSE body."""
    text, datas = [], []
    for line in payload.decode().splitlines():
        if line.startswith("data:"):
            data = line[5:].strip()
            datas.append(data)
            if data != "[DONE]":
                for choice in json.loads(data).get("choices", []):
                    text.append((choice.get("delta") or {}).get("content") or "")
    return "".join(text), datas
