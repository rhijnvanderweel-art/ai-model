"""The Muse server: an OpenAI-compatible chat endpoint for Janitor AI.

Janitor AI  --(your API key)-->  Muse (this file)  -->  KoboldCpp / any OpenAI-compatible model

Muse checks the API key, turns Janitor's messages into a carefully built roleplay prompt
(see prompting.py), adds canon notes from your lorebooks, adds sampler settings Janitor
doesn't offer, and streams the reply back. Only the Python standard library is used.
"""

from __future__ import annotations

import hmac
import html
import http.client
import json
import os
import queue
import re
import socket
import sys
import threading
import time
import traceback
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from . import __version__
from .chatlog import ChatLogger
from .lorebook import LoreLibrary, format_lore
from .prompting import assemble, chat_texts_for_scan, clean_messages, estimate_tokens
from .settings import resolve_path

MAX_BODY_BYTES = 32 * 1024 * 1024
CLIENT_GONE = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, socket.timeout)
# Cloudflare (the free public link) drops a request that stays silent for about 100 seconds,
# and a big reply on a modest PC can take minutes. So while the model works, Muse sends a
# small "still here" signal this often. Padded so proxies pass it on at once.
KEEPALIVE_SECONDS = 15.0
SSE_KEEPALIVE = b": keep-alive" + b" " * 2035 + b"\n\n"  # an SSE comment: chat apps ignore it
JSON_KEEPALIVE = b" " * 2047 + b"\n"  # spaces before a JSON reply are still valid JSON
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_PLAN_TAGS = re.compile(r"</?\s*(?:plan|think|thinking|outline)\s*>", re.IGNORECASE)
# A "Label:" at the start of a line in the planner prompt (one to four words), such as "Beats:".
_PLAN_LABEL = re.compile(r"^[ \t]*(?:[-*\u2022]|\d+[.)])?[ \t]*([A-Za-z][A-Za-z']*(?: [A-Za-z']+){0,3})[ \t]*:", re.MULTILINE)
_SENTENCE_END = re.compile(r"[.!?\u2026~][\"'\u201d\u2019*_)\]]*(?=\s|$)")


class BadRequest(Exception):
    pass


class BackendError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class TextFile:
    """A prompt file that is re-read whenever you save changes to it."""

    def __init__(self, path: Path | None):
        self.path = path
        self._mtime: int | None = None
        self._text = ""

    def get(self) -> str:
        if not self.path:
            return ""
        try:
            mtime = self.path.stat().st_mtime_ns
        except OSError:
            return ""
        if mtime != self._mtime:
            self._text = _COMMENT.sub("", self.path.read_text(encoding="utf-8")).strip()
            self._mtime = mtime
        return self._text


def clean_plan(text: str, limit: int = 2500) -> str:
    """Tidy the model's private plan: drop tags and code fences, cap the length."""
    text = _PLAN_TAGS.sub("", text or "").strip().strip("`").strip()
    return text[:limit].rstrip()


def plan_labels(planner: str) -> list[str]:
    """The "Label:" lines of the planner prompt: the questions a real plan answers."""
    return [m.group(1) for m in _PLAN_LABEL.finditer(planner)]


def looks_like_plan(plan: str, labels: list[str]) -> bool:
    """False when the model wrote the scene itself instead of a plan (roleplay models sometimes do).

    A plan answers at least two of the planner's labels. A planner without labels accepts anything.
    """
    if len(labels) < 2:
        return bool(plan)
    text = re.sub(r"[*_#]", "", plan.lower())
    hits = sum(1 for label in {label.lower() for label in labels} if re.search(re.escape(label) + r"\s*:", text))
    return hits >= 2


def finish_plan(prefill: str, continuation: str) -> str:
    """Put the plan back together: Muse wrote its first label, the model wrote the rest."""
    text = clean_plan(continuation)
    if not text:
        return ""
    if not prefill or text.lower().lstrip("*_# ").startswith(prefill.lower()):
        return text
    return prefill + " " + text


def trim_incomplete_sentence(text: str) -> str:
    """Cut a reply that hit the token limit back to its last finished sentence."""
    stripped = text.rstrip()
    ends = [m.end() for m in _SENTENCE_END.finditer(stripped)]
    if not ends or ends[-1] == len(stripped):
        return text
    cut = ends[-1]
    if cut < len(stripped) * 0.4:
        return text
    return stripped[:cut]


def _positive_int(value: Any) -> int | None:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _openai_error(message: str, code: str = "error", type_: str = "invalid_request_error") -> dict:
    return {"error": {"message": message, "type": type_, "code": code}}


class Engine:
    def __init__(self, settings: dict[str, Any], root: Path, log: Callable[[str], None] = print):
        self.settings = settings
        self.root = root
        self.log = log
        rp = settings["roleplay"]
        self.director = TextFile(resolve_path(rp["director_prompt"], root))
        self.reminder = TextFile(resolve_path(rp["reminder"], root))
        self.planner = TextFile(resolve_path(rp.get("planner_prompt"), root))
        self.banned = TextFile(resolve_path(rp["banned_phrases"], root))
        self.lore = LoreLibrary(resolve_path(rp["lorebooks_folder"], root), log=log)
        chats = resolve_path(rp["chats_folder"], root)
        self.chatlog = ChatLogger(chats) if rp.get("save_chats_for_training") and chats else None
        backend = settings["backend"]
        self.backend_url = backend["url"]
        parts = urllib.parse.urlsplit(self.backend_url)
        self.backend_base = f"{parts.scheme}://{parts.netloc}"
        self.backend_type = str(backend.get("type", "koboldcpp")).lower()
        self.backend_timeout = float(backend.get("timeout_seconds", 900))
        self.api_key = settings["server"].get("api_key") or ""
        self.model_name = settings["server"].get("model_name") or "muse"
        self.context_size = int(settings["model"].get("context_size") or 8192)
        self.public_url = ""  # set by start.py once the tunnel is up
        self.requests_served = 0
        self.length_hint_shown = False
        self.keepalive_seconds = KEEPALIVE_SECONDS

    # ------------------------------------------------------------------ prompt building

    def banned_phrases(self) -> list[str]:
        lines = (line.strip() for line in self.banned.get().splitlines())
        return [line for line in lines if line and not line.startswith("#")]

    def count_tokens_exact(self, messages: list[dict[str, str]]) -> int | None:
        """Ask KoboldCpp for the exact size of the templated prompt (None if unavailable)."""
        if self.backend_type != "koboldcpp":
            return None
        try:
            status, data = self._post_small("/api/extra/tokencount", {"messages": messages}, timeout=20)
            value = int(json.loads(data).get("value", -1)) if status == 200 else -1
        except (OSError, ValueError, http.client.HTTPException):
            return None
        return value if value > 0 else None

    def prepare(self, body: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        rp = self.settings["roleplay"]
        messages = body.get("messages")
        if not isinstance(messages, list) or not clean_messages(messages):
            raise BadRequest("This request has no chat messages. Muse only answers chat requests.")

        # max_tokens is only a ceiling: the model ends a reply when the moment is done. A low
        # "Max new tokens" in Janitor AI would cut big scenes short (and the sentence trim below
        # would hide the cut), so by default it can raise the ceiling but not lower it.
        default_max = int(rp["default_max_tokens"])
        client_max = _positive_int(body.get("max_tokens")) or _positive_int(body.get("max_completion_tokens"))
        if client_max and (client_max >= default_max or rp.get("janitor_can_shorten_replies")):
            max_tokens = client_max
        else:
            max_tokens = default_max
        max_tokens = max(16, min(max_tokens, self.context_size // 2))

        card_text, recent = chat_texts_for_scan(messages, int(rp["lore_scan_depth"]))
        budget_chars = int(float(rp["lore_budget_tokens"]) * 3.5)
        selected = self.lore.select(card_text, recent, budget_chars) if budget_chars > 0 else []
        lore_text = format_lore(selected)

        director = self.director.get()
        reminder = self.reminder.get() if rp.get("use_reminder", True) else ""
        planner = self.planner.get() if rp.get("plan_scenes") else ""
        plan_tokens = max(32, int(rp.get("plan_max_tokens") or 340)) if planner else 0
        # Leave room for the private plan: it sits in the prompt while the reply is written. (The
        # planning instructions replace the reminder in the first pass; they only matter here if
        # they're longer than the reminder plus the reply.)
        plan_room = 0
        if planner:
            plan_room = plan_tokens + 40 + max(0, estimate_tokens(planner) - estimate_tokens(reminder) - max_tokens)
        budget = self.context_size - max_tokens - 64 - plan_room
        time_skips = bool(rp.get("notice_time_skips", True))
        final, stats = assemble(messages, director, reminder, lore_text, budget, time_skips=time_skips)
        if stats["prompt_tokens_estimate"] > budget * 0.75:
            exact = self.count_tokens_exact(final)
            if exact and exact > budget:
                ratio = exact / max(1, stats["prompt_tokens_estimate"]) * 1.03
                final, stats = assemble(
                    messages, director, reminder, lore_text, budget,
                    counter=lambda text: int(estimate_tokens(text) * ratio) + 1,
                    time_skips=time_skips,
                )
        if stats.get("time_skip"):
            self.log(f'  Time skip noticed ("{stats["time_skip"]}"): the reply starts at the new moment.')

        # The planning request: the same prompt (so KoboldCpp reuses its cache for the reply), with
        # the planner's instructions in place of the reminder. Not for "continue" requests.
        plan_messages = None
        if planner and final and final[-1]["role"] == "user":
            plan_messages = [dict(m) for m in final]
            content = plan_messages[-1]["content"]
            reminder_note = f"[System note: {reminder.strip()}]" if reminder.strip() else ""
            if reminder_note and content.endswith(reminder_note):
                content = content[: -len(reminder_note)].rstrip()
            plan_messages[-1]["content"] = content + "\n\n[System note: " + planner.strip() + "]"

        payload = {k: v for k, v in body.items() if k not in ("messages", "max_completion_tokens")}
        payload["messages"] = final
        payload["max_tokens"] = max_tokens
        backend_model = self.settings["backend"].get("model")
        if backend_model:
            payload["model"] = backend_model
        force = bool(self.settings.get("force_sampler"))
        for key, value in self.settings["sampler"].items():
            if force or payload.get(key) is None:
                payload[key] = value
        genkey = None
        if self.backend_type == "koboldcpp":
            if rp.get("anti_slop", True):
                extra = payload.get("banned_tokens") or []
                if isinstance(extra, str):
                    extra = [extra]
                payload["banned_tokens"] = list(dict.fromkeys(list(extra) + self.banned_phrases()))
            genkey = "MUSE" + uuid.uuid4().hex[:16].upper()
            payload["genkey"] = genkey
            payload.setdefault("trim_stop", True)

        plan_payload = None
        labels = plan_labels(planner) if plan_messages else []
        # KoboldCpp continues a started answer, so Muse writes the plan's first label itself: the
        # model then fills in a plan instead of jumping straight into the scene.
        prefill = labels[0] + ":" if labels and self.backend_type == "koboldcpp" else ""
        if plan_messages and prefill:
            plan_messages.append({"role": "assistant", "content": prefill})
        if plan_messages:
            plan_payload = dict(payload)
            plan_payload.update(
                messages=plan_messages, max_tokens=plan_tokens, stream=False,
                temperature=float(rp.get("plan_temperature", 0.6)), xtc_probability=0,
            )
            plan_payload.pop("stream_options", None)
            if genkey:
                plan_payload["genkey"] = "MUSE" + uuid.uuid4().hex[:16].upper()

        info = {
            "genkey": genkey,
            "plan_payload": plan_payload,
            "plan_genkey": plan_payload.get("genkey") if plan_payload else None,
            "plan_labels": labels,
            "plan_prefill": prefill,
            "lore": [f"{entry.name}" for _, entry in selected],
            "messages_in": len(messages),
            "dropped": stats["dropped_messages"],
            "trim": bool(rp.get("trim_incomplete_sentences", True)),
            "max_tokens": max_tokens,
        }
        return payload, info

    @staticmethod
    def apply_plan(payload: dict[str, Any], plan: str) -> None:
        """Hand the model its own plan, as a note right before it writes the reply."""
        note = ("[Your private plan for this reply. Follow it beat by beat, in order, and write it so the reader "
                "always knows what is happening. Never show or mention the plan:\n" + plan + "]")
        for msg in reversed(payload["messages"]):
            if msg["role"] == "user":
                msg["content"] = msg["content"].rstrip() + "\n\n" + note
                return

    # ------------------------------------------------------------------ backend calls

    def _connection(self, timeout: float) -> http.client.HTTPConnection:
        parts = urllib.parse.urlsplit(self.backend_url)
        cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        return cls(parts.hostname or "127.0.0.1", parts.port, timeout=timeout)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream, application/json"}
        key = self.settings["backend"].get("api_key")
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def _post_small(self, path: str, obj: dict[str, Any], timeout: float = 10) -> tuple[int, bytes]:
        conn = self._connection(timeout)
        try:
            conn.request("POST", path, body=json.dumps(obj).encode(), headers=self._headers())
            resp = conn.getresponse()
            return resp.status, resp.read()
        finally:
            conn.close()

    def abort(self, genkey: str | None) -> None:
        """Stop a reply the user no longer wants (they pressed stop or rerolled)."""
        if not genkey or self.backend_type != "koboldcpp":
            return

        def _go() -> None:
            try:
                self._post_small("/api/extra/abort", {"genkey": genkey}, timeout=5)
            except (OSError, http.client.HTTPException):
                pass

        threading.Thread(target=_go, daemon=True).start()

    def new_backend_connection(self) -> http.client.HTTPConnection:
        return self._connection(self.backend_timeout)

    def open_backend(
        self, payload: dict[str, Any], conn: http.client.HTTPConnection | None = None
    ) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
        parts = urllib.parse.urlsplit(self.backend_url)
        path = parts.path or "/v1/chat/completions"
        if parts.query:
            path += "?" + parts.query
        conn = conn or self.new_backend_connection()
        try:
            conn.request("POST", path, body=json.dumps(payload).encode(), headers=self._headers())
            return conn, conn.getresponse()
        except (ConnectionRefusedError, socket.gaierror) as exc:
            conn.close()
            raise BackendError(
                503,
                "Muse can't reach the model right now. If you just started Muse, the model may "
                "still be loading: wait for the READY message in the Muse window and try again.",
            ) from exc
        except socket.timeout as exc:
            conn.close()
            raise BackendError(504, "The model took too long to answer.") from exc
        except OSError as exc:
            conn.close()
            raise BackendError(502, f"Muse lost the connection to the model: {exc}") from exc

    # ------------------------------------------------------------------ bookkeeping

    def finish(self, body: dict[str, Any], info: dict[str, Any], reply: str, started: float) -> None:
        seconds = time.time() - started
        words = len(reply.split())
        bits = [f"{info['messages_in']} messages"]
        if info["lore"]:
            shown = ", ".join(info["lore"][:4]) + (" ..." if len(info["lore"]) > 4 else "")
            bits.append(f"lore: {shown}")
        if info["dropped"]:
            bits.append(f"{info['dropped']} oldest left out to fit memory")
        if info.get("hit_limit"):
            bits.append(f"cut off at the {info.get('max_tokens')}-token limit")
        status = (
            "stopped early: Janitor AI hung up (you pressed stop or reroll, or the connection dropped)"
            if info.get("client_gone") else f"{words} words in {seconds:.1f}s"
        )
        self.log(f"[{time.strftime('%H:%M:%S')}] Reply {status}  ({'; '.join(bits)})")
        if info.get("hit_limit") and not self.length_hint_shown:
            self.length_hint_shown = True
            self.log("  This reply ran into the length limit, so it ends earlier than the model wanted. "
                     f"For more room, set \"default_max_tokens\" in settings.json higher than {info.get('max_tokens')} "
                     "and restart Muse.")
        if self.chatlog and reply.strip() and not info.get("client_gone"):
            try:
                self.chatlog.save(clean_messages(body.get("messages")), reply)
            except OSError as exc:
                self.log(f"  ! Could not save chat for training: {exc}")
        self.requests_served += 1


class BackendCall:
    """One request to the model, run in a helper thread.

    Meanwhile the request thread keeps Janitor's connection alive (see KEEPALIVE_SECONDS).
    Events arrive in order: ("whole", status, content_type, body) for a complete answer, or
    ("open",), ("line", bytes)..., ("end",) for a stream, or ("error", BackendError).
    """

    def __init__(self, engine: Engine, payload: dict[str, Any], stream: bool):
        self.events: queue.Queue = queue.Queue()
        self.conn = engine.new_backend_connection()
        self._closed = threading.Event()
        self.thread = threading.Thread(
            target=self._run, args=(engine, payload, stream), name="muse-model-call", daemon=True
        )
        self.thread.start()

    def _run(self, engine: Engine, payload: dict[str, Any], stream: bool) -> None:
        try:
            _, resp = engine.open_backend(payload, self.conn)
            if self._closed.is_set():
                return
            content_type = resp.getheader("Content-Type") or ""
            if stream and resp.status == 200 and "text/event-stream" in content_type:
                self.events.put(("open",))
                while not self._closed.is_set():
                    line = resp.readline()
                    if not line:
                        break
                    self.events.put(("line", line))
                self.events.put(("end",))
            else:
                self.events.put(("whole", resp.status, content_type, resp.read()))
        except BackendError as exc:
            if not self._closed.is_set():
                self.events.put(("error", exc))
        except socket.timeout:
            if not self._closed.is_set():
                self.events.put(("error", BackendError(504, "The model took too long to answer.")))
        except (OSError, ValueError, http.client.HTTPException) as exc:
            if not self._closed.is_set():
                self.events.put(("error", BackendError(502, f"Muse lost the connection to the model: {exc}")))
        finally:
            self.conn.close()

    def next_event(self, timeout: float) -> tuple | None:
        """The model's next event, or None if it stayed quiet for `timeout` seconds."""
        try:
            return self.events.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self) -> None:
        """Hang up on the model. KoboldCpp notices and stops writing a reply nobody will read,
        so the next message doesn't have to wait behind it."""
        self._closed.set()
        sock = self.conn.sock
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


class MuseHandler(BaseHTTPRequestHandler):
    server_version = f"Muse/{__version__}"
    protocol_version = "HTTP/1.1"
    timeout = 600  # seconds an idle keep-alive connection may stay open

    @property
    def engine(self) -> Engine:
        return self.server.engine  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - silence default logs
        pass

    # ------------------------------------------------------------------ helpers

    def _cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-API-Key, Api-Key, Accept")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Max-Age", "86400")

    def _send_bytes(self, status: int, data: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if self.close_connection:
            self.send_header("Connection", "close")
        self._cors()
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def send_json(self, status: int, obj: Any) -> None:
        self._send_bytes(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def send_error_json(self, status: int, message: str, code: str = "error") -> None:
        type_ = "authentication_error" if status == 401 else ("server_error" if status >= 500 else "invalid_request_error")
        if self.command == "POST" and not getattr(self, "_body_read", False):
            # The request body is still unread on the socket; reusing this connection would
            # make the server read it as the next request. Close it instead.
            self.close_connection = True
        self.send_json(status, _openai_error(message, code, type_))

    def start_chunked(self, content_type: str) -> None:
        """Send the 200 headers now and the body bit by bit (chunked)."""
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Transfer-Encoding", "chunked")
        self._cors()
        self.end_headers()
        self._committed = True

    def start_stream(self) -> None:
        self.start_chunked("text/event-stream; charset=utf-8")

    def report_error(self, status: int, message: str, code: str, stream: bool) -> None:
        """Send an error, even when the 200 headers already went out to keep the line alive."""
        if not getattr(self, "_committed", False):
            self.send_error_json(status, message, code)
            return
        error = json.dumps(_openai_error(message, code, "server_error"), ensure_ascii=False).encode("utf-8")
        try:
            if stream:
                self.write_chunk(b"data: " + error + b"\n\n")
                self.write_chunk(b"data: [DONE]\n\n")
            else:
                self.write_chunk(error)
            self.end_stream()
        except CLIENT_GONE:
            pass

    def wait_for_model(self, call: BackendCall, stream: bool) -> tuple:
        """Wait for the model's next event. While it's quiet, keep Janitor's connection alive:
        after the first quiet interval the 200 headers go out, then a keep-alive each interval.
        (A quick error still gets its real status, because nothing has been sent yet.)"""
        while True:
            event = call.next_event(self.engine.keepalive_seconds)
            if event is not None:
                return event
            if not self._committed:
                self.start_chunked("text/event-stream; charset=utf-8" if stream else "application/json; charset=utf-8")
            self.write_chunk(SSE_KEEPALIVE if stream else JSON_KEEPALIVE)

    def write_chunk(self, data: bytes) -> None:
        if data:
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
            self.wfile.flush()

    def end_stream(self) -> None:
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def read_body(self) -> bytes:
        if "chunked" in self.headers.get("Transfer-Encoding", "").lower():
            chunks, total = [], 0
            while True:
                size_line = self.rfile.readline(65537)
                if not size_line:
                    raise BadRequest("The request body ended too early.")
                size = int(size_line.split(b";")[0].strip() or b"0", 16)
                if size == 0:
                    while self.rfile.readline(65537) not in (b"\r\n", b"\n", b""):
                        pass
                    break
                total += size
                if total > MAX_BODY_BYTES:
                    raise BadRequest("The request is too large.")
                chunks.append(self.rfile.read(size))
                self.rfile.readline()
            return b"".join(chunks)
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY_BYTES:
            raise BadRequest("The request is too large.")
        return self.rfile.read(length) if length > 0 else b""

    def authorized(self) -> bool:
        expected = self.engine.api_key
        if not expected:
            return True
        auth = self.headers.get("Authorization", "").strip()
        supplied = auth[7:].strip() if auth.lower().startswith("bearer ") else auth
        supplied = supplied or self.headers.get("X-API-Key", "") or self.headers.get("Api-Key", "")
        return bool(supplied) and hmac.compare_digest(supplied.strip().encode(), expected.encode())

    def public_base_url(self) -> str:
        if self.engine.public_url:
            return self.engine.public_url
        host = self.headers.get("X-Forwarded-Host") or self.headers.get("Host") or "localhost"
        proto = self.headers.get("X-Forwarded-Proto") or ("https" if "trycloudflare.com" in host else "http")
        return f"{proto}://{host}"

    # ------------------------------------------------------------------ routes

    def do_OPTIONS(self) -> None:  # noqa: N802 - CORS preflight
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_HEAD(self) -> None:  # noqa: N802
        self.do_GET()

    def do_GET(self) -> None:  # noqa: N802
        path = urllib.parse.urlsplit(self.path).path.rstrip("/")
        if path.endswith("/health"):
            self.send_json(200, {"status": "ok", "name": "muse", "version": __version__})
        elif path.endswith("/models"):
            name = self.engine.model_name
            self.send_json(200, {"object": "list", "data": [
                {"id": name, "object": "model", "created": int(time.time()), "owned_by": "you"}
            ]})
        elif path in ("", "/v1") or path.endswith("/chat/completions"):
            # Someone opened the link in a browser: a handy test that the link works.
            if self.command == "GET":
                self.engine.log(f"[{time.strftime('%H:%M:%S')}] The link was just opened in a browser: it works!")
            url = html.escape(self.public_base_url() + "/v1/chat/completions")
            page = (
                "<!doctype html><meta charset=utf-8><title>Muse is running</title>"
                "<body style='font-family:system-ui;max-width:40em;margin:3em auto;line-height:1.6'>"
                "<h1>Muse is running &#10003;</h1><p>This link works! In Janitor AI, use this as "
                f"the <b>Proxy URL</b>:</p><pre style='background:#eee;padding:1em'>{url}</pre>"
                "<p>The <b>API key</b> is shown in the Muse window on your PC.</p>"
                "<p><b>Janitor AI still shows an error?</b> It's probably still using an older link. In "
                "API Settings &gt; Proxy, paste this link into your Muse config, click that config's own "
                "<b>Save</b> button, make sure Muse is the active config, click <b>Save</b> at the bottom, "
                "and refresh the page.</p></body>"
            )
            self._send_bytes(200, page.encode(), "text/html; charset=utf-8")
        else:
            self.send_error_json(404, "Nothing here. Janitor AI should use the /v1/chat/completions address.", "not_found")

    def do_POST(self) -> None:  # noqa: N802
        self._body_read = False
        self._committed = False
        path = urllib.parse.urlsplit(self.path).path.rstrip("/")
        is_chat = path.endswith("/chat/completions") or path in ("", "/v1")
        if not is_chat:
            self.engine.log(f"[{time.strftime('%H:%M:%S')}] ! A request came in for \"{path or '/'}\", which isn't Muse's "
                            "chat address. The Proxy URL in Janitor AI should end with /v1/chat/completions")
            self.send_error_json(
                404,
                "Muse only answers chat requests. Make sure the Proxy URL in Janitor AI ends with "
                "/v1/chat/completions",
                "not_found",
            )
            return
        if not self.authorized():
            self.engine.log(f"[{time.strftime('%H:%M:%S')}] ! A message came in with a wrong or missing API key, so Muse "
                            "refused it. Copy the API key from this window into Janitor AI's API key field.")
            self.send_error_json(
                401,
                "Wrong or missing API key. Copy the API key shown in the Muse window on your PC "
                "into Janitor AI's API Key field.",
                "invalid_api_key",
            )
            return
        try:
            raw = self.read_body()
            self._body_read = True
            body = json.loads(raw.decode("utf-8") or "{}")
            if not isinstance(body, dict):
                raise BadRequest("The request body must be a JSON object.")
            # Say so right away: on a slow PC a reply can take minutes, and silence looks like
            # nothing arrived.
            self.engine.log(f"[{time.strftime('%H:%M:%S')}] Message received from Janitor AI. Writing a reply...")
            payload, info = self.engine.prepare(body)
        except (BadRequest, ValueError, UnicodeDecodeError) as exc:
            message = str(exc) if isinstance(exc, BadRequest) else f"Could not read the request: {exc}"
            self.engine.log(f"[{time.strftime('%H:%M:%S')}] ! Refused a request Muse couldn't use: {message}")
            self.send_error_json(400, message, "bad_request")
            return

        started = time.time()
        try:
            if info.get("plan_payload"):
                info["stage"] = "plan"
                if not self._plan(payload, info, stream=bool(body.get("stream"))):
                    return
            info["stage"] = "write"
            if body.get("stream"):
                reply = self._stream(payload, info)
            else:
                reply = self._complete(payload, info)
        except BackendError as exc:
            self.engine.log(f"[{time.strftime('%H:%M:%S')}] ! {exc}")
            self.report_error(exc.status, str(exc), "backend_unavailable", stream=bool(body.get("stream")))
            return
        except CLIENT_GONE:
            info["client_gone"] = True
            # Stop only what the model is busy with: the plan, or the reply itself. (KoboldCpp keeps
            # one stop request for a queued job, so a second one would overwrite the first.)
            self.engine.abort(info.get("plan_genkey") if info.get("stage") == "plan" else info.get("genkey"))
            reply = ""
        if reply is not None:
            self.engine.finish(body, info, reply, started)

    # ------------------------------------------------------------------ generation

    def _relay_backend_error(self, status: int, data: bytes, stream: bool) -> None:
        message = data.decode("utf-8", "replace").strip()
        try:
            obj = json.loads(message)
            err = obj.get("error", obj) if isinstance(obj, dict) else obj
            message = err.get("message", message) if isinstance(err, dict) else str(err)
        except ValueError:
            pass
        self.engine.log(f"[{time.strftime('%H:%M:%S')}] ! The model server returned an error ({status}): {message[:300]}")
        self.report_error(status if status >= 400 else 502, f"The model server said: {message[:1000]}",
                          "backend_error", stream)

    def _plan(self, payload: dict[str, Any], info: dict[str, Any], stream: bool) -> bool:
        """Let the model plan the reply privately, then give it the plan.

        Returns False if an error was already sent to Janitor AI (so there is nothing to write).
        """
        began = time.time()
        call = BackendCall(self.engine, info["plan_payload"], stream=False)
        try:
            event = self.wait_for_model(call, stream)
        finally:
            call.close()
        if event[0] == "error":
            raise event[1]
        _, status, _, data = event
        if status != 200:
            self._relay_backend_error(status, data, stream)
            return False
        try:
            content = json.loads(data)["choices"][0]["message"].get("content") or ""
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            content = ""
        plan = finish_plan(info.get("plan_prefill") or "", content)
        if plan and looks_like_plan(plan, info.get("plan_labels") or []):
            self.engine.apply_plan(payload, plan)
            info["planned"] = True
            self.engine.log(f"  Planned the scene in {time.time() - began:.0f}s. Now writing it...")
            if self.engine.settings["roleplay"].get("show_plans"):
                self.engine.log("\n".join("    | " + line for line in plan.splitlines() if line.strip()))
        elif plan:
            self.engine.log("  ! The model wrote the scene instead of a plan, so it writes the reply without one.")
        else:
            self.engine.log("  ! The model didn't make a plan this time, so it writes the reply without one.")
        return True

    def _complete(self, payload: dict[str, Any], info: dict[str, Any]) -> str | None:
        payload["stream"] = False
        call = BackendCall(self.engine, payload, stream=False)
        try:
            event = self.wait_for_model(call, stream=False)
        finally:
            call.close()
        if event[0] == "error":
            raise event[1]
        _, status, _, data = event
        if status != 200:
            self._relay_backend_error(status, data, stream=False)
            return None
        try:
            obj = json.loads(data)
            choice = obj["choices"][0]
            message = choice.setdefault("message", {"role": "assistant", "content": ""})
            text = message.get("content") or ""
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            self.report_error(502, "The model server sent a reply Muse could not read.", "backend_error", stream=False)
            return None
        if choice.get("finish_reason") == "length":
            info["hit_limit"] = True
            if info["trim"]:
                text = trim_incomplete_sentence(text)
                message["content"] = text
        out = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        if self._committed:
            self.write_chunk(out)
            self.end_stream()
        else:
            self._send_bytes(200, out, "application/json; charset=utf-8")
        return text

    def _stream(self, payload: dict[str, Any], info: dict[str, Any]) -> str | None:
        payload["stream"] = True
        call = BackendCall(self.engine, payload, stream=True)
        try:
            parts: list[str] = []
            saw_done = False
            while True:
                event = self.wait_for_model(call, stream=True)
                kind = event[0]
                if kind == "error":
                    raise event[1]
                if kind == "whole":
                    _, status, _, data = event
                    if status != 200:
                        self._relay_backend_error(status, data, stream=True)
                        return None
                    return self._fake_stream(data, info)
                if kind == "open":
                    if not self._committed:
                        self.start_stream()
                    continue
                if kind == "end":
                    break
                line = event[1]
                stripped = line.strip()
                if stripped == b"data: [DONE]" or stripped == b"data:[DONE]":
                    saw_done = True
                    break
                self.write_chunk(line)
                if stripped.startswith(b"data:"):
                    try:
                        chunk = json.loads(stripped[5:].strip())
                        for choice in chunk.get("choices") or []:
                            piece = (choice.get("delta") or {}).get("content")
                            if piece:
                                parts.append(piece)
                            if choice.get("finish_reason") == "length":
                                info["hit_limit"] = True
                    except (ValueError, AttributeError, TypeError):
                        pass
            try:
                self.write_chunk(b"data: [DONE]\n\n")
                self.end_stream()
            except CLIENT_GONE:
                pass
            if not saw_done and not parts:
                self.engine.log(f"[{time.strftime('%H:%M:%S')}] ! The model stopped without answering.")
            return "".join(parts)
        finally:
            call.close()

    def _fake_stream(self, data: bytes, info: dict[str, Any]) -> str:
        """The backend ignored stream=true and sent a whole reply: stream it in one piece."""
        try:
            obj = json.loads(data)
            text = obj["choices"][0]["message"].get("content") or ""
            finish = obj["choices"][0].get("finish_reason") or "stop"
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            text, finish = "", "stop"
        if finish == "length":
            info["hit_limit"] = True
        created = int(time.time())
        name = self.engine.model_name
        if not self._committed:
            self.start_stream()
        for delta, reason in (({"role": "assistant", "content": text}, None), ({}, finish)):
            event = {"id": "chatcmpl-muse", "object": "chat.completion.chunk", "created": created,
                     "model": name, "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}
            self.write_chunk(b"data: " + json.dumps(event, ensure_ascii=False).encode("utf-8") + b"\n\n")
        self.write_chunk(b"data: [DONE]\n\n")
        self.end_stream()
        return text


class MuseServer(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows SO_REUSEADDR lets two programs share one port silently, so only use it elsewhere.
    allow_reuse_address = os.name != "nt"

    def __init__(self, address: tuple[str, int], engine: Engine):
        super().__init__(address, MuseHandler)
        self.engine = engine

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionError, TimeoutError, socket.timeout)):
            return  # someone hung up (closed the tab, pressed stop, network blip): nothing to report
        self.engine.log(f"[{time.strftime('%H:%M:%S')}] ! Unexpected problem while answering a request:\n"
                        + "".join(traceback.format_exception(*sys.exc_info())))


def start_server(engine: Engine, host: str, port: int) -> tuple[MuseServer, threading.Thread]:
    """Start Muse in a background thread. Returns the server (call .shutdown() to stop)."""
    server = MuseServer((host, port), engine)
    thread = threading.Thread(target=server.serve_forever, name="muse-server", daemon=True)
    thread.start()
    return server, thread
