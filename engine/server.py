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
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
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
        budget = self.context_size - max_tokens - 64
        final, stats = assemble(messages, director, reminder, lore_text, budget)
        if stats["prompt_tokens_estimate"] > budget * 0.75:
            exact = self.count_tokens_exact(final)
            if exact and exact > budget:
                ratio = exact / max(1, stats["prompt_tokens_estimate"]) * 1.03
                final, stats = assemble(
                    messages, director, reminder, lore_text, budget,
                    counter=lambda text: int(estimate_tokens(text) * ratio) + 1,
                )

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

        info = {
            "genkey": genkey,
            "lore": [f"{entry.name}" for _, entry in selected],
            "messages_in": len(messages),
            "dropped": stats["dropped_messages"],
            "trim": bool(rp.get("trim_incomplete_sentences", True)),
            "max_tokens": max_tokens,
        }
        return payload, info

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

    def open_backend(self, payload: dict[str, Any]) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
        parts = urllib.parse.urlsplit(self.backend_url)
        path = parts.path or "/v1/chat/completions"
        if parts.query:
            path += "?" + parts.query
        conn = self._connection(self.backend_timeout)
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
        status = "stopped early" if info.get("client_gone") else f"{words} words in {seconds:.1f}s"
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

    def start_stream(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Transfer-Encoding", "chunked")
        self._cors()
        self.end_headers()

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
        elif path in ("", "/v1"):
            url = html.escape(self.public_base_url() + "/v1/chat/completions")
            page = (
                "<!doctype html><meta charset=utf-8><title>Muse is running</title>"
                "<body style='font-family:system-ui;max-width:40em;margin:3em auto;line-height:1.6'>"
                "<h1>Muse is running</h1><p>Your roleplay model is online. In Janitor AI, use this as "
                f"the <b>Proxy URL</b>:</p><pre style='background:#eee;padding:1em'>{url}</pre>"
                "<p>The <b>API key</b> is shown in the Muse window on your PC.</p></body>"
            )
            self._send_bytes(200, page.encode(), "text/html; charset=utf-8")
        else:
            self.send_error_json(404, "Nothing here. Janitor AI should use the /v1/chat/completions address.", "not_found")

    def do_POST(self) -> None:  # noqa: N802
        self._body_read = False
        path = urllib.parse.urlsplit(self.path).path.rstrip("/")
        is_chat = path.endswith("/chat/completions") or path in ("", "/v1")
        if not is_chat:
            self.send_error_json(
                404,
                "Muse only answers chat requests. Make sure the Proxy URL in Janitor AI ends with "
                "/v1/chat/completions",
                "not_found",
            )
            return
        if not self.authorized():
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
            payload, info = self.engine.prepare(body)
        except (BadRequest, ValueError, UnicodeDecodeError) as exc:
            message = str(exc) if isinstance(exc, BadRequest) else f"Could not read the request: {exc}"
            self.send_error_json(400, message, "bad_request")
            return

        started = time.time()
        try:
            if body.get("stream"):
                reply = self._stream(payload, info)
            else:
                reply = self._complete(payload, info)
        except BackendError as exc:
            self.engine.log(f"[{time.strftime('%H:%M:%S')}] ! {exc}")
            self.send_error_json(exc.status, str(exc), "backend_unavailable")
            return
        except CLIENT_GONE:
            info["client_gone"] = True
            self.engine.abort(info.get("genkey"))
            reply = ""
        if reply is not None:
            self.engine.finish(body, info, reply, started)

    # ------------------------------------------------------------------ generation

    def _relay_backend_error(self, status: int, data: bytes) -> None:
        message = data.decode("utf-8", "replace").strip()
        try:
            obj = json.loads(message)
            err = obj.get("error", obj) if isinstance(obj, dict) else obj
            message = err.get("message", message) if isinstance(err, dict) else str(err)
        except ValueError:
            pass
        self.engine.log(f"[{time.strftime('%H:%M:%S')}] ! The model server returned an error ({status}): {message[:300]}")
        self.send_error_json(status if status >= 400 else 502, f"The model server said: {message[:1000]}", "backend_error")

    def _complete(self, payload: dict[str, Any], info: dict[str, Any]) -> str | None:
        payload["stream"] = False
        conn, resp = self.engine.open_backend(payload)
        try:
            data = resp.read()
        finally:
            conn.close()
        if resp.status != 200:
            self._relay_backend_error(resp.status, data)
            return None
        try:
            obj = json.loads(data)
            choice = obj["choices"][0]
            message = choice.setdefault("message", {"role": "assistant", "content": ""})
            text = message.get("content") or ""
        except (ValueError, KeyError, IndexError, TypeError):
            self.send_error_json(502, "The model server sent a reply Muse could not read.", "backend_error")
            return None
        if choice.get("finish_reason") == "length":
            info["hit_limit"] = True
            if info["trim"]:
                text = trim_incomplete_sentence(text)
                message["content"] = text
        self.send_json(200, obj)
        return text

    def _stream(self, payload: dict[str, Any], info: dict[str, Any]) -> str | None:
        payload["stream"] = True
        conn, resp = self.engine.open_backend(payload)
        try:
            if resp.status != 200:
                self._relay_backend_error(resp.status, resp.read())
                return None
            if "text/event-stream" not in (resp.getheader("Content-Type") or ""):
                return self._fake_stream(resp.read(), info)

            self.start_stream()
            parts: list[str] = []
            saw_done = False
            while True:
                line = resp.readline()
                if not line:
                    break
                stripped = line.strip()
                if stripped == b"data: [DONE]" or stripped == b"data:[DONE]":
                    saw_done = True
                    break
                try:
                    self.write_chunk(line)
                except CLIENT_GONE:
                    info["client_gone"] = True
                    self.engine.abort(info.get("genkey"))
                    return "".join(parts)
                if stripped.startswith(b"data:"):
                    try:
                        event = json.loads(stripped[5:].strip())
                        for choice in event.get("choices") or []:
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
            conn.close()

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
