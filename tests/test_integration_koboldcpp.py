"""Integration test with the real KoboldCpp program and a tiny generated model.

Runs only when KoboldCpp has been downloaded (run start.py once, or set MUSE_KOBOLDCPP to the
program's path) and the `gguf` package is installed. The tiny model writes gibberish: the
test checks the plumbing (loading, streaming, phrase bans, token counting, the stop button).
"""

from __future__ import annotations

import json
import os
import platform
import socket
import struct
import time
import urllib.request
from pathlib import Path

import pytest

from conftest import API_KEY, ROOT, MuseUnderTest, free_port, janitor_body, read_sse
from engine.settings import DEFAULTS, deep_merge
from launcher import koboldcpp

gguf = pytest.importorskip("gguf")


def find_binary() -> Path | None:
    env = os.environ.get("MUSE_KOBOLDCPP")
    if env:
        return Path(env)
    machine = {"amd64": "x86_64", "aarch64": "arm64"}.get(platform.machine().lower(), platform.machine().lower())
    try:
        asset = koboldcpp.asset_name(platform.system(), machine, "cpu")
    except koboldcpp.UnsupportedPlatform:
        return None
    path = koboldcpp.binary_path(ROOT / "bin", asset)
    return path if path.exists() else None


BINARY = find_binary()
pytestmark = pytest.mark.skipif(BINARY is None, reason="KoboldCpp not downloaded (run start.py once)")


@pytest.fixture(scope="module")
def kobold(tmp_path_factory):
    from tiny_gguf import build

    folder = tmp_path_factory.mktemp("kcpp")
    model = build(folder / "slow.gguf", n_embd=512, n_layer=16, n_head=8, n_ff=1536)
    port = free_port()
    cmd = koboldcpp.build_command(BINARY, model, 2048, port, "cpu")
    proc = koboldcpp.KoboldProcess(cmd, folder / "koboldcpp.log", port)
    proc.start()
    try:
        proc.wait_until_ready(timeout=180)
        yield proc
    finally:
        proc.stop()


@pytest.fixture
def muse(kobold, tmp_path):
    settings = deep_merge(DEFAULTS, {
        "backend": {"url": f"http://127.0.0.1:{kobold.port}/v1/chat/completions", "type": "koboldcpp"},
        "server": {"api_key": API_KEY},
        "model": {"context_size": 2048},
        # These tests ask for tiny replies on purpose (CPU, tiny model): let that limit count.
        "roleplay": {"lorebooks_folder": str(tmp_path / "none"), "chats_folder": str(tmp_path / "chats"),
                     "janitor_can_shorten_replies": True, "plan_scenes": False},
    })
    under_test = MuseUnderTest(settings, ROOT)
    yield under_test
    under_test.close()


def perf(kobold) -> dict:
    with urllib.request.urlopen(f"http://127.0.0.1:{kobold.port}/api/extra/perf", timeout=10) as resp:
        return json.loads(resp.read())


def test_real_koboldcpp_answers_through_muse(muse):
    resp, payload = muse.chat(janitor_body(max_tokens=24))
    assert resp.status == 200
    assert json.loads(payload)["choices"][0]["finish_reason"] in ("length", "stop")

    resp, payload = muse.chat(janitor_body(max_tokens=24, stream=True))
    assert resp.status == 200
    _, datas = read_sse(payload)
    assert datas[-1] == "[DONE]" and len(datas) >= 2


def test_real_koboldcpp_token_counting_trims_long_chats(muse):
    body = janitor_body(max_tokens=24)
    body["messages"] = body["messages"][:2] + [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"Line {i}. " + "rain on the tin roof " * 20}
        for i in range(30)
    ] + [{"role": "user", "content": "Final words."}]
    resp, _ = muse.chat(body)
    assert resp.status == 200
    assert any("oldest left out" in line for line in muse.logs)
    assert muse.engine.count_tokens_exact([{"role": "user", "content": "hello there"}]) > 0


def test_real_koboldcpp_stops_when_the_user_hangs_up(muse, kobold):
    body = json.dumps(janitor_body(max_tokens=900, stream=True, ban_eos_token=True)).encode()
    sock = socket.create_connection(("127.0.0.1", muse.port))
    sock.sendall(
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
        + f"Authorization: Bearer {API_KEY}\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body
    )
    received = b""
    while received.count(b"data:") < 5:
        received += sock.recv(4096)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    sock.close()
    deadline = time.time() + 10
    while perf(kobold).get("idle") != 1 and time.time() < deadline:
        time.sleep(0.2)
    stats = perf(kobold)
    assert stats.get("idle") == 1
    assert stats.get("last_token_count", 900) < 900


def test_real_koboldcpp_slow_replies_keep_the_line_alive(muse):
    """With a keep-alive every 50 ms, real replies still arrive whole after the keep-alives."""
    muse.engine.keepalive_seconds = 0.05
    resp, payload = muse.chat(janitor_body("*I wait for the train.*", max_tokens=200, ban_eos_token=True))
    assert resp.status == 200
    assert payload.startswith(b" ")  # keep-alives went out while the model wrote
    assert json.loads(payload)["choices"][0]["message"]["content"]

    resp, payload = muse.chat(janitor_body("*The train is late.*", max_tokens=200, ban_eos_token=True, stream=True))
    assert resp.status == 200
    text, datas = read_sse(payload)
    assert text and datas[-1] == "[DONE]"


def test_real_koboldcpp_plans_then_writes(muse):
    muse.engine.settings["roleplay"].update(plan_scenes=True, plan_max_tokens=40)
    resp, payload = muse.chat(janitor_body("*I open the letter.*", max_tokens=24))
    assert resp.status == 200 and json.loads(payload)["choices"][0]["message"]["content"]
    resp, payload = muse.chat(janitor_body("*I read it twice.*", max_tokens=24, stream=True))
    text, datas = read_sse(payload)
    assert resp.status == 200 and datas[-1] == "[DONE]"
    assert sum(("Planned the scene" in line or "without one" in line) for line in muse.logs) == 2
