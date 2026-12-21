"""End-to-end tests of the Muse server against a fake model backend."""

from __future__ import annotations

import http.client
import json
import socket
import time

from conftest import API_KEY, janitor_body, read_sse


# ----------------------------------------------------------------------------- access


def test_rejects_missing_or_wrong_key(make_muse, backend):
    muse = make_muse()
    resp, payload = muse.chat(janitor_body(), key=None)
    assert resp.status == 401
    assert "API key" in json.loads(payload)["error"]["message"]
    resp, _ = muse.chat(janitor_body(), key="nope")
    assert resp.status == 401
    assert backend.requests == []


def test_accepts_bearer_and_x_api_key(make_muse):
    muse = make_muse()
    resp, _ = muse.chat(janitor_body())
    assert resp.status == 200
    resp, _ = muse.request("POST", "/v1/chat/completions", janitor_body(), {"X-API-Key": API_KEY})
    assert resp.status == 200


def test_rejected_request_closes_connection_cleanly(make_muse, capfd):
    """A 401 sent before reading the body must not leave the body to be parsed as a new request."""
    muse = make_muse()
    body = json.dumps(janitor_body()).encode()
    sock = socket.create_connection(("127.0.0.1", muse.port), timeout=5)
    sock.sendall(
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
        + f"Authorization: Bearer wrong\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body
    )
    received = b""
    while True:
        chunk = sock.recv(65536)
        if not chunk:
            break  # the server closed the connection, as it should
        received += chunk
    sock.close()
    assert received.startswith(b"HTTP/1.1 401")
    assert b"Connection: close" in received
    time.sleep(0.2)
    assert "Exception occurred" not in capfd.readouterr().err


def test_hang_ups_are_not_reported_as_errors(make_muse, capfd):
    """A client that resets the connection (closed tab, network blip) must not spam tracebacks."""
    import struct

    muse = make_muse()
    body = json.dumps(janitor_body()).encode()
    sock = socket.create_connection(("127.0.0.1", muse.port), timeout=5)
    sock.sendall(
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
        + f"Authorization: Bearer {API_KEY}\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body
    )
    sock.recv(100)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    sock.close()  # abrupt reset while the server waits for the next request
    time.sleep(0.5)
    assert "Exception occurred" not in capfd.readouterr().err
    assert not any("Unexpected problem" in line for line in muse.logs)


def test_cors_preflight_and_info_routes(make_muse):
    muse = make_muse()
    resp, _ = muse.request("OPTIONS", "/v1/chat/completions")
    assert resp.status == 204
    assert resp.getheader("Access-Control-Allow-Origin") == "*"
    resp, payload = muse.request("GET", "/v1/models")
    assert json.loads(payload)["data"][0]["id"] == "muse"
    resp, payload = muse.request("GET", "/health")
    assert json.loads(payload)["status"] == "ok"
    resp, payload = muse.request("GET", "/")
    assert b"/v1/chat/completions" in payload


def test_opening_the_link_in_a_browser_shows_it_works(make_muse):
    muse = make_muse()
    resp, payload = muse.request("GET", "/v1/chat/completions")
    assert resp.status == 200 and b"Muse is running" in payload
    assert b"own <b>Save</b> button" in payload  # the fix for Janitor still using an old link
    assert any("opened in a browser: it works" in line for line in muse.logs)
    muse.request("GET", "/v1/models")
    assert sum("opened in a browser" in line for line in muse.logs) == 1  # Janitor's checks stay quiet


def test_lenient_paths(make_muse):
    muse = make_muse()
    for path in ("/v1/chat/completions", "/chat/completions", "/v1", "/v1/chat/completions/"):
        resp, _ = muse.chat(janitor_body(), path=path)
        assert resp.status == 200, path
    resp, payload = muse.chat(janitor_body(), path="/v1/completions")
    assert resp.status == 404
    assert b"/v1/chat/completions" in payload


# ----------------------------------------------------------------------------- the prompt


def test_prompt_is_built_for_roleplay(make_muse, backend):
    muse = make_muse()
    resp, payload = muse.chat(janitor_body())
    assert resp.status == 200
    sent = backend.requests[-1]
    msgs = sent["messages"]
    assert msgs[0]["role"] == "system"
    system = msgs[0]["content"]
    assert system.startswith("You are an extraordinary roleplay partner")
    assert "<!--" not in system  # comments in the prompt file are not sent
    assert "# The story" in system and "Mara's Persona" in system
    # Chat templates want user first: a neutral opener is added before the greeting.
    assert [m["role"] for m in msgs[1:]] == ["user", "assistant", "user"]
    assert msgs[2]["content"].startswith("*The café is empty")
    assert msgs[-1]["content"].startswith("*I push the door open.*")
    assert "[System note: Size the reply to the moment" in msgs[-1]["content"]


def test_sampler_settings_are_added_but_janitor_values_win(make_muse, backend):
    muse = make_muse()
    muse.chat(janitor_body(temperature=1.1, max_tokens=1500))
    sent = backend.requests[-1]
    assert sent["temperature"] == 1.1
    assert sent["max_tokens"] == 1500
    assert sent["min_p"] == 0.1 and sent["dry_multiplier"] == 0.8
    assert "shivers down" in sent["banned_tokens"]
    assert sent["genkey"].startswith("MUSE")


def test_force_sampler_overrides_janitor(make_muse, backend):
    muse = make_muse(force_sampler=True)
    muse.chat(janitor_body(temperature=1.5))
    assert backend.requests[-1]["temperature"] == 0.9


def test_zero_max_tokens_uses_default(make_muse, backend):
    muse = make_muse()
    muse.chat(janitor_body(max_tokens=0))
    assert backend.requests[-1]["max_tokens"] == 900


def test_a_low_janitor_limit_cannot_cut_big_moments_short(make_muse, backend):
    muse = make_muse()
    muse.chat(janitor_body(max_tokens=250))
    assert backend.requests[-1]["max_tokens"] == 900  # Muse's ceiling: the model decides the length
    strict = make_muse(roleplay={"janitor_can_shorten_replies": True})
    strict.chat(janitor_body(max_tokens=250))
    assert backend.requests[-1]["max_tokens"] == 250


def test_generic_backend_gets_no_koboldcpp_extras(make_muse, backend):
    muse = make_muse(backend={"type": "generic", "model": "llama3:8b"})
    muse.chat(janitor_body())
    sent = backend.requests[-1]
    assert "banned_tokens" not in sent and "genkey" not in sent
    assert sent["model"] == "llama3:8b"


def test_long_chat_is_trimmed_but_card_kept(make_muse, backend):
    muse = make_muse(model={"context_size": 2048})
    body = janitor_body()
    filler = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"Message {i}. " + "words " * 120}
        for i in range(40)
    ]
    body["messages"] = body["messages"][:2] + filler + [{"role": "user", "content": "The last thing I said."}]
    resp, _ = muse.chat(body)
    assert resp.status == 200
    msgs = backend.requests[-1]["messages"]
    assert "Mara's Persona" in msgs[0]["content"]
    assert msgs[-1]["content"].startswith("The last thing I said.")
    assert msgs[1]["role"] == "user"
    assert len(msgs) < len(body["messages"])
    assert backend.token_counts, "KoboldCpp's exact token counter should be consulted"
    assert any("oldest left out" in line for line in muse.logs)


# ----------------------------------------------------------------------------- replies


def test_non_streaming_reply(make_muse, backend):
    muse = make_muse()
    resp, payload = muse.chat(janitor_body())
    reply = json.loads(payload)["choices"][0]["message"]["content"]
    assert reply == backend.reply
    assert any("Reply" in line for line in muse.logs)


def test_cut_off_reply_is_trimmed_to_last_sentence(make_muse, backend):
    backend.reply = "She looks up. \"Fine. Sit.\" Her hand hovers over the"
    backend.finish_reason = "length"
    muse = make_muse()
    _, payload = muse.chat(janitor_body())
    assert json.loads(payload)["choices"][0]["message"]["content"] == "She looks up. \"Fine. Sit.\""
    # ... and the Muse window says so, with what to do about it (once, not after every reply).
    muse.chat(janitor_body())
    assert sum("cut off at the 900-token limit" in line for line in muse.logs) == 2
    assert sum("default_max_tokens" in line for line in muse.logs) == 1


def test_cut_off_is_noticed_when_streaming_too(make_muse, backend):
    backend.finish_reason = "length"
    muse = make_muse()
    resp, payload = muse.chat(janitor_body(stream=True))
    assert resp.status == 200
    assert any("cut off at the 900-token limit" in line for line in muse.logs)
    backend.json_even_when_streaming = True
    other = make_muse()
    other.chat(janitor_body(stream=True))
    assert any("cut off at the 900-token limit" in line for line in other.logs)


def test_finished_replies_are_not_reported_as_cut(make_muse, backend):
    muse = make_muse()
    muse.chat(janitor_body(stream=True))
    muse.chat(janitor_body())
    assert not any("cut off" in line for line in muse.logs)


def test_streaming_passthrough(make_muse, backend):
    muse = make_muse()
    resp, payload = muse.chat(janitor_body(stream=True))
    assert resp.status == 200
    assert resp.getheader("Content-Type").startswith("text/event-stream")
    text, datas = read_sse(payload)
    assert text == backend.reply
    assert datas[-1] == "[DONE]"
    assert datas.count("[DONE]") == 1


def test_streaming_when_backend_sends_plain_json(make_muse, backend):
    backend.json_even_when_streaming = True
    muse = make_muse()
    resp, payload = muse.chat(janitor_body(stream=True))
    text, datas = read_sse(payload)
    assert text == backend.reply and datas[-1] == "[DONE]"


def test_backend_error_is_relayed(make_muse, backend):
    backend.status = 500
    muse = make_muse()
    resp, payload = muse.chat(janitor_body())
    assert resp.status == 500
    assert "model exploded" in json.loads(payload)["error"]["message"]


def test_backend_down_gives_friendly_message(make_muse):
    muse = make_muse(backend={"url": "http://127.0.0.1:9/v1/chat/completions"})
    resp, payload = muse.chat(janitor_body())
    assert resp.status == 503
    assert "still be loading" in json.loads(payload)["error"]["message"]


def test_chunked_request_body(make_muse, backend):
    muse = make_muse()
    data = json.dumps(janitor_body()).encode()
    chunked = b""
    for i in range(0, len(data), 100):
        part = data[i:i + 100]
        chunked += b"%x\r\n%s\r\n" % (len(part), part)
    chunked += b"0\r\n\r\n"
    resp, payload = muse.request(
        "POST", "/v1/chat/completions", raw_body=chunked,
        headers={"Authorization": f"Bearer {API_KEY}", "Transfer-Encoding": "chunked"},
    )
    assert resp.status == 200
    assert json.loads(payload)["choices"][0]["message"]["content"] == backend.reply


def test_bad_json_is_a_clear_400(make_muse):
    muse = make_muse()
    resp, payload = muse.request("POST", "/v1/chat/completions", raw_body=b"{nope",
                                 headers={"Authorization": f"Bearer {API_KEY}"})
    assert resp.status == 400
    resp, payload = muse.chat({"model": "muse", "messages": []})
    assert resp.status == 400


def test_stop_button_aborts_generation(make_muse, backend):
    backend.reply = " ".join(f"word{i}" for i in range(200))
    backend.chunk_delay = 0.02
    muse = make_muse()
    sock = socket.create_connection(("127.0.0.1", muse.port))
    body = json.dumps(janitor_body(stream=True)).encode()
    sock.sendall(
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
        + f"Authorization: Bearer {API_KEY}\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body
    )
    assert b"200" in sock.recv(4096)
    sock.close()  # the user pressed stop
    deadline = time.time() + 10
    while not backend.aborts and time.time() < deadline:
        time.sleep(0.05)
    assert backend.aborts and backend.aborts[0]["genkey"] == backend.requests[0]["genkey"]


def test_keep_alive_connection_serves_several_requests(make_muse, backend):
    muse = make_muse()
    conn = http.client.HTTPConnection("127.0.0.1", muse.port, timeout=10)
    for stream in (False, True, False):
        conn.request("POST", "/v1/chat/completions", body=json.dumps(janitor_body(stream=stream)),
                     headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"})
        resp = conn.getresponse()
        assert resp.status == 200
        resp.read()
    conn.close()
    assert len(backend.requests) == 3


# ----------------------------------------------------------------------------- slow replies
# Cloudflare's free link drops a request that stays silent for ~100 s, and Janitor AI then says
# "you may be rate limited or having connection issues". A slow PC must not hit that.


def _timed_chat(muse, body):
    """Send a chat request; return (response, body, seconds until the headers arrived)."""
    conn = http.client.HTTPConnection("127.0.0.1", muse.port, timeout=30)
    start = time.time()
    conn.request("POST", "/v1/chat/completions", body=json.dumps(body),
                 headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"})
    resp = conn.getresponse()
    headers_at = time.time() - start
    payload = resp.read()
    conn.close()
    return resp, payload, headers_at


def test_slow_reply_keeps_the_line_alive(make_muse, backend):
    backend.think_seconds = 1.2
    muse = make_muse()
    muse.engine.keepalive_seconds = 0.2
    resp, payload, headers_at = _timed_chat(muse, janitor_body())
    assert resp.status == 200
    assert headers_at < 0.8  # answered long before the model finished
    assert payload.startswith(b" ") and payload.count(b"\n") >= 2  # keep-alives came first
    assert json.loads(payload)["choices"][0]["message"]["content"] == backend.reply


def test_slow_stream_keeps_the_line_alive(make_muse, backend):
    backend.think_seconds = 1.2
    muse = make_muse()
    muse.engine.keepalive_seconds = 0.2
    resp, payload, headers_at = _timed_chat(muse, janitor_body(stream=True))
    assert resp.status == 200 and "text/event-stream" in resp.getheader("Content-Type")
    assert headers_at < 0.8
    assert payload.count(b": keep-alive") >= 2
    text, datas = read_sse(payload)
    assert text == backend.reply and datas[-1] == "[DONE]"


def test_quiet_gaps_in_a_stream_get_keep_alives(make_muse, backend):
    backend.reply = "One. Two. Three."
    backend.chunk_delay = 0.5
    muse = make_muse()
    muse.engine.keepalive_seconds = 0.2
    resp, payload, _ = _timed_chat(muse, janitor_body(stream=True))
    assert payload.count(b": keep-alive") >= 2
    assert read_sse(payload)[0] == backend.reply


def test_fast_replies_have_no_keep_alives(make_muse, backend):
    muse = make_muse()
    resp, payload = muse.chat(janitor_body())
    assert resp.getheader("Content-Length") and not payload.startswith(b" ")


def test_error_after_a_long_wait_still_reaches_janitor(make_muse, backend):
    backend.think_seconds = 0.7
    backend.status = 503
    muse = make_muse()
    muse.engine.keepalive_seconds = 0.2
    resp, payload, _ = _timed_chat(muse, janitor_body())
    assert resp.status == 200  # the headers already went out to keep the line alive
    assert "model exploded" in json.loads(payload)["error"]["message"]
    resp, payload, _ = _timed_chat(muse, janitor_body(stream=True))
    error = json.loads(next(line[5:] for line in payload.decode().splitlines() if '"error"' in line))
    assert "model exploded" in error["error"]["message"]
    assert payload.rstrip().endswith(b"data: [DONE]")
    assert any("model exploded" in line for line in muse.logs)


def test_hanging_up_during_a_slow_reply_stops_the_model(make_muse, backend):
    """When Janitor gives up, the model must stop too, or the next message waits behind it."""
    backend.think_seconds = 10
    muse = make_muse()
    muse.engine.keepalive_seconds = 0.1
    body = json.dumps(janitor_body()).encode()
    sock = socket.create_connection(("127.0.0.1", muse.port), timeout=5)
    sock.sendall(
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
        + f"Authorization: Bearer {API_KEY}\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body
    )
    assert sock.recv(4096).startswith(b"HTTP/1.1 200")  # the keep-alive headers
    sock.close()  # Cloudflare or the user gave up
    deadline = time.time() + 5
    while not (backend.hangups and backend.aborts) and time.time() < deadline:
        time.sleep(0.05)
    assert backend.hangups == 1
    assert backend.aborts and backend.aborts[0]["genkey"] == backend.requests[0]["genkey"]
    deadline = time.time() + 5
    while not any("stopped early" in line for line in muse.logs) and time.time() < deadline:
        time.sleep(0.05)
    assert any("Janitor AI hung up" in line for line in muse.logs)


def test_every_message_is_logged_the_moment_it_arrives(make_muse, backend):
    import threading

    backend.think_seconds = 1.5
    muse = make_muse()
    worker = threading.Thread(target=muse.chat, args=(janitor_body(),))
    worker.start()
    deadline = time.time() + 1.0
    while not any("Message received" in line for line in muse.logs) and time.time() < deadline:
        time.sleep(0.02)
    assert any("Message received from Janitor AI" in line for line in muse.logs)
    assert not any("Reply" in line for line in muse.logs)  # still writing
    worker.join(10)
    assert any("Reply" in line for line in muse.logs)


def test_refused_requests_are_logged_with_a_hint(make_muse, backend):
    muse = make_muse()
    muse.chat(janitor_body(), key="nope")
    assert any("wrong or missing API key" in line for line in muse.logs)
    muse.chat(janitor_body(), path="/v1/completions")
    assert any("/v1/chat/completions" in line and "/v1/completions" in line for line in muse.logs)
    muse.request("POST", "/v1/chat/completions", raw_body=b"{nope", headers={"Authorization": f"Bearer {API_KEY}"})
    assert any("Refused a request" in line for line in muse.logs)
    assert backend.requests == []


# ----------------------------------------------------------------------------- planning
# Before writing, the model plans the reply privately; the plan is handed to it as a note.

PLANNING = {"roleplay": {"plan_scenes": True}}


def test_scenes_are_planned_before_the_reply(make_muse, backend):
    muse = make_muse(**PLANNING)
    resp, payload = muse.chat(janitor_body())
    assert resp.status == 200
    assert json.loads(payload)["choices"][0]["message"]["content"] == backend.reply  # the plan stays hidden
    plan_req, reply_req = backend.plan_requests[0], backend.requests[0]
    assert plan_req["max_tokens"] == 340 and plan_req["temperature"] == 0.6
    assert plan_req["xtc_probability"] == 0 and plan_req["stream"] is False
    assert plan_req["genkey"] != reply_req["genkey"]
    # Muse starts the plan itself, so the model fills in a plan instead of writing the scene.
    assert plan_req["messages"][-1] == {"role": "assistant", "content": "Just happened:"}
    planning_note = plan_req["messages"][-2]["content"]
    assert "Don't write the reply yet" in planning_note and "[System note: Size the reply" not in planning_note
    writing_note = reply_req["messages"][-1]["content"]
    assert "[System note: Size the reply" in writing_note
    # The model only wrote the rest of the plan; the writer gets all of it.
    assert writing_note.endswith("Never show or mention the plan:\n" + backend.plan_reply + "]")
    # Same prompt up to the notes, so KoboldCpp reuses its cache for the second pass.
    assert plan_req["messages"][:-2] == reply_req["messages"][:-1]
    assert writing_note.startswith(planning_note.split("[System note:")[0])
    assert any("Planned the scene" in line for line in muse.logs)
    assert not any("| Just happened" in line for line in muse.logs)  # plans stay private by default


def test_time_skips_reach_the_plan_and_the_reply(make_muse, backend):
    """'Two weeks later' must start a new scene, not continue the old one."""
    muse = make_muse(**PLANNING)
    muse.chat(janitor_body("*Two weeks later.*"))
    planning_note = backend.plan_requests[0]["messages"][-2]["content"]
    writing_note = backend.requests[0]["messages"][-1]["content"]
    for note in (planning_note, writing_note):
        assert '[System note: Time skip ("Two weeks later")' in note
    assert "When and where:" in planning_note
    assert any('Time skip noticed ("Two weeks later")' in line for line in muse.logs)
    muse.chat(janitor_body("*I wipe the counter.* Slow day, huh?"))
    assert "Time skip" not in backend.requests[-1]["messages"][-1]["content"]


def test_plans_can_be_shown_in_the_muse_window(make_muse, backend):
    muse = make_muse(roleplay={"plan_scenes": True, "show_plans": True})
    muse.chat(janitor_body())
    shown = "\n".join(muse.logs)
    assert "    | Just happened: the door opened." in shown and "    | End on: her look." in shown


def test_other_servers_plan_without_a_started_answer(make_muse, backend):
    """Only KoboldCpp is known to continue a started answer, so other servers just get the note."""
    muse = make_muse(roleplay={"plan_scenes": True}, backend={"type": "openai"})
    muse.chat(janitor_body())
    assert backend.plan_requests[0]["messages"][-1]["role"] == "user"
    assert backend.plan_reply in backend.requests[0]["messages"][-1]["content"]


def test_streamed_replies_are_planned_too(make_muse, backend):
    muse = make_muse(**PLANNING)
    resp, payload = muse.chat(janitor_body(stream=True))
    text, datas = read_sse(payload)
    assert text == backend.reply and datas[-1] == "[DONE]"
    assert len(backend.plan_requests) == 1 and backend.plan_reply in backend.requests[0]["messages"][-1]["content"]


def test_no_plan_still_gets_a_reply(make_muse, backend):
    backend.plan_reply = "  <plan> </plan> "
    muse = make_muse(**PLANNING)
    resp, payload = muse.chat(janitor_body())
    assert json.loads(payload)["choices"][0]["message"]["content"] == backend.reply
    assert "private plan" not in backend.requests[0]["messages"][-1]["content"]
    assert any("without one" in line for line in muse.logs)


def test_a_scene_written_instead_of_a_plan_is_not_fed_back(make_muse, backend):
    """Roleplay models sometimes ignore the planning note and write the scene: don't reuse that."""
    backend.plan_reply = '*Mara drops the tray.* "You came back," she whispers. *Her hands shake.*'
    muse = make_muse(**PLANNING)
    resp, payload = muse.chat(janitor_body())
    assert json.loads(payload)["choices"][0]["message"]["content"] == backend.reply
    assert "private plan" not in backend.requests[0]["messages"][-1]["content"]
    assert any("wrote the scene instead of a plan" in line for line in muse.logs)
    # A plan in markdown, with the planner's labels in bold, still counts.
    backend.plan_reply = "**Just happened:** the door opened.\n**Spotlight:** Mara.\n**End on:** her look."
    muse.chat(janitor_body())
    assert "**Spotlight:** Mara." in backend.requests[-1]["messages"][-1]["content"]


def test_planning_error_is_reported_and_nothing_is_written(make_muse, backend):
    backend.status = 500
    muse = make_muse(**PLANNING)
    resp, payload = muse.chat(janitor_body())
    assert resp.status == 500 and "model exploded" in json.loads(payload)["error"]["message"]
    assert backend.requests == []


def test_continue_requests_are_not_planned(make_muse, backend):
    muse = make_muse(**PLANNING)
    body = janitor_body()
    body["messages"].append({"role": "assistant", "content": "*Mara looks up.*"})
    resp, _ = muse.chat(body)
    assert resp.status == 200 and backend.plan_requests == [] and len(backend.requests) == 1


def test_planning_turned_off_writes_right_away(make_muse, backend):
    muse = make_muse()
    muse.chat(janitor_body())
    assert backend.plan_requests == [] and "private plan" not in backend.requests[0]["messages"][-1]["content"]


def test_slow_planning_keeps_the_line_alive(make_muse, backend):
    backend.plan_think_seconds = 1.0
    muse = make_muse(**PLANNING)
    muse.engine.keepalive_seconds = 0.2
    resp, payload, headers_at = _timed_chat(muse, janitor_body())
    assert headers_at < 0.7 and payload.startswith(b" ")
    assert json.loads(payload)["choices"][0]["message"]["content"] == backend.reply
    resp, payload, headers_at = _timed_chat(muse, janitor_body(stream=True))
    assert headers_at < 0.7 and b": keep-alive" in payload
    assert read_sse(payload)[0] == backend.reply


def test_hanging_up_while_planning_stops_the_model(make_muse, backend):
    backend.plan_think_seconds = 10
    muse = make_muse(**PLANNING)
    muse.engine.keepalive_seconds = 0.1
    body = json.dumps(janitor_body()).encode()
    sock = socket.create_connection(("127.0.0.1", muse.port), timeout=5)
    sock.sendall(
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
        + f"Authorization: Bearer {API_KEY}\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body
    )
    assert sock.recv(4096).startswith(b"HTTP/1.1 200")
    sock.close()
    deadline = time.time() + 5
    while not (backend.hangups and backend.aborts) and time.time() < deadline:
        time.sleep(0.05)
    assert backend.hangups == 1 and backend.requests == []
    time.sleep(0.3)  # a second stop request would arrive by now
    assert [a["genkey"] for a in backend.aborts] == [backend.plan_requests[0]["genkey"]]


def test_hanging_up_after_the_plan_stops_the_reply(make_muse, backend):
    backend.think_seconds = 10  # the plan comes quickly, the reply is slow
    muse = make_muse(**PLANNING)
    muse.engine.keepalive_seconds = 0.1
    body = json.dumps(janitor_body()).encode()
    sock = socket.create_connection(("127.0.0.1", muse.port), timeout=5)
    sock.sendall(
        b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
        + f"Authorization: Bearer {API_KEY}\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body
    )
    assert sock.recv(4096).startswith(b"HTTP/1.1 200")
    deadline = time.time() + 5
    while not backend.requests and time.time() < deadline:  # wait until the reply is being written
        time.sleep(0.02)
    sock.close()
    deadline = time.time() + 5
    while not (backend.hangups and backend.aborts) and time.time() < deadline:
        time.sleep(0.05)
    time.sleep(0.3)
    assert backend.hangups == 1 and len(backend.plan_requests) == 1
    assert [a["genkey"] for a in backend.aborts] == [backend.requests[0]["genkey"]]


def test_room_is_left_for_the_plan(make_muse, backend):
    long_chat = janitor_body()
    long_chat["messages"] = long_chat["messages"][:2] + [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"Line {i}. " + "rain on the tin roof " * 30}
        for i in range(40)
    ] + [{"role": "user", "content": "Final words."}]
    without = make_muse(model={"context_size": 8192}).engine.prepare(long_chat)[1]["dropped"]
    with_plan = make_muse(model={"context_size": 8192}, **PLANNING).engine.prepare(long_chat)[1]["dropped"]
    assert with_plan > without


# ----------------------------------------------------------------------------- settings


def test_old_settings_files_get_new_defaults(tmp_path):
    from engine.settings import is_outdated, load_settings

    old = tmp_path / "settings.json"
    old.write_text(json.dumps({
        "sampler": {"xtc_probability": 0.3, "min_p": 0.07},
        "roleplay": {"default_max_tokens": 1200},
    }), encoding="utf-8")
    assert is_outdated(old)
    settings = load_settings(old)
    assert settings["sampler"]["xtc_probability"] == 0.0  # an untouched old default moves on
    assert settings["sampler"]["min_p"] == 0.07 and settings["roleplay"]["default_max_tokens"] == 1200
    assert settings["roleplay"]["plan_scenes"] is True and settings["settings_version"] == 4
    assert settings["roleplay"]["notice_time_skips"] is True and settings["roleplay"]["plan_max_tokens"] == 340

    mine = tmp_path / "mine.json"
    mine.write_text(json.dumps({"sampler": {"xtc_probability": 0.5}}), encoding="utf-8")
    assert load_settings(mine)["sampler"]["xtc_probability"] == 0.5  # a value you chose stays
    # A file from Muse 1.2 (version 2) keeps its XTC choice, but its untouched min_p moves on.
    v2 = tmp_path / "v2.json"
    v2.write_text(json.dumps({"settings_version": 2, "sampler": {"xtc_probability": 0.3, "min_p": 0.05}}),
                  encoding="utf-8")
    assert is_outdated(v2)
    upgraded = load_settings(v2)
    assert upgraded["sampler"]["xtc_probability"] == 0.3 and upgraded["sampler"]["min_p"] == 0.1
    # A file from Muse 1.3 (version 3): its untouched plan length grows for the new "When and where" line.
    v3 = tmp_path / "v3.json"
    v3.write_text(json.dumps({"settings_version": 3, "sampler": {"min_p": 0.05},
                              "roleplay": {"plan_max_tokens": 300}}), encoding="utf-8")
    assert is_outdated(v3)
    upgraded = load_settings(v3)
    assert upgraded["sampler"]["min_p"] == 0.05 and upgraded["roleplay"]["plan_max_tokens"] == 340
    current = tmp_path / "current.json"
    current.write_text(json.dumps({"settings_version": 4, "roleplay": {"plan_max_tokens": 300}}), encoding="utf-8")
    assert not is_outdated(current) and load_settings(current)["roleplay"]["plan_max_tokens"] == 300


# ----------------------------------------------------------------------------- lore + logging


def test_lorebook_entries_are_injected_when_mentioned(make_muse, backend, tmp_path):
    book = {
        "name": "Baker Street",
        "activation_keys": ["Baker Street"],
        "entries": [
            {"name": "Mrs. Hudson", "keys": ["Mrs. Hudson", "landlady"], "content": "The long-suffering landlady of 221B."},
            {"name": "The Irregulars", "keys": ["Irregulars"], "content": "Street children Holmes pays to gather information."},
        ],
    }
    (tmp_path / "lorebooks").mkdir(exist_ok=True)
    (tmp_path / "lorebooks" / "baker.json").write_text(json.dumps(book))
    muse = make_muse()
    body = janitor_body("I ask Mrs. Hudson if Holmes is in.")
    body["messages"][0]["content"] += " Setting: 221B Baker Street, London, 1895."
    muse.chat(body)
    sent = backend.requests[-1]["messages"]
    latest = sent[-1]["content"]
    assert latest.startswith("I ask Mrs. Hudson if Holmes is in.\n\n[Canon notes:")
    assert "long-suffering landlady" in latest
    assert latest.endswith("]") and "[System note:" in latest
    assert all("Street children" not in m["content"] for m in sent)  # not mentioned, not injected
    assert any("lore: Mrs. Hudson" in line for line in muse.logs)

    # Different canon next turn, but the system prompt is identical (KoboldCpp can reuse its cache).
    body2 = janitor_body("Have the Irregulars found anything?")
    body2["messages"][0]["content"] = body["messages"][0]["content"]
    muse.chat(body2)
    sent2 = backend.requests[-1]["messages"]
    assert "Street children" in sent2[-1]["content"]
    assert sent2[0]["content"] == sent[0]["content"]


def test_chats_are_saved_only_when_enabled(make_muse, backend, tmp_path):
    muse = make_muse()
    muse.chat(janitor_body())
    assert not (tmp_path / "chats").exists()

    muse2 = make_muse(roleplay={"save_chats_for_training": True})
    muse2.chat(janitor_body(stream=True))
    files = list((tmp_path / "chats").glob("*.jsonl"))
    assert len(files) == 1
    record = json.loads(files[0].read_text().splitlines()[0])
    assert record["reply"] == backend.reply
    assert record["messages"][-1]["content"] == "*I push the door open.* Hey. Sorry I'm late."
    assert "System note" not in json.dumps(record)  # saved as Janitor sent it, no Muse extras
