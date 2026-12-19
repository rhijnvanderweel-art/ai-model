"""Tests for the optional training tools.

The dataset and export tests need nothing extra. The model tests need torch, transformers,
peft and sentencepiece (pip install -r training/requirements.txt) and are skipped otherwise.
The full chain (train -> GGUF LoRA -> KoboldCpp) also needs internet access for the
converter and a downloaded KoboldCpp.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / "training"))

import build_dataset as bd  # noqa: E402
import export_lora_gguf as ex  # noqa: E402

CARD = "Aria is a travelling bard with a sharp tongue."
GREETING = "*Aria tunes her lute on the inn's front step.* Another lost soul. Sit, if you like."


def record(turns: list[tuple[str, str]], reply: str, time: str) -> dict:
    messages = [{"role": "system", "content": CARD}] + [{"role": r, "content": c} for r, c in turns]
    return {"time": time, "messages": messages, "reply": reply}


def janitor_session() -> list[dict]:
    """Saved requests as Janitor sends them: a swipe, a heavy edit, a branch and a last reply."""
    g = ("assistant", GREETING)
    u1 = ("user", "*I sit.* Play something sad.")
    r1a, r1b = "She plays a jig instead, grinning.", "She plays the old ballad of the drowned bell, slowly."
    u2 = ("user", "Who taught you that song?")
    r2 = "My mother. She taught me everything. She was the best bard in the land."
    e2 = "Aria's fingers stop on the strings. \"Someone who isn't here to hear me play it.\""
    u3 = ("user", "I'm sorry.")
    r3 = "Don't be. Buy me a drink and we're even."
    u2b = ("user", "That was beautiful.")
    return [
        record([g, u1], r1a, "2026-01-01T10:00:00"),
        record([g, u1], r1b, "2026-01-01T10:00:30"),
        record([g, u1, ("assistant", r1b), u2], r2, "2026-01-01T10:01:00"),
        record([g, u1, ("assistant", r1b), u2, ("assistant", e2), u3], r3, "2026-01-01T10:02:00"),
        record([g, u1, ("assistant", r1b), u2b], "She bows, pleased despite herself.", "2026-01-01T10:03:00"),
    ]


def run_build(tmp_path: Path, records: list[dict], **overrides) -> tuple[list[dict], list[dict], dict]:
    chats = tmp_path / "chats"
    chats.mkdir(exist_ok=True)
    (chats / "2026-01-01.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    examples = tmp_path / "examples"
    examples.mkdir(exist_ok=True)
    args = argparse.Namespace(examples=str(examples), chats=str(chats), out=str(tmp_path / "data"),
                              no_chats=False, include_last=False, example_weight=1, no_director=True, seed=1)
    for key, value in overrides.items():
        setattr(args, key, value)
    stats = bd.build(args, log=lambda *_: None)
    data = tmp_path / "data"
    train = [json.loads(line) for line in (data / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    prefs_file = data / "preferences.jsonl"
    prefs = [json.loads(line) for line in prefs_file.read_text(encoding="utf-8").splitlines()] if prefs_file.exists() else []
    return train, prefs, stats


def learned_replies(example: dict) -> list[str]:
    return [example["messages"][i]["content"] for i in example["targets"]]


# ----------------------------------------------------------------------------- dataset


def test_learns_only_the_replies_you_kept(tmp_path):
    train, _, stats = run_build(tmp_path, janitor_session())
    assert stats["saved_requests"] == 5
    chats = [e for e in train if e["source"] == "chat"]
    assert len(chats) == 1  # the branch only repeats a reply that is already learned
    replies = learned_replies(chats[0])
    assert replies == ["She plays the old ballad of the drowned bell, slowly.",
                       "Aria's fingers stop on the strings. \"Someone who isn't here to hear me play it.\""]
    msgs = chats[0]["messages"]
    assert msgs[0]["role"] == "system" and CARD in msgs[0]["content"]
    assert msgs[1]["content"] == "(The roleplay begins.)" and msgs[2]["content"] == GREETING  # not learned
    assert 2 not in chats[0]["targets"]
    assert all("Buy me a drink" not in m["content"] for m in msgs)  # last reply: never answered


def test_include_last_also_learns_final_replies(tmp_path):
    train, _, _ = run_build(tmp_path, janitor_session(), include_last=True)
    all_replies = [r for e in train for r in learned_replies(e)]
    assert "Don't be. Buy me a drink and we're even." in all_replies
    assert "She bows, pleased despite herself." in all_replies
    assert all_replies.count("She plays the old ballad of the drowned bell, slowly.") == 1


def test_swipes_and_big_edits_become_preference_pairs(tmp_path):
    _, prefs, stats = run_build(tmp_path, janitor_session())
    pairs = {(p["chosen"], p["rejected"]) for p in prefs}
    assert pairs == {
        ("She plays the old ballad of the drowned bell, slowly.", "She plays a jig instead, grinning."),
        ("Aria's fingers stop on the strings. \"Someone who isn't here to hear me play it.\"",
         "My mother. She taught me everything. She was the best bard in the land."),
    }
    assert stats["preference_pairs"] == 2
    for p in prefs:
        assert p["messages"][-1]["role"] == "user"


def test_light_edits_and_tidying_are_not_preferences():
    reply = "She laughs and pours you another cup of the terrible tea, then sits beside you by the fire."
    assert bd.same_reply(bd.norm(reply), bd.norm(reply + " Quietly."))
    assert bd.same_reply(bd.norm(reply), bd.norm("  " + reply.replace(" ", "  ") + "\n"))
    assert not bd.same_reply(bd.norm(reply), bd.norm("He storms out into the rain without a word."))


def test_examples_are_read_and_marked(tmp_path):
    examples = tmp_path / "examples"
    examples.mkdir()
    (examples / "one.md").write_text(
        "<!-- a note -->\n### system\nA card.\n### user\nHi.\n### assistant\nHello!\n### user\nBye.\n"
        "### assistant\nFarewell.\n", encoding="utf-8")
    (examples / "two.jsonl").write_text(json.dumps({"conversations": [
        {"from": "human", "value": "Knock knock."}, {"from": "gpt", "value": "Who's there?"}]}) + "\n", encoding="utf-8")
    (examples / "README.md").write_text("### user\nnot an example\n### assistant\nno", encoding="utf-8")
    train, _, stats = run_build(tmp_path, [], no_chats=True, example_weight=2)
    assert stats["examples"] == 2
    assert len(train) == 4  # each example twice
    md = next(e for e in train if e["source"] == "example:one.md")
    assert learned_replies(md) == ["Hello!", "Farewell."]
    assert md["messages"][0]["content"] == "# The story\n\nA card."


def test_director_prompt_and_reminder_match_muse(tmp_path):
    examples = tmp_path / "examples"
    examples.mkdir()
    (examples / "one.md").write_text("### user\nHi.\n### assistant\nHello!\n", encoding="utf-8")
    train, _, _ = run_build(tmp_path, [], no_chats=True, no_director=False)
    system = train[0]["messages"][0]["content"]
    director = re.sub(r"<!--.*?-->", "", (ROOT / "prompts" / "director.md").read_text(encoding="utf-8"), flags=re.S)
    assert system == director.strip()  # same system prompt Muse sends (this example has no card)
    assert train[0]["reminder"].startswith("Size the reply to the moment")


def test_shipped_examples_are_clean():
    """The included examples parse, alternate properly and avoid the banned clichés."""
    found = bd.load_examples(ROOT / "training" / "examples", log=lambda *_: None)
    assert len(found) >= 6
    banned = [line.strip().lower() for line in
              (ROOT / "prompts" / "banned_phrases.txt").read_text(encoding="utf-8").splitlines()
              if line.strip() and not line.startswith("#")]
    for name, messages in found:
        roles = [m["role"] for m in messages]
        assert roles[0] == "system" and roles[1] == "user", name
        assert all(a != b for a, b in zip(roles[1:], roles[2:])), name
        for m in messages:
            if m["role"] == "assistant":
                text = m["content"].lower().replace("\u2019", "'")
                hits = [b for b in banned if b in text]
                assert not hits, f"{name}: {hits}"
                assert not re.search(r"\byou (say|reply|think|feel that|decide)\b", text), name


# ----------------------------------------------------------------------------- export


def test_converter_manifest_is_complete():
    entries = ex.read_manifest()
    names = {name for _, name in entries}
    assert {"convert_lora_to_gguf.py", "convert_hf_to_gguf.py", "conversion/__init__.py", "conversion/llama.py",
            "gguf-py/gguf/__init__.py", "gguf-py/gguf/constants.py"} <= names
    assert all(re.fullmatch(r"[0-9a-f]{64}", digest) for digest, _ in entries)


def test_converter_download_is_verified(tmp_path):
    files = {"convert_lora_to_gguf.py": b"print('hi')\n", "gguf-py/gguf/__init__.py": b"# gguf\n"}
    served = dict(files)
    hits = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            name = self.path.split("/v9/", 1)[-1]
            hits.append(name)
            data = served.get(name)
            self.send_response(200 if data is not None else 404)
            self.send_header("Content-Length", str(len(data or b"")))
            self.end_headers()
            self.wfile.write(data or b"")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/{{version}}/{{path}}"
    manifest = tmp_path / "files.txt"
    manifest.write_text("# test\n" + "".join(f"{hashlib.sha256(d).hexdigest()}  {n}\n" for n, d in files.items()))
    try:
        dest = tmp_path / "conv"
        script = ex.ensure_converter(dest, "v9", manifest, url, log=lambda *_: None)
        assert script.read_bytes() == files["convert_lora_to_gguf.py"]
        assert (dest / "gguf-py/gguf/__init__.py").exists()
        count = len(hits)
        ex.ensure_converter(dest, "v9", manifest, url, log=lambda *_: None)
        assert len(hits) == count  # already there and verified: nothing downloaded again

        served["gguf-py/gguf/__init__.py"] = b"# tampered\n"
        (dest / "gguf-py/gguf/__init__.py").unlink()
        with pytest.raises(ex.ExportError, match="expected hash"):
            ex.ensure_converter(dest, "v9", manifest, url, log=lambda *_: None)
        assert not (dest / "gguf-py/gguf/__init__.py").exists()
    finally:
        server.shutdown()
        server.server_close()


def test_use_lora_updates_settings(tmp_path):
    settings_file = tmp_path / "settings.json"
    ex.use_lora(ROOT / "models" / "muse-lora.gguf", settings_file)
    assert json.loads(settings_file.read_text())["model"]["lora"] == "models/muse-lora.gguf"
    ex.use_lora(tmp_path / "elsewhere.gguf", settings_file)
    assert json.loads(settings_file.read_text())["model"]["lora"] == str((tmp_path / "elsewhere.gguf").resolve())
    ex.use_lora(None, settings_file)
    assert json.loads(settings_file.read_text())["model"]["lora"] is None


def test_export_explains_a_missing_lora(tmp_path, capsys):
    assert ex.main(["--lora", str(tmp_path / "nothing"), "--no-settings"]) == 1
    assert "Run  python training/train.py  first" in capsys.readouterr().err


# ----------------------------------------------------------------------------- with a (tiny) model


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    for name in ("torch", "transformers", "peft", "sentencepiece"):
        pytest.importorskip(name)
    from tiny_hf_model import build

    return build(tmp_path_factory.mktemp("tiny") / "model")


@pytest.fixture(scope="module")
def encoder(tiny_model):
    from transformers import AutoTokenizer

    import train

    return train.ChatEncoder(AutoTokenizer.from_pretrained(tiny_model))


def long_chat(exchanges: int) -> dict:
    messages = [{"role": "system", "content": "The lamplighter of Vell."}]
    for i in range(exchanges):
        messages.append({"role": "user", "content": f"Question number {i}: what does the fog hide tonight?"})
        messages.append({"role": "assistant", "content": f"Answer {i}. She looked away before he could see her smile."})
    targets = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    return {"messages": messages, "targets": targets, "reminder": "Stay in character."}


def test_only_replies_are_learned(encoder):
    tok = encoder.tok
    messages = [{"role": "system", "content": "Card text."}, {"role": "user", "content": "Hi there."},
                {"role": "assistant", "content": "Hello, traveller."}, {"role": "user", "content": "Who are you?"},
                {"role": "assistant", "content": "Nobody you know."}]
    ids, labels = encoder.encode(messages, [2, 4])
    assert len(ids) == len(labels)
    learned = tok.decode([t for t in labels if t != -100])
    assert "Hello, traveller." in learned and "Nobody you know." in learned
    assert learned.count("<|im_end|>") == 2  # the model learns where to stop
    assert "Card" not in learned and "Who are you" not in learned and "user" not in learned


# Like Mistral Nemo's real template: the system message only shows up with the LAST user message.
NEMO_LIKE = (
    "{%- if messages[0]['role'] == 'system' %}{%- set system_message = messages[0]['content'] %}"
    "{%- set loop_messages = messages[1:] %}{%- else %}{%- set loop_messages = messages %}{%- endif %}"
    "{{- bos_token }}{%- for message in loop_messages %}{%- if message['role'] == 'user' %}"
    "{%- if loop.last and system_message is defined %}"
    "{{- '[INST]' + system_message + '\\n\\n' + message['content'] + '[/INST]' }}"
    "{%- else %}{{- '[INST]' + message['content'] + '[/INST]' }}{%- endif %}"
    "{%- elif message['role'] == 'assistant' %}{{- message['content'] + eos_token }}{%- endif %}{%- endfor %}"
)


def test_templates_that_hide_the_system_message_still_get_the_card(tiny_model, encoder):
    from transformers import AutoTokenizer

    import train

    assert not encoder.fold_system  # ChatML shows the system message as it is
    tok = AutoTokenizer.from_pretrained(tiny_model)
    tok.chat_template = NEMO_LIKE
    nemo = train.ChatEncoder(tok)
    assert nemo.fold_system
    messages = [{"role": "system", "content": "Card text."}, {"role": "user", "content": "Hi there."},
                {"role": "assistant", "content": "Hello, traveller."}, {"role": "user", "content": "Who are you?"},
                {"role": "assistant", "content": "Nobody you know."}]
    assert nemo.render(messages).startswith("<s>[INST]Card text.\n\nHi there.[/INST]Hello, traveller.<|im_end|>")
    ids, labels = nemo.encode(messages, [2, 4])
    learned = tok.decode([t for t in labels if t != -100])
    assert "Hello, traveller." in learned and "Nobody you know." in learned
    assert "Card" not in learned and "Who are you" not in learned
    pieces = train.windows(nemo, {"messages": messages, "targets": [2, 4], "reminder": "Stay."}, max_len=60)
    for start, (ids, _) in pieces:  # every piece of a long chat starts with the card
        assert tok.decode(ids).startswith("<s>[INST]Card text.\n\n")


def test_long_chats_are_split_so_every_reply_is_learned_once(encoder):
    import train

    example = long_chat(30)
    pieces = train.windows(encoder, example, max_len=400)
    assert len(pieces) > 1
    learned_total = 0
    for _, (ids, labels) in pieces:
        assert len(ids) <= 400
        text = encoder.tok.decode(ids)
        assert text.startswith("<|im_start|>system\nThe lamplighter of Vell.")
        assert text.count("[System note: Stay in character.]") == 1
        last_user = text.rindex("<|im_start|>user")
        assert text.index("[System note:") > last_user  # on the message right before the last reply
        learned_total += encoder.tok.decode([t for t in labels if t != -100]).count("<|im_end|>")
    assert learned_total == 30


def test_training_runs_and_the_lora_works_in_koboldcpp(tiny_model, tmp_path):
    """The whole chain on a tiny model: train (+ swipes), export to GGUF, load in KoboldCpp."""
    import train

    data = tmp_path / "data"
    data.mkdir()
    (data / "train.jsonl").write_text("\n".join(json.dumps(long_chat(3)) for _ in range(4)) + "\n")
    pair = {"messages": [{"role": "user", "content": "Hello?"}], "chosen": "She looked away, smiling.",
            "rejected": "Hello. How can I help you today?", "reminder": "Stay in character."}
    (data / "preferences.jsonl").write_text((json.dumps(pair) + "\n") * 3)
    out = tmp_path / "lora"
    code = train.main(["--base-model", str(tiny_model), "--cpu", "--data", str(data / "train.jsonl"),
                       "--prefs", str(data / "preferences.jsonl"), "--out", str(out), "--epochs", "2",
                       "--lr", "5e-3", "--max-len", "512", "--grad-accum", "2", "--dpo", "--dpo-lr", "3e-3",
                       "--dpo-epochs", "3"])
    assert code == 0
    assert (out / "adapter_model.safetensors").exists()
    info = json.loads((out / "muse_training.json").read_text())
    assert info["pairs"] == 3 and info["base_model"] == str(tiny_model)

    converter_dir = ROOT / "training" / "llama.cpp" / ex.KOBOLDCPP_VERSION
    try:
        ex.ensure_converter(converter_dir, log=lambda *_: None)
    except ex.ExportError as exc:
        pytest.skip(f"converter not downloadable here: {exc}")
    lora_gguf = tmp_path / "lora.gguf"
    assert ex.main(["--lora", str(out), "--out", str(lora_gguf), "--base", str(tiny_model),
                    "--converter-dir", str(converter_dir), "--no-settings"]) == 0
    assert lora_gguf.read_bytes()[:4] == b"GGUF"

    from test_integration_koboldcpp import BINARY
    if BINARY is None:
        pytest.skip("KoboldCpp not downloaded")
    base_gguf = tmp_path / "base.gguf"
    subprocess.run([sys.executable, str(converter_dir / "convert_hf_to_gguf.py"), str(tiny_model),
                    "--outfile", str(base_gguf), "--outtype", "f32"], check=True, capture_output=True)

    from conftest import free_port
    from launcher import koboldcpp

    def generate(lora):
        port = free_port()
        proc = koboldcpp.KoboldProcess(koboldcpp.build_command(BINARY, base_gguf, 1024, port, "cpu", lora),
                                       tmp_path / f"kcpp-{port}.log", port)
        proc.start()
        try:
            proc.wait_until_ready(timeout=120)
            body = {"prompt": "<|im_start|>user\nHello?<|im_end|>\n<|im_start|>assistant\n", "max_length": 16,
                    "temperature": 0.01, "top_k": 1, "rep_pen": 1.0, "sampler_seed": 1}
            req = urllib.request.Request(f"http://127.0.0.1:{port}/api/v1/generate", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.load(resp)["results"][0]["text"], proc.log_path.read_text(errors="replace")
        finally:
            proc.stop()

    plain, _ = generate(None)
    tuned, log = generate(lora_gguf)
    assert "loading lora adapter" in log
    assert plain != tuned  # the add-on really changes what the model writes
