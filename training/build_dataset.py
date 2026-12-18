#!/usr/bin/env python3
"""Build a training set from your best roleplay: the example chats plus your own saved chats.

Sources
  training/examples/*.md, *.json, *.jsonl   hand-picked example conversations (some included;
                                            add your own favourites)
  data/chats/*.jsonl                        chats Muse saved while you played, if
                                            "save_chats_for_training" is true in settings.json

How it reads your saved chats
  * A reply you answered, so the chat went on, counts as approved: it is learned.
  * When you swiped (asked again for the same moment), the reply you kept is "chosen" and the
    ones you swiped away are "rejected". If you edited the reply, your edited version is the
    chosen one. These pairs teach the model your taste (train.py --dpo).
  * The greeting (written by the bot's creator) is not learned, and neither is the last reply
    of a chat (you may never have answered it), unless you pass --include-last.
  * Rerolls, retries and chats that grew longer are de-duplicated.

Each example is built the way Muse builds prompts (director prompt + character card; train.py
adds the reminder to the right message), so what the model learns matches how it is used.

Output: training/data/train.jsonl (+ preferences.jsonl when you have swipes). One JSON object
per line: {"messages": [...], "targets": [indexes of the replies to learn], "reminder": "..."}.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.prompting import (  # noqa: E402
    OPENING_PLACEHOLDER,
    build_system_prompt,
    clean_messages,
    estimate_tokens,
    normalize_turns,
    split_system,
)
from engine.server import TextFile  # noqa: E402
from engine.settings import load_settings, resolve_path  # noqa: E402

ROLE_LINE = re.compile(r"^###\s*(system|user|assistant)\s*$", re.I | re.M)
SHAREGPT_ROLES = {"system": "system", "human": "user", "user": "user", "gpt": "assistant",
                  "assistant": "assistant", "bot": "assistant", "model": "assistant"}


def norm(text: str) -> str:
    return " ".join(str(text).split())


# ----------------------------------------------------------------------------- reading sources


def parse_markdown_chat(text: str) -> list[dict[str, str]]:
    """'### system / ### user / ### assistant' sections -> messages."""
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    marks = list(ROLE_LINE.finditer(text))
    messages = []
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        content = text[m.end():end].strip()
        if content:
            messages.append({"role": m.group(1).lower(), "content": content})
    return messages


def _messages_from_json(obj) -> list[dict[str, str]] | None:
    if isinstance(obj, dict) and isinstance(obj.get("messages"), list):
        return clean_messages(obj["messages"])
    if isinstance(obj, dict) and isinstance(obj.get("conversations"), list):  # ShareGPT
        out = []
        for turn in obj["conversations"]:
            if isinstance(turn, dict):
                role = SHAREGPT_ROLES.get(str(turn.get("from", turn.get("role", ""))).lower())
                if role:
                    out.append({"role": role, "content": str(turn.get("value", turn.get("content", "")))})
        return out
    if isinstance(obj, list) and all(isinstance(m, dict) and "role" in m for m in obj):
        return clean_messages(obj)
    return None


def load_examples(folder: Path, log=print) -> list[tuple[str, list[dict[str, str]]]]:
    """Hand-picked example conversations: (source name, messages)."""
    found = []
    if not folder.is_dir():
        return found
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.name.startswith((".", "_")) or path.name.lower() == "readme.md":
            continue
        try:
            text = path.read_text(encoding="utf-8-sig")
            if path.suffix.lower() == ".md":
                convos = [parse_markdown_chat(text)]
            elif path.suffix.lower() == ".json":
                data = json.loads(text)
                single = _messages_from_json(data)
                if single is not None:
                    convos = [single]
                else:
                    convos = [_messages_from_json(x) for x in data] if isinstance(data, list) else []
            elif path.suffix.lower() == ".jsonl":
                convos = [_messages_from_json(json.loads(line)) for line in text.splitlines() if line.strip()]
            else:
                continue
        except (OSError, ValueError) as exc:
            log(f"  ! Skipping {path.name}: {exc}")
            continue
        for i, messages in enumerate(c for c in convos if c):
            if any(m["role"] == "assistant" and m["content"].strip() for m in messages):
                found.append((f"{path.name}#{i + 1}" if len(convos) > 1 else path.name, messages))
    return found


def load_chat_logs(folder: Path, log=print) -> list[dict]:
    records = []
    if not folder.is_dir():
        return records
    for path in sorted(folder.glob("*.jsonl")):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                log(f"  ! {path.name} line {number} is damaged; skipped")
                continue
            if isinstance(rec, dict) and isinstance(rec.get("messages"), list) and str(rec.get("reply", "")).strip():
                records.append(rec)
    records.sort(key=lambda r: str(r.get("time", "")))
    return records


# ----------------------------------------------------------------------------- understanding saved chats


class Thread:
    """One saved request: the card, the chat turns sent, and the reply Muse gave."""

    def __init__(self, record: dict):
        card, chat = split_system(clean_messages(record["messages"]))
        self.card = card
        self.turns = [m for m in chat if m["content"].strip()]
        self.reply = str(record["reply"])
        # hashes[k] identifies the first k turns, so prefixes can be compared quickly
        self.hashes = [""]
        h = hashlib.sha1()
        for m in self.turns:
            h.update(f"\x00{m['role']}\x01{norm(m['content'])}".encode())
            self.hashes.append(h.copy().hexdigest())

    @property
    def key(self) -> str:
        return self.hashes[-1]


def analyse_logs(records: list[dict]) -> tuple[list[Thread], list[tuple[Thread, str, list[str]]]]:
    """Return (final threads, preference groups).

    final threads: requests that no later request continues (each holds approved replies).
    preference groups: (request, chosen reply, [rejected replies]) from swipes.
    """
    threads = [Thread(r) for r in records]
    proper_prefixes = set()
    for t in threads:
        proper_prefixes.update(t.hashes[1:-1])
    finals, seen = [], set()
    for t in reversed(threads):  # newest first, so the latest card wins
        if t.turns and t.key not in proper_prefixes and t.key not in seen:
            seen.add(t.key)
            finals.append(t)
    finals.reverse()

    groups: dict[str, list[Thread]] = {}
    for t in threads:
        if t.turns and t.turns[-1]["role"] == "user":
            groups.setdefault(t.key, []).append(t)
    # The reply that really follows each request in the chat history (kept, maybe edited).
    continuations: dict[str, dict[str, str]] = {}
    for t in threads:
        for k in range(1, len(t.turns)):
            if t.turns[k]["role"] == "assistant" and t.turns[k - 1]["role"] == "user":
                text = t.turns[k]["content"]
                continuations.setdefault(t.hashes[k], {})[norm(text)] = text

    prefs = []
    for key, group in groups.items():
        replies = {norm(t.reply): t.reply for t in group}
        for chosen_norm, chosen in sorted(continuations.get(key, {}).items()):
            # Replies that are (nearly) the kept one aren't "rejected": Janitor may tidy a reply,
            # and a light edit says little. Swiped-away replies and big edits are.
            rejected = [reply for reply_norm, reply in replies.items() if not same_reply(reply_norm, chosen_norm)]
            if rejected:
                prefs.append((group[-1], chosen, rejected))
    return finals, prefs


def same_reply(a: str, b: str, threshold: float = 0.9) -> bool:
    if a == b:
        return True
    matcher = difflib.SequenceMatcher(None, a.split(), b.split(), autojunk=False)
    return matcher.quick_ratio() >= threshold and matcher.ratio() >= threshold


# ----------------------------------------------------------------------------- building examples


def build_example(card: str, turns: list[dict[str, str]], director: str, reminder: str,
                  skip_greeting: bool, extra_reply: str | None = None) -> dict | None:
    """Messages exactly as Muse would send them, plus which assistant messages to learn."""
    chat = [dict(m) for m in turns]
    if extra_reply is not None:
        chat.append({"role": "assistant", "content": extra_reply})
    chat = normalize_turns(chat)
    targets = [i for i, m in enumerate(chat) if m["role"] == "assistant" and m["content"].strip()]
    if skip_greeting and targets and chat[targets[0] - 1]["content"] == OPENING_PLACEHOLDER:
        targets = targets[1:]
    if not targets:
        return None
    # Fingerprints of each learned reply with the chat before it, to learn each reply only once.
    keys = [
        hashlib.sha1(json.dumps([(m["role"], norm(m["content"])) for m in chat[: i + 1]]).encode()).hexdigest()
        for i in targets
    ]
    chat = chat[: targets[-1] + 1]
    system = build_system_prompt(director, card)
    messages = ([{"role": "system", "content": system}] if system else []) + chat
    offset = 1 if system else 0
    example = {"messages": messages, "targets": [i + offset for i in targets], "_keys": keys}
    if reminder:
        example["reminder"] = reminder
    return example


def build(args: argparse.Namespace, log=print) -> dict:
    settings = load_settings()
    rp = settings["roleplay"]
    director = "" if args.no_director else TextFile(resolve_path(rp["director_prompt"])).get()
    reminder = "" if args.no_director else TextFile(resolve_path(rp["reminder"])).get()

    train, prefs = [], []
    examples = load_examples(Path(args.examples), log)
    for source, messages in examples:
        card, chat = split_system(messages)
        ex = build_example(card, chat, director, reminder, skip_greeting=False)
        if ex:
            ex.pop("_keys")
            ex["source"] = f"example:{source}"
            train.extend([ex] * max(1, args.example_weight))

    records = [] if args.no_chats else load_chat_logs(Path(args.chats), log)
    finals, groups = analyse_logs(records)
    learned: set[str] = set()
    for thread in finals:
        ex = build_example(thread.card, thread.turns, director, reminder, skip_greeting=True,
                           extra_reply=thread.reply if args.include_last else None)
        if not ex:
            continue
        # A reply shared by two branches of the same chat is learned once.
        fresh = []
        for i, key in zip(ex["targets"], ex.pop("_keys")):
            if key not in learned:
                learned.add(key)
                fresh.append(i)
        if fresh:
            ex["targets"] = fresh
            ex["source"] = "chat"
            train.append(ex)
    for thread, chosen, rejected in groups:
        system = build_system_prompt(director, thread.card)
        chat = normalize_turns([dict(m) for m in thread.turns])
        prompt = ([{"role": "system", "content": system}] if system else []) + chat
        for bad in rejected:
            pair = {"messages": prompt, "chosen": chosen, "rejected": bad}
            if reminder:
                pair["reminder"] = reminder
            prefs.append(pair)

    random.Random(args.seed).shuffle(train)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "train.jsonl", "w", encoding="utf-8") as fh:
        for ex in train:
            fh.write(json.dumps(ex, ensure_ascii=False) + "\n")
    pref_path = out / "preferences.jsonl"
    if prefs:
        with open(pref_path, "w", encoding="utf-8") as fh:
            for p in prefs:
                fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    elif pref_path.exists():
        pref_path.unlink()

    stats = {
        "examples": len(examples),
        "saved_requests": len(records),
        "chats": sum(1 for ex in train if ex["source"] == "chat"),
        "training_conversations": len(train),
        "replies_to_learn": sum(len(ex["targets"]) for ex in train),
        "preference_pairs": len(prefs),
        "approx_tokens": sum(estimate_tokens(m["content"]) + 6 for ex in train for m in ex["messages"]),
    }
    log(f"Example conversations: {stats['examples']}   Saved replies read: {stats['saved_requests']}")
    log(f"Training set: {stats['training_conversations']} conversations, {stats['replies_to_learn']} replies "
        f"to learn (~{stats['approx_tokens']:,} tokens)")
    log(f"Preference pairs from your swipes: {stats['preference_pairs']}")
    log(f"Saved to {out / 'train.jsonl'}" + (f" and {pref_path}" if prefs else ""))
    if stats["replies_to_learn"] < 200:
        log("Tip: a few hundred good replies make a real difference; a handful mostly teaches the format.")
    return stats


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--examples", default=str(ROOT / "training" / "examples"), help="folder of example chats")
    p.add_argument("--chats", default=None, help="folder of saved chats (default: from settings.json)")
    p.add_argument("--out", default=str(ROOT / "training" / "data"), help="output folder")
    p.add_argument("--no-chats", action="store_true", help="only use the example conversations")
    p.add_argument("--include-last", action="store_true", help="also learn the last reply of each chat")
    p.add_argument("--example-weight", type=int, default=2, help="repeat each example this many times")
    p.add_argument("--no-director", action="store_true",
                   help="leave out the director prompt and reminder (to bake the style into the model)")
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args(argv)
    if args.chats is None:
        args.chats = str(resolve_path(load_settings()["roleplay"]["chats_folder"]))
    build(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
