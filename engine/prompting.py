"""Turning Janitor AI's messages into the best possible prompt for the model.

What happens to every request:
  1. All system messages (Janitor's character card, persona, custom prompt) are gathered.
  2. One system message is built: the director prompt, then the card.
  3. The chat is tidied up so that every chat template accepts it (some refuse a chat that
     starts with the character's greeting, or two messages in a row from the same side).
  4. Canon notes from the lorebooks and a short "stay in character" reminder are attached
     to your latest message. If that message skips ahead in time ("Two weeks later..."), a
     note says so plainly, or the model tends to carry on with the old scene.
  5. If the chat is too long for the model's memory, the oldest messages are dropped, never
     the instructions or the character card.

Why the notes go at the end: the model pays the most attention there, it works with every
chat template, and the start of the prompt stays the same from turn to turn, so KoboldCpp can
reuse its cache instead of re-reading the whole chat before every reply.
"""

from __future__ import annotations

import re
from typing import Any, Callable

ROLE_ALIASES = {
    "system": "system",
    "developer": "system",
    "user": "user",
    "human": "user",
    "assistant": "assistant",
    "model": "assistant",
    "bot": "assistant",
    "char": "assistant",
}

OPENING_PLACEHOLDER = "(The roleplay begins.)"


def flatten_content(content: Any) -> str:
    """OpenAI content can be a string or a list of parts; we only need the text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") in (None, "text", "input_text"):
                parts.append(str(part.get("text", "")))
        return "\n".join(p for p in parts if p)
    return str(content)


def clean_messages(messages: Any) -> list[dict[str, str]]:
    """Keep role + text only, with known role names. Tool messages are dropped."""
    out: list[dict[str, str]] = []
    if not isinstance(messages, list):
        return out
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = ROLE_ALIASES.get(str(msg.get("role", "user")).lower())
        if role is None:
            continue
        out.append({"role": role, "content": flatten_content(msg.get("content"))})
    return out


def split_system(messages: list[dict[str, str]]) -> tuple[str, list[dict[str, str]]]:
    system_parts = [m["content"].strip() for m in messages if m["role"] == "system" and m["content"].strip()]
    chat = [dict(m) for m in messages if m["role"] != "system"]
    return "\n\n".join(system_parts), chat


def normalize_turns(chat: list[dict[str, str]]) -> list[dict[str, str]]:
    """Make the chat start with a user turn and alternate user/assistant."""
    merged: list[dict[str, str]] = []
    for msg in chat:
        text = msg["content"]
        if merged and merged[-1]["role"] == msg["role"]:
            if text.strip():
                joined = merged[-1]["content"].rstrip()
                merged[-1]["content"] = (joined + "\n\n" + text.lstrip()) if joined else text
            continue
        merged.append({"role": msg["role"], "content": text})
    # Drop empty user turns, except a trailing empty assistant turn (a "continue" request).
    merged = [
        m for i, m in enumerate(merged)
        if m["content"].strip() or (m["role"] == "assistant" and i == len(merged) - 1)
    ]
    # Removing empties can create new neighbours with the same role: merge once more.
    if any(a["role"] == b["role"] for a, b in zip(merged, merged[1:])):
        return normalize_turns(merged)
    if not merged or merged[0]["role"] != "user":
        merged.insert(0, {"role": "user", "content": OPENING_PLACEHOLDER})
    return merged


def build_system_prompt(director: str, card_text: str) -> str:
    parts = []
    if director.strip():
        parts.append(director.strip())
    if card_text.strip():
        parts.append("# The story\n\n" + card_text.strip())
    return "\n\n".join(parts)


# Time skips. Muse looks for them at the start of a sentence in the user's narration (inside
# *asterisks* if the message uses them, otherwise outside "quotes"), on a heading line of their
# own ("TWO WEEKS LATER"), and in plain requests ("time skip", "skip ahead two weeks"). A line of
# dialogue like "See you two weeks later!" doesn't count. When in doubt it stays quiet: a missed
# skip still has the director's rules, but a wrong one would end a scene the user is still in.
_TS_NUM = (r"(?:a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|"
           r"thirty|a\s+few|(?:a\s+)?couple(?:\s+of)?|few|several|many|some|\d+)")
_TS_UNIT = r"(?:minutes?|hours?|days?|nights?|weeks?|months?|years?|decades?|centur(?:y|ies))"
_TS_LONG_UNIT = r"(?:hours?|days?|nights?|weeks?|months?|years?|decades?|centur(?:y|ies))"
_TS_PART = r"(?:morning|day|evening|night|afternoon|week|month|year|spring|summer|autumn|fall|winter)"
_TS_SKIP = (
    rf"(?:{_TS_NUM}\s+)?{_TS_UNIT}\s+later"
    r"|(?:some|much|a\s+little)\s+time\s+later|a\s+while\s+later|after\s+a\s+while"
    rf"|after\s+{_TS_NUM}\s+{_TS_UNIT}"
    rf"|(?:after|over|during|in)\s+the\s+(?:next|following)\s+(?:{_TS_NUM}\s+)?{_TS_LONG_UNIT}"
    rf"|(?:the\s+)?(?:(?:next|following)\s+)?(?:{_TS_NUM}\s+)?{_TS_UNIT}\s+(?:ha(?:ve|s|d)\s+)?"
    r"(?:pass(?:es|ed)?|(?:go(?:es)?|gone|went|fl(?:y|ies|ew|own)|slip(?:s|ped)?)\s+by)"
    rf"|{_TS_UNIT}\s+turn(?:s|ed)?\s+into\s+{_TS_UNIT}"
    r"|time\s+pass(?:es|ed)"
    rf"|(?:the\s+)?(?:next|following)\s+(?:{_TS_NUM}\s+{_TS_LONG_UNIT}|{_TS_PART})"
    r"|later\s+(?:that|the\s+same)\s+(?:day|night|evening|morning|afternoon|week)"
    r"|by\s+(?:the\s+next\s+)?(?:morning|dawn|daybreak|sunrise|nightfall|sundown)"
)
_TIME_SKIP = re.compile(
    r"(?:(?:and|then|so|but)[,\s]+)*"
    r"(?:(?:exactly|about|around|roughly|almost|nearly|barely|only|just|over|more\s+than|less\s+than)\s+)?"
    rf"(?P<skip>{_TS_SKIP})\b",
    re.IGNORECASE,
)
_TIME_SKIP_ASK = re.compile(
    rf"\btime[\s-]?skip(?:s|ped)?\b(?:\s*[:(\u2013\u2014-]?\s*(?:of\s+)?{_TS_NUM}\s+{_TS_UNIT}\b)?"
    r"|\b(?:fast[\s-]?forward(?:ing)?(?:\s+(?:to|by))?|skip(?:ping)?\s+(?:(?:ahead|forward)(?:\s+(?:to|by))?|to))\s+"
    rf"(?P<target>(?:the\s+)?(?:next|following)\s+{_TS_PART}|{_TS_NUM}\s+{_TS_UNIT}(?:\s+later)?)\b",
    re.IGNORECASE,
)
_AFTER_SKIP = re.compile(r"\s*(?:$|[,.;:!?\u2026\u2014\u2013)\]~*-])")
_SENTENCES = re.compile(r"(?<=[.!?\u2026])\s+|\n+")
_LEAD = "_~([{<#>\u2014\u2013- \t"


def find_time_skip(text: str) -> str:
    """The time skip the user narrated, such as "Two weeks later", or "" if there is none."""
    if text.count("*") >= 2:
        spans, marked = re.findall(r"\*+([^*]+)\*+", text), True
        # Outside the *narration* is speech, except a heading on a line of its own: "TWO WEEKS LATER".
        headings = re.sub(r"\*+[^*]+\*+", "\n", text).splitlines()
    else:
        spans, marked = [re.sub(r'"[^"]*"|\u201c[^\u201d]*\u201d', " ", text)], False
        headings = []
    for span in spans:
        for sentence in _SENTENCES.split(span):
            sentence = sentence.strip().lstrip(_LEAD).strip()
            match = _TIME_SKIP.match(sentence)
            # Without *asterisks* it could be dialogue, so it must stand on its own: "Two weeks later."
            if match and (marked or _AFTER_SKIP.match(sentence, match.end())):
                return match.group("skip")
    for line in headings:
        line = line.strip().lstrip(_LEAD)
        match = _TIME_SKIP.match(line)
        if match and not re.search(r"\w", line[match.end():]):
            return match.group("skip")
    ask = _TIME_SKIP_ASK.search(text)
    if ask:
        return (ask.group("target") or ask.group(0)).strip()
    return ""


def time_skip_note(skip: str) -> str:
    """The note for a time skip. Minutes or hours later is a short hop; anything longer ends the scene."""
    if re.search(r"\b(?:minutes?|hours?|while)\b", skip, re.IGNORECASE):
        return (
            f'[System note: Time skip ("{skip}"). The story jumps ahead to that moment. Open the reply there '
            "and make clear in the first lines what changed in the meantime. Don't continue the old moment "
            "or play out what happened in between.]"
        )
    return (
        f'[System note: Time skip ("{skip}"). The story jumps ahead, and the last scene is over. Open the '
        "reply at the new moment and make clear in the first lines when and where we are (if the user "
        "didn't say where, pick what fits the story). Let the time that passed show: wounds healed or not, "
        "travel, news, changed moods and plans. Don't continue or replay the old scene.]"
    )


def attach_notes(chat: list[dict[str, str]], lore_text: str, reminder: str, time_skips: bool = True) -> str:
    """Append canon notes, a time-skip note and the reminder to the latest user message.

    Returns the time skip it noticed in that message ("" if none).
    """
    notes = []
    if lore_text.strip():
        notes.append(lore_text.strip())
    skip = ""
    if time_skips and chat and chat[-1]["role"] == "user":  # not when the model continues its own reply
        skip = find_time_skip(chat[-1]["content"])
        if skip:
            notes.append(time_skip_note(skip))
    if reminder.strip():
        notes.append("[System note: " + reminder.strip() + "]")
    if not notes:
        return skip
    for msg in reversed(chat):
        if msg["role"] == "user":
            msg["content"] = msg["content"].rstrip() + "\n\n" + "\n\n".join(notes)
            break
    return skip


def estimate_tokens(text: str) -> int:
    """Rough token count that leans high. Non-Latin scripts use more tokens per character."""
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    other = len(text) - ascii_chars
    return int(ascii_chars / 3.5 + other * 0.9) + 1


def conversation_tokens(messages: list[dict[str, str]], counter: Callable[[str], int] = estimate_tokens) -> int:
    return sum(counter(m["content"]) + 6 for m in messages)


def fit_to_budget(
    system_prompt: str,
    chat: list[dict[str, str]],
    budget_tokens: int,
    counter: Callable[[str], int] = estimate_tokens,
) -> tuple[list[dict[str, str]], int]:
    """Drop the oldest chat messages until the prompt fits. Returns (chat, how many dropped).

    The system prompt (instructions + character card) and the latest exchange, which carries
    the canon notes and the reminder, are always kept.
    """
    fixed = counter(system_prompt) + 6
    costs = [counter(m["content"]) + 6 for m in chat]
    total = fixed + sum(costs)
    dropped = 0
    chat = list(chat)
    while total > budget_tokens and len(chat) > 2:
        chat.pop(0)
        total -= costs.pop(0)
        dropped += 1
    if dropped:
        # The first remaining message might now be the character's: fix the turn order.
        before = len(chat)
        chat = normalize_turns(chat)
        if len(chat) > before:
            costs.insert(0, counter(chat[0]["content"]) + 6)
    return chat, dropped


def assemble(
    messages: Any,
    director: str,
    reminder: str,
    lore_text: str,
    budget_tokens: int,
    counter: Callable[[str], int] = estimate_tokens,
    time_skips: bool = True,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Build the final message list for the model. Returns (messages, stats)."""
    cleaned = clean_messages(messages)
    card_text, chat = split_system(cleaned)
    chat = normalize_turns(chat)
    skip = attach_notes(chat, lore_text, reminder, time_skips)
    system_prompt = build_system_prompt(director, card_text)
    chat, dropped = fit_to_budget(system_prompt, chat, budget_tokens, counter)
    final = [{"role": "system", "content": system_prompt}] + chat
    stats = {"dropped_messages": dropped, "prompt_tokens_estimate": conversation_tokens(final, counter),
             "time_skip": skip}
    return final, stats


def chat_texts_for_scan(messages: Any, depth: int) -> tuple[str, list[str]]:
    """Card text and the last `depth` chat messages (oldest first), for lorebook matching."""
    cleaned = clean_messages(messages)
    card_text, chat = split_system(cleaned)
    texts = [m["content"] for m in chat if m["content"].strip()]
    return card_text, texts[-depth:] if depth > 0 else []
