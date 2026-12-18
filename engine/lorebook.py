"""Lorebooks: canon facts that are slipped into the prompt exactly when they matter.

A lorebook is a JSON file in the lorebooks/ folder. Each entry has keywords ("keys") and a
short piece of canon ("content"). When a keyword shows up in the recent chat, the entry is
added to the prompt as a canon note, so the model gets names, places and history right.

Besides Muse's own format, this reads lorebooks made for SillyTavern (World Info), Character
Card V2 "character_book" data (e.g. from chub.ai) and NovelAI, so community lorebooks for a
show can be dropped straight into the folder.

When does a lorebook switch on?
  * "always_active": true          -> in every chat
  * "activation_keys": [...]        -> when one of them appears in the character card or chat
  * neither (the default)           -> automatically, when the card or recent chat mentions at
                                       least two different entries (e.g. "Hawkins" and "Eleven"),
                                       so a Stranger Things lorebook stays quiet in a Naruto chat.

An entry can also have "weak_keys": words such as a first name ("Steve") that bring the entry
in once its lorebook is switched on, but are too common to switch the lorebook on by themselves.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

_REGEX_KEY = re.compile(r"^/(.+)/([imsx]*)$", re.DOTALL)


def _compile_key(key: str, case_sensitive: bool) -> re.Pattern[str] | None:
    key = key.strip()
    if not key:
        return None
    m = _REGEX_KEY.match(key)
    if m:  # SillyTavern-style /regex/flags keys
        flags = 0
        for ch in m.group(2):
            flags |= {"i": re.IGNORECASE, "m": re.MULTILINE, "s": re.DOTALL, "x": re.VERBOSE}[ch]
        try:
            return re.compile(m.group(1), flags)
        except re.error:
            return None
    flags = 0 if case_sensitive else re.IGNORECASE
    # Whole-word match that also works for keys that start/end with punctuation ("Dr.", "#1").
    return re.compile(r"(?<!\w)" + re.escape(key) + r"(?!\w)", flags)


@dataclass
class LoreEntry:
    keys: list[str]
    content: str
    name: str = ""
    priority: int = 50
    always: bool = False
    case_sensitive: bool = False
    enabled: bool = True
    weak_keys: list[str] = field(default_factory=list)
    patterns: list[re.Pattern[str]] = field(default_factory=list, repr=False)
    strict_patterns: list[re.Pattern[str]] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self.keys = [str(k) for k in self.keys if str(k).strip()]
        self.weak_keys = [str(k) for k in self.weak_keys if str(k).strip()]
        self.content = str(self.content or "").strip()
        if not self.name:
            self.name = (self.keys or self.weak_keys or ["note"])[0]
        self.patterns = [
            p for p in (_compile_key(k, self.case_sensitive) for k in self.keys + self.weak_keys) if p
        ]
        # For deciding whether a whole book should switch on, capitalised keys must match
        # with their capital letter, so "Will" (a name) is not triggered by "I will".
        # Weak keys never count for that.
        self.strict_patterns = [
            p
            for p in (_compile_key(k, self.case_sensitive or k.strip()[:1].isupper()) for k in self.keys)
            if p
        ]

    def matches(self, text: str, strict: bool = False) -> bool:
        pats = self.strict_patterns if strict else self.patterns
        return any(p.search(text) for p in pats)

    def latest_match(self, texts: list[str]) -> int:
        """Index of the most recent text (oldest first) that mentions this entry, or -1."""
        for i in range(len(texts) - 1, -1, -1):
            if self.matches(texts[i]):
                return i
        return -1


@dataclass
class Lorebook:
    name: str
    entries: list[LoreEntry]
    activation_keys: list[str] = field(default_factory=list)
    always_active: bool = False
    path: str = ""
    activation_patterns: list[re.Pattern[str]] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self.activation_patterns = [
            p for p in (_compile_key(k, False) for k in self.activation_keys) if p
        ]

    def is_active(self, card_text: str, chat_text: str) -> bool:
        if self.always_active:
            return True
        haystack = card_text + "\n" + chat_text
        if self.activation_patterns:
            return any(p.search(haystack) for p in self.activation_patterns)
        live = [e for e in self.entries if e.enabled and not e.always]
        needed = min(2, len(live))
        if needed == 0:
            return bool(self.entries)
        hits = 0
        for entry in live:
            if entry.matches(haystack, strict=True):
                hits += 1
                if hits >= needed:
                    return True
        return False


# ----------------------------------------------------------------------------- loading


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [k.strip() for k in value.split(",") if k.strip()]
    return [str(v) for v in value if str(v).strip()]


def _entry_from_any(raw: dict[str, Any]) -> LoreEntry | None:
    """Read one entry in Muse, SillyTavern, Character Card V2 or NovelAI shape."""
    content = raw.get("content", raw.get("text", raw.get("entry", "")))
    keys = _as_list(raw.get("keys", raw.get("key", [])))
    weak_keys = _as_list(raw.get("weak_keys"))
    if not str(content or "").strip():
        return None
    name = str(raw.get("name") or raw.get("comment") or raw.get("displayName") or "").strip()
    always = bool(raw.get("always", raw.get("constant", raw.get("forceActivation", False))))
    if not keys and not weak_keys and not always:
        return None
    enabled = raw.get("enabled", True)
    if raw.get("disable") is True:
        enabled = False
    case_sensitive = raw.get("case_sensitive", raw.get("caseSensitive"))
    priority = raw.get("priority")
    if priority is None:
        priority = raw.get("order", raw.get("insertion_order", 50))
    try:
        priority = int(priority)
    except (TypeError, ValueError):
        priority = 50
    return LoreEntry(
        keys=keys,
        content=str(content),
        name=name,
        priority=priority,
        always=always,
        case_sensitive=bool(case_sensitive),
        enabled=enabled is not False,
        weak_keys=weak_keys,
    )


def parse_lorebook(data: Any, fallback_name: str, path: str = "") -> Lorebook:
    if not isinstance(data, dict):
        raise ValueError("a lorebook must be a JSON object")
    # A whole character card (V2/V3) that carries a lorebook inside it.
    if isinstance(data.get("data"), dict) and isinstance(data["data"].get("character_book"), dict):
        data = data["data"]["character_book"]
    elif isinstance(data.get("character_book"), dict):
        data = data["character_book"]

    raw_entries = data.get("entries", [])
    if isinstance(raw_entries, dict):  # SillyTavern keeps entries in a {"0": {...}} map
        raw_entries = list(raw_entries.values())
    if not isinstance(raw_entries, list):
        raise ValueError("'entries' must be a list")

    entries = [e for e in (_entry_from_any(r) for r in raw_entries if isinstance(r, dict)) if e]
    return Lorebook(
        name=str(data.get("name") or fallback_name),
        entries=entries,
        activation_keys=_as_list(data.get("activation_keys")),
        always_active=bool(data.get("always_active", False)),
        path=path,
    )


def load_lorebook_file(path: Path) -> Lorebook:
    with open(path, encoding="utf-8-sig") as fh:
        data = json.load(fh)
    return parse_lorebook(data, fallback_name=path.stem.replace("_", " ").replace("-", " "), path=str(path))


class LoreLibrary:
    """All lorebooks in a folder. Files are re-read automatically when they change."""

    def __init__(self, folder: Path | None, log=print):
        self.folder = folder
        self.log = log
        self.books: list[Lorebook] = []
        self._stamp: tuple = ()
        self.refresh()

    def _scan(self) -> list[Path]:
        if not self.folder or not self.folder.is_dir():
            return []
        return sorted(
            p for p in self.folder.rglob("*")
            if p.suffix.lower() in (".json", ".lorebook") and p.is_file() and not p.name.startswith(".")
        )

    def refresh(self) -> None:
        files = self._scan()
        stamp = tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in files)
        if stamp == self._stamp:
            return
        self._stamp = stamp
        books: list[Lorebook] = []
        for path in files:
            try:
                book = load_lorebook_file(path)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                self.log(f"  ! Skipping lorebook {path.name}: {exc}")
                continue
            if book.entries:
                books.append(book)
        self.books = books

    def select(
        self,
        card_text: str,
        chat_texts: list[str],
        budget_chars: int,
    ) -> list[tuple[Lorebook, LoreEntry]]:
        """Pick the entries to inject: most important first, then most recently mentioned."""
        self.refresh()
        chat_joined = "\n".join(chat_texts)
        scored: list[tuple[int, int, int, Lorebook, LoreEntry]] = []
        order = 0
        for book in self.books:
            if not book.is_active(card_text, chat_joined):
                continue
            for entry in book.entries:
                if not entry.enabled:
                    continue
                if entry.always:
                    recency = len(chat_texts)
                else:
                    recency = entry.latest_match(chat_texts)
                    if recency < 0:
                        continue
                order += 1
                scored.append((entry.priority, recency, -order, book, entry))
        scored.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)

        chosen: list[tuple[Lorebook, LoreEntry]] = []
        seen: set[str] = set()
        used = 0
        for _, _, _, book, entry in scored:
            if entry.content in seen:
                continue
            cost = len(entry.content) + len(entry.name) + 8
            if used + cost > budget_chars:
                continue
            chosen.append((book, entry))
            seen.add(entry.content)
            used += cost
        return chosen


def format_lore(selected: Iterable[tuple[Lorebook, LoreEntry]]) -> str:
    lines = [f"- {entry.name}: {entry.content}" for _, entry in selected]
    if not lines:
        return ""
    return (
        "[Canon notes: true facts about this story's world that matter right now. Weave them in "
        "naturally when relevant; never recite them as a list.\n" + "\n".join(lines) + "]"
    )
