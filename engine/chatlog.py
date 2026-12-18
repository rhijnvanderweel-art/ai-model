"""Optional: save chats on this PC as training data for your own fine-tune.

Off by default. Turn it on with "save_chats_for_training": true in settings.json.
Each reply is stored as one line in data/chats/YYYY-MM-DD.jsonl together with the messages
Janitor AI sent (the card and the chat so far). Nothing ever leaves your computer.
training/build_dataset.py later removes duplicates (rerolls, chats that grew longer).
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any


class ChatLogger:
    def __init__(self, folder: Path):
        self.folder = folder
        self._lock = threading.Lock()

    def save(self, messages: list[dict[str, str]], reply: str, meta: dict[str, Any] | None = None) -> None:
        if not reply.strip():
            return
        record = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "messages": messages,
            "reply": reply,
        }
        if meta:
            record["meta"] = meta
        line = json.dumps(record, ensure_ascii=False)
        path = self.folder / (time.strftime("%Y-%m-%d") + ".jsonl")
        with self._lock:
            self.folder.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
