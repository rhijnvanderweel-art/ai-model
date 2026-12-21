"""Settings: built-in defaults, merged with the user's settings.json.

settings.json is created on the first run. Anything missing from it falls back to the
defaults below, so new options in a later version work without editing the file.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SETTINGS_FILE = ROOT / "settings.json"
SETTINGS_VERSION = 4

# Defaults that changed after people's settings.json files were written. A value still equal to
# the old default was never touched by its owner, so it moves to the new default (once).
CHANGED_DEFAULTS: dict[int, list[tuple[tuple[str, ...], Any, Any]]] = {
    # XTC sometimes throws away the most likely words on purpose. That livens up prose, but it
    # also swaps names and facts (the wrong character shows up, a villain says what they never
    # would), so it's off by default now.
    2: [(("sampler", "xtc_probability"), 0.3, 0.0)],
    # A higher min_p drops the long tail of unlikely words: fewer invented facts and odd turns.
    3: [(("sampler", "min_p"), 0.05, 0.1)],
    # The plan gained a "When and where" line (for time skips); big scenes need the extra room.
    4: [(("roleplay", "plan_max_tokens"), 300, 340)],
}

DEFAULTS: dict[str, Any] = {
    "settings_version": SETTINGS_VERSION,
    "model": {
        # Filled in by start.py on the first run (or with --choose-model).
        "id": None,
        "file": None,
        "url": None,
        "context_size": 16384,
        # Your own fine-tune, made with the scripts in training/ (a .gguf LoRA file).
        "lora": None,
        # The original Hugging Face model behind the GGUF file, used by training/train.py.
        "hf_base": None,
    },
    "backend": {
        # When true, start.py downloads and starts KoboldCpp for you.
        "launch_koboldcpp": True,
        # auto | cuda | vulkan | metal | cpu
        "gpu": "auto",
        # true = use KoboldCpp's build for older processors (if it crashes with "illegal instruction").
        "old_cpu": False,
        "port": 5001,
        # Any OpenAI-compatible chat endpoint works here (KoboldCpp, Ollama, LM Studio, llama.cpp).
        "url": "http://127.0.0.1:5001/v1/chat/completions",
        # koboldcpp enables extras such as phrase banning and stopping a reply early.
        "type": "koboldcpp",
        # Only for Ollama / LM Studio / other servers: the model name they expect.
        "model": None,
        "api_key": None,
        # Extra command-line flags for KoboldCpp, e.g. ["--threads", "8"].
        "extra_args": [],
        "timeout_seconds": 900,
    },
    "server": {
        "host": "127.0.0.1",
        "port": 5050,
        # Generated on the first run. This is the key you paste into Janitor AI.
        "api_key": None,
        # The model name to type into Janitor AI. Anything works; this is just what we report.
        "model_name": "muse",
        # Make a public https link with a free Cloudflare tunnel (Janitor AI needs one).
        "tunnel": True,
        # Optional permanent link (see README, "Permanent link"): a Cloudflare tunnel token
        # and the https address you gave it in the Cloudflare dashboard.
        "cloudflare_tunnel_token": None,
        "public_url": None,
    },
    "roleplay": {
        "director_prompt": "prompts/director.md",
        "reminder": "prompts/reminder.md",
        "use_reminder": True,
        # Ban cliche phrases ("shivers down her spine"...) while the model writes. KoboldCpp only.
        "anti_slop": True,
        "banned_phrases": "prompts/banned_phrases.txt",
        # The longest a reply may get, in tokens (about 0.75 words each). It's only a ceiling: the
        # model still ends a reply when the moment is done. Janitor AI's "Max new tokens" can raise it.
        "default_max_tokens": 900,
        # true = a lower "Max new tokens" in Janitor AI shortens replies too. Off by default, because
        # it cuts big moments short.
        "janitor_can_shorten_replies": False,
        "trim_incomplete_sentences": True,
        "lorebooks_folder": "lorebooks",
        "lore_budget_tokens": 1200,
        # How many recent messages are scanned for lorebook keywords.
        "lore_scan_depth": 6,
        # When your message skips ahead ("*Two weeks later.*", "The next morning, ..."), tell the
        # model plainly that the old scene is over, so it starts at the new moment.
        "notice_time_skips": True,
        # Think before writing: the model first plans each reply in a few private lines (what
        # just happened, who is here and in what state, who reacts how and in what order), then
        # writes it. Better-ordered, more consistent replies for a little extra time (on a slow
        # PC up to a minute). The plan is never shown in the chat. false = write right away.
        "plan_scenes": True,
        "planner_prompt": "prompts/planner.md",
        "plan_max_tokens": 340,
        "plan_temperature": 0.6,
        # true = also print each plan in the Muse window (handy to see what the model is thinking).
        "show_plans": False,
        # Save your chats on this PC so you can train your own model on them later.
        "save_chats_for_training": False,
        "chats_folder": "data/chats",
    },
    "sampler": {
        # Only used when Janitor AI does not send its own value (or force_sampler is true).
        "temperature": 0.9,
        # The settings below are not in Janitor AI's menu; Muse adds them for you.
        # Words less likely than this share of the likeliest word are never picked. Higher is
        # steadier and more coherent; lower is more surprising.
        "min_p": 0.1,
        "top_p": 1.0,
        "top_k": 0,
        "rep_pen": 1.03,
        "rep_pen_range": 2048,
        "dry_multiplier": 0.8,
        "dry_base": 1.75,
        "dry_allowed_length": 2,
        "dry_sequence_breakers": ["\n", ":", "\"", "*"],
        # XTC (off at 0): sometimes skips the likeliest words for more surprising prose, at the
        # cost of accuracy. Try 0.1 / 0.3 with a big model if replies feel too predictable.
        "xtc_threshold": 0.1,
        "xtc_probability": 0.0,
    },
    # true = always use the sampler values above, even when Janitor AI sends its own.
    "force_sampler": False,
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of base with override's values on top (nested dicts merged)."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


class SettingsError(Exception):
    pass


def upgrade(user: dict[str, Any]) -> dict[str, Any]:
    """Move untouched old defaults in a settings.json from an older Muse to today's defaults."""
    version = user.get("settings_version", 1)
    version = version if isinstance(version, int) else 1
    for target in sorted(CHANGED_DEFAULTS):
        if version >= target:
            continue
        for path, old, new in CHANGED_DEFAULTS[target]:
            node: Any = user
            for key in path[:-1]:
                node = node.get(key) if isinstance(node, dict) else None
            if isinstance(node, dict) and path[-1] in node and node[path[-1]] == old:
                node[path[-1]] = new
    user["settings_version"] = max(version, SETTINGS_VERSION)
    return user


def is_outdated(path: Path = SETTINGS_FILE) -> bool:
    """True if settings.json was written by an older Muse (and should be saved again)."""
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get("settings_version", 1) != SETTINGS_VERSION


def load_settings(path: Path = SETTINGS_FILE) -> dict[str, Any]:
    """Load settings.json merged over the defaults. A missing file means all defaults."""
    if not path.exists():
        return copy.deepcopy(DEFAULTS)
    try:
        with open(path, encoding="utf-8") as fh:
            user = json.load(fh)
    except json.JSONDecodeError as exc:
        raise SettingsError(
            f"{path.name} has a typo on line {exc.lineno}, column {exc.colno}: {exc.msg}.\n"
            f"Fix it in a text editor, or delete {path.name} to start over with fresh settings."
        ) from exc
    if not isinstance(user, dict):
        raise SettingsError(f"{path.name} should contain a JSON object {{ ... }}.")
    return deep_merge(DEFAULTS, upgrade(user))


def save_settings(settings: dict[str, Any], path: Path = SETTINGS_FILE) -> None:
    """Write settings atomically, so a crash can never leave a half-written file."""
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(settings, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, path)


def resolve_path(value: str | os.PathLike[str] | None, root: Path = ROOT) -> Path | None:
    """Paths in settings may be relative to the project folder."""
    if not value:
        return None
    p = Path(value).expanduser()
    return p if p.is_absolute() else root / p
