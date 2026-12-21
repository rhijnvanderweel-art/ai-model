#!/usr/bin/env python3
"""Muse: your own roleplay AI for Janitor AI, running on your PC.

    Windows:      double-click START.bat
    Mac / Linux:  ./start.sh   (or: python3 start.py)

The first time, Muse looks at your graphics card, suggests the best roleplay model for it,
downloads everything it needs, and then prints the three things Janitor AI asks for:
a model name, a proxy URL and an API key. Keep the window open while you roleplay.

Useful options:
    --choose-model        pick a different model
    --model FILE_OR_URL   use a .gguf model you already have (or a download link)
    --backend-url URL     use LM Studio / Ollama / another server instead of KoboldCpp
    --no-tunnel           no public link (for apps on this PC, like SillyTavern)
    --new-key             make a new API key (the old one stops working)
    --check               show what Muse would do, without downloading or starting anything
"""

from __future__ import annotations

import argparse
import os
import secrets
import signal
import socket
import sys
import time
from pathlib import Path

if sys.version_info < (3, 9):
    sys.exit("Muse needs Python 3.9 or newer. Get it from https://www.python.org/downloads/")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from engine import __version__  # noqa: E402
from engine.prompting import estimate_tokens  # noqa: E402
from engine.server import Engine, TextFile, start_server  # noqa: E402
from engine.settings import (  # noqa: E402
    SETTINGS_FILE, SettingsError, deep_merge, is_outdated, load_settings, resolve_path, save_settings,
)
from launcher import catalog, hardware, koboldcpp  # noqa: E402
from launcher.downloads import DownloadError, download, human_size  # noqa: E402
from launcher.tunnel import Tunnel, TunnelFailed, ensure_cloudflared  # noqa: E402

BIN = ROOT / "bin"
MODELS = ROOT / "models"
LOGS = ROOT / "logs"
JANITOR_FILE = ROOT / "YOUR_JANITOR_SETTINGS.txt"

# ----------------------------------------------------------------------------- console


class Style:
    on = False

    @classmethod
    def setup(cls) -> None:
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.reconfigure(errors="replace")  # never crash on an odd character
            except (AttributeError, ValueError):
                pass
        if os.name == "nt":
            os.system("")  # switches on colour support in the Windows console
        cls.on = sys.stdout.isatty() and not os.environ.get("NO_COLOR")

    @classmethod
    def wrap(cls, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if cls.on else text


def bold(t: str) -> str:
    return Style.wrap("1", t)


def green(t: str) -> str:
    return Style.wrap("1;32", t)


def yellow(t: str) -> str:
    return Style.wrap("1;33", t)


def red(t: str) -> str:
    return Style.wrap("1;31", t)


def cyan(t: str) -> str:
    return Style.wrap("1;36", t)


def say(text: str = "") -> None:
    print(text, flush=True)


def ask(question: str, default: str, interactive: bool) -> str:
    if not interactive:
        return default
    try:
        answer = input(question).strip()
    except EOFError:
        return default
    return answer or default


# ----------------------------------------------------------------------------- setup steps


def make_api_key() -> str:
    return "muse-" + secrets.token_urlsafe(24)


def describe_hardware(hw: hardware.Hardware, gpu_mode: str) -> None:
    gpu = hw.best_gpu
    if gpu and gpu_mode != "cpu":
        engine = {"cuda": "NVIDIA CUDA", "vulkan": "Vulkan", "metal": "Apple Metal"}.get(gpu_mode, gpu_mode)
        say(f"  Graphics card: {bold(gpu.name)} ({gpu.vram_gb:g} GB)  ->  using {engine}")
    else:
        say(f"  Graphics card: {yellow('none usable found')}  ->  the model will run on your processor (slower)")
    if hw.ram_gb:
        say(f"  Memory (RAM):  {hw.ram_gb:g} GB")


def ask_vram(interactive: bool) -> float:
    """For cards we couldn't measure: just ask."""
    say("\n  I couldn't measure your graphics card's memory. How much video memory (VRAM) does it have?")
    say("  (Windows: Task Manager > Performance > GPU > 'Dedicated GPU memory')")
    answer = ask("  VRAM in GB, or press Enter if you don't know: ", "0", interactive)
    try:
        return max(0.0, float(answer.lower().replace("gb", "").strip()))
    except ValueError:
        return 0.0


def model_menu(settings: dict, vram: float, gpu_mode: str, interactive: bool) -> None:
    rec = catalog.recommend(vram, gpu_mode)
    say("\n" + bold("  Which roleplay model should Muse use?"))
    for i, m in enumerate(catalog.CATALOG, 1):
        tag = green("  <- recommended for your PC") if m is rec else ""
        size = f"~{m.size_gb:.0f} GB" if m.size_bytes else ""
        say(f"   {i}) {bold(m.name):<38} {size:>7}   {m.for_whom}{tag}")
        say(f"      {m.about}")
    custom = len(catalog.CATALOG) + 1
    say(f"   {custom}) A .gguf model file I already have")
    default = str(catalog.CATALOG.index(rec) + 1)
    while True:
        answer = ask(f"\n  Type a number and press Enter (just Enter = {default}): ", default, interactive)
        if answer.isdigit() and 1 <= int(answer) <= custom:
            break
        say("  Please type one of the numbers above.")
    if int(answer) == custom:
        path = ask("  Drag the .gguf file into this window (or paste its path), then press Enter: ", "", interactive)
        path = path.strip().strip('"').strip("'")
        if not path.lower().endswith(".gguf") or not Path(path).expanduser().exists():
            raise SystemExit(red("  That isn't a .gguf file I can find. Run Muse again to retry."))
        settings["model"].update(id="custom", file=str(Path(path).expanduser()), url=None, hf_base=None)
        return
    choice = catalog.CATALOG[int(answer) - 1]
    if choice.min_vram_gb > vram + 0.5 and choice is not catalog.CATALOG[0]:
        say(yellow("  Heads-up: this model is bigger than your graphics card's memory, so part of it will run"))
        say(yellow("  on your processor. It will work, just slower."))
    settings["model"].update(
        id=choice.key, file=f"models/{choice.file}", url=choice.url,
        context_size=choice.context, hf_base=choice.hf_base,
    )


def use_model_argument(settings: dict, value: str) -> None:
    if value.startswith(("http://", "https://")):
        name = value.split("?")[0].rstrip("/").rsplit("/", 1)[-1]
        if not name.lower().endswith(".gguf"):
            raise SystemExit(red("  --model needs a link that ends in .gguf"))
        settings["model"].update(id="custom", file=f"models/{name}", url=value, hf_base=None)
    else:
        path = Path(value.strip('"')).expanduser().resolve()
        if not path.exists():
            raise SystemExit(red(f"  Model file not found: {path}"))
        settings["model"].update(id="custom", file=str(path), url=None, hf_base=None)


def ensure_model_file(settings: dict) -> Path:
    model_path = resolve_path(settings["model"]["file"])
    assert model_path is not None
    if model_path.exists():
        return model_path
    choice = catalog.by_key(settings["model"].get("id"))
    url = settings["model"].get("url") or (choice.url if choice else None)
    if not url:
        raise SystemExit(red(f"  The model file is missing: {model_path}\n  Run  python start.py --choose-model"))
    expected = choice.size_bytes if choice and choice.file == model_path.name and choice.size_bytes else None
    size_note = f" ({human_size(expected)})" if expected else ""
    say(f"\n  Downloading the model{size_note}. This is the big one: it can take a while.")
    say("  If it gets interrupted, just start Muse again and it continues where it stopped.")
    download(url, model_path, label="Model", expected_size=expected)
    return model_path


def janitor_context(context: int, director_text: str, settings: dict) -> int:
    """The 'Context Size' to set in Janitor AI so everything fits the model's memory."""
    rp = settings["roleplay"]
    plan_room = int(rp.get("plan_max_tokens") or 340) + 40 if rp.get("plan_scenes") else 0
    overhead = (
        estimate_tokens(director_text)
        + int(rp["lore_budget_tokens"])
        + int(rp["default_max_tokens"])
        + 400
        + plan_room  # the private plan sits in the prompt while the reply is written
    )
    return max(2048, (context - overhead) // 500 * 500)


def janitor_temperature(settings: dict) -> float:
    """The Temperature to set in Janitor AI: what suits the chosen model best."""
    choice = catalog.by_key(settings["model"].get("id"))
    if choice:
        return choice.temperature
    return float(settings["sampler"].get("temperature") or 0.9)


# Janitor AI has two Save buttons. Clicking only the bottom one keeps the old settings (it says
# "Save or cancel proxy config first"), so Janitor keeps calling a link that no longer exists.
SAVE_STEPS = (
    "Then save it in Janitor AI, in this order:",
    "  1. Scroll down inside that config box and click its own Save button.",
    "  2. Make sure Muse is the active config.",
    "  3. Click Save at the bottom, then refresh the page.",
)


def print_janitor_box(url: str, api_key: str, model_name: str, jan_ctx: int, local_only: bool,
                      temperature: float = 0.9) -> None:
    line = "=" * 74
    proxy = url.rstrip("/") + "/v1/chat/completions"
    say("\n" + green(line))
    if local_only:
        say(green("  MUSE IS READY (on this PC only: no public link)"))
    else:
        say(green("  MUSE IS READY  -  paste these three into Janitor AI"))
    say(green(line))
    say("  In Janitor AI: open a chat > menu (top right) > API Settings > Proxy.")
    say("  Edit your Muse config (or click + New) and paste in:")
    say("")
    say(f"    Model name ..... {bold(model_name)}")
    say(f"    Proxy URL ...... {bold(cyan(proxy))}")
    say(f"    API Key ........ {bold(api_key)}")
    say("")
    for step in SAVE_STEPS:
        say(f"  {step}")
    say("")
    say("  In Generation Settings:")
    say(f"    Temperature {temperature:g}    Max new tokens 0 (the model decides the length)    Context size {jan_ctx}")
    say("    Leave Thinking off and the custom prompt empty: Muse adds its own roleplay instructions.")
    say("")
    say(f"  (Also saved in {JANITOR_FILE.name}.) Keep this window open while you roleplay.")
    if not local_only:
        say("  The link changes each time Muse starts: paste the new one into Janitor AI and save again.")
        say("  To test the link, open it in your browser: it should say \"Muse is running\".")
    say("  Press Ctrl+C to stop Muse.")
    say(green(line) + "\n")
    JANITOR_FILE.write_text(
        "Janitor AI > open a chat > menu (top right) > API Settings > Proxy.\n"
        "Edit your Muse config (or click + New) and paste in:\n\n"
        f"Model name: {model_name}\nProxy URL:  {proxy}\nAPI Key:    {api_key}\n\n"
        + "\n".join(SAVE_STEPS) + "\n\n"
        f"Generation settings: Temperature {temperature:g}, Max new tokens 0, Context size {jan_ctx}\n"
        "Leave Thinking off and the custom prompt empty.\n\n"
        f"(Written {time.strftime('%Y-%m-%d %H:%M')}. The proxy URL changes each time Muse starts.)\n",
        encoding="utf-8",
    )


def _stop_on_signal(*_args) -> None:
    raise KeyboardInterrupt  # treat "please stop" from the system like Ctrl+C: clean shutdown


def start_engine(engine: Engine, host: str, port: int):
    for candidate in range(port, port + 30):
        try:
            server, _ = start_server(engine, host, candidate)
            return server, candidate
        except OSError:
            continue
    raise SystemExit(red(f"  No free port found for Muse near {port}."))


# ----------------------------------------------------------------------------- main


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Muse: a local roleplay AI for Janitor AI.")
    p.add_argument("--choose-model", action="store_true", help="pick a different model")
    p.add_argument("--model", help="use this .gguf file or download link")
    p.add_argument("--context", type=int, help="memory size in tokens (default: chosen per model)")
    p.add_argument("--backend-url", help="use an OpenAI-compatible server you already run (LM Studio, Ollama, ...)")
    p.add_argument("--backend-model", help="model name that server expects (Ollama/LM Studio)")
    p.add_argument("--no-tunnel", action="store_true", help="no public link, only http://127.0.0.1")
    p.add_argument("--new-key", action="store_true", help="make a new API key")
    p.add_argument("--yes", action="store_true", help="accept the recommended choices without asking")
    p.add_argument("--check", action="store_true", help="show the plan without downloading or starting anything")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    Style.setup()
    interactive = sys.stdin.isatty() and not args.yes
    say(bold(f"\n  Muse {__version__}") + "  -  your own roleplay AI for Janitor AI\n")

    try:
        settings = load_settings()
    except SettingsError as exc:
        say(red(f"  {exc}"))
        return 1
    first_run = not SETTINGS_FILE.exists()
    dirty = first_run or is_outdated(SETTINGS_FILE)  # an older Muse's file gets today's options

    if not settings["server"].get("api_key") or args.new_key:
        settings["server"]["api_key"] = make_api_key()
        dirty = True
        if args.new_key:
            say(yellow("  Made a new API key. Paste it into Janitor AI; the old one no longer works."))

    hw = hardware.detect()
    gpu_mode = settings["backend"]["gpu"] if settings["backend"]["gpu"] != "auto" else hw.gpu_mode
    describe_hardware(hw, gpu_mode)
    vram = hw.vram_gb if gpu_mode == hw.gpu_mode else (hw.best_gpu.vram_gb if hw.best_gpu else 0.0)
    if gpu_mode == "vulkan" and vram == 0.0:
        vram = ask_vram(interactive)

    runtime = deep_merge(settings, {})  # settings for this run only (ports etc.)
    if args.backend_url:
        runtime["backend"].update(launch_koboldcpp=False, url=args.backend_url,
                                  type="koboldcpp" if ":5001" in args.backend_url else "generic")
        if args.backend_model:
            runtime["backend"]["model"] = args.backend_model
    use_kobold = bool(runtime["backend"]["launch_koboldcpp"])

    model_path = None
    if use_kobold:
        if args.model:
            use_model_argument(settings, args.model)
            dirty = True
        elif args.choose_model or not settings["model"].get("file"):
            model_menu(settings, vram, gpu_mode, interactive)
            dirty = True
        if args.context:
            settings["model"]["context_size"] = args.context
            dirty = True
        runtime["model"] = dict(settings["model"])
    elif args.context:
        runtime["model"]["context_size"] = args.context
    if dirty and not args.check:
        save_settings(settings)
        if first_run:
            say(f"\n  Saved your choices in {SETTINGS_FILE.name} (change them any time).")

    context = int(runtime["model"]["context_size"])
    tunnel_on = bool(runtime["server"]["tunnel"]) and not args.no_tunnel

    if args.check:
        say("\n" + bold("  Plan (nothing was downloaded or started):"))
        if use_kobold:
            asset = koboldcpp.asset_name(hw.system, hw.machine, gpu_mode, bool(runtime["backend"]["old_cpu"]))
            say(f"    KoboldCpp {koboldcpp.KOBOLDCPP_VERSION}: {asset}")
            say(f"    Model: {runtime['model']['file']}  (context {context})")
            cmd = koboldcpp.build_command(koboldcpp.binary_path(BIN, asset), resolve_path(runtime["model"]["file"]), context,
                                          runtime["backend"]["port"], gpu_mode,
                                          resolve_path(runtime["model"].get("lora")), runtime["backend"]["extra_args"])
            say("    Command: " + " ".join(cmd))
        else:
            say(f"    Using your model server at {runtime['backend']['url']}")
        say(f"    Muse server on {runtime['server']['host']}:{runtime['server']['port']}, public link: {'yes' if tunnel_on else 'no'}")
        return 0

    kobold = None
    tunnel = None
    server = None
    try:
        if use_kobold:
            asset = koboldcpp.asset_name(hw.system, hw.machine, gpu_mode, bool(runtime["backend"]["old_cpu"]))
            binary = koboldcpp.ensure_binary(BIN, asset)
            model_path = ensure_model_file(runtime)
            lora = resolve_path(runtime["model"].get("lora"))
            if lora and not lora.exists():
                say(yellow(f"  Your trained add-on (LoRA) wasn't found at {lora}; starting without it."))
                lora = None
            port = koboldcpp.pick_port(int(runtime["backend"]["port"]))
            cmd = koboldcpp.build_command(binary, model_path, context, port, gpu_mode, lora,
                                          runtime["backend"]["extra_args"])
            kobold = koboldcpp.KoboldProcess(cmd, LOGS / "koboldcpp.log", port)
            say(f"\n  Starting the model: {bold(model_path.name)}" + (f" + your LoRA {lora.name}" if lora else ""))
            kobold.start()

            def tick(elapsed: float, last_line: str) -> None:
                if Style.on:
                    text = f"  Loading into memory... {int(elapsed)}s   {last_line[:60]}"
                    sys.stdout.write("\r" + text.ljust(100)[:100])
                    sys.stdout.flush()

            kobold.wait_until_ready(timeout=1800, tick=tick)
            if Style.on:
                sys.stdout.write("\r" + " " * 100 + "\r")
            say(green("  The model is loaded."))
            runtime["backend"]["url"] = f"http://127.0.0.1:{port}/v1/chat/completions"
            runtime["backend"]["type"] = "koboldcpp"

        engine = Engine(runtime, ROOT, log=say)
        server, engine_port = start_engine(engine, runtime["server"]["host"], int(runtime["server"]["port"]))
        local_url = f"http://127.0.0.1:{engine_port}"
        wanted_port = int(runtime["server"]["port"])
        if engine_port != wanted_port and tunnel_on and runtime["server"].get("cloudflare_tunnel_token"):
            say(yellow(f"  Port {wanted_port} is busy, so Muse is on port {engine_port}, but your permanent link points"
                       f" to {wanted_port}. Close the program using that port and start Muse again."))
        books = [b.name for b in engine.lore.books]
        if books:
            say(f"  Lorebooks loaded: {', '.join(books)}")
        if runtime["roleplay"].get("save_chats_for_training"):
            say("  Saving chats on this PC for training (data/chats). Turn off in settings.json.")

        public_url = local_url
        if tunnel_on:
            say("  Opening the public link for Janitor AI...")
            cf = ensure_cloudflared(BIN, hw.system, hw.machine)
            token = runtime["server"].get("cloudflare_tunnel_token")
            tunnel = Tunnel(cf, engine_port, LOGS / "cloudflared.log", token=token,
                            fixed_url=runtime["server"].get("public_url"))
            public_url = tunnel.start()
            engine.public_url = public_url

        director = TextFile(resolve_path(runtime["roleplay"]["director_prompt"])).get()
        jan_ctx = janitor_context(context, director, runtime)
        jan_temp = janitor_temperature(runtime)
        print_janitor_box(public_url, runtime["server"]["api_key"], runtime["server"]["model_name"],
                          jan_ctx, local_only=not tunnel_on, temperature=jan_temp)
        say("  Waiting for Janitor AI... (each reply will be listed here)\n")

        if os.name != "nt":
            signal.signal(signal.SIGTERM, _stop_on_signal)
        tunnel_restarts = 0
        while True:
            time.sleep(2)
            if kobold and not kobold.alive():
                tail = kobold.log_tail(30)
                say(red("\n  KoboldCpp stopped unexpectedly.") + "\n" + tail)
                say("  " + koboldcpp.explain_failure(tail))
                return 1
            if tunnel and not tunnel.alive():
                tunnel_restarts += 1
                if tunnel_restarts > 20:
                    say(red("  The public link keeps dropping. Check your internet connection and restart Muse."))
                    return 1
                say(yellow("  The public link dropped. Reconnecting..."))
                time.sleep(min(60, 3 * tunnel_restarts))
                try:
                    new_url = tunnel.start()
                except TunnelFailed as exc:
                    say(red(f"  {exc}"))
                    continue
                if new_url != public_url:
                    public_url = new_url
                    engine.public_url = new_url
                    say(yellow("  The link changed! Update the Proxy URL in Janitor AI:"))
                    print_janitor_box(public_url, runtime["server"]["api_key"], runtime["server"]["model_name"],
                                      jan_ctx, local_only=False, temperature=jan_temp)
    except KeyboardInterrupt:
        say("\n  Stopping Muse... see you next time!")
        return 0
    except (DownloadError, koboldcpp.BackendFailed, koboldcpp.UnsupportedPlatform, TunnelFailed) as exc:
        say("\n" + red("  Something went wrong:") + f"\n  {exc}")
        return 1
    finally:
        if server:
            server.shutdown()
            server.server_close()
        if tunnel:
            tunnel.stop()
        if kobold:
            kobold.stop()


if __name__ == "__main__":
    sys.exit(main())
