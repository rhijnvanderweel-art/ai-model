"""Download, start and watch KoboldCpp: the program that actually runs the model on your PC.

KoboldCpp is a free, single-file app (github.com/LostRuins/koboldcpp). Muse pins the version
it was tested with, so a future KoboldCpp release can't break your setup by surprise.
"""

from __future__ import annotations

import json
import os
import re
import socket
import stat
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path
from typing import Callable

from .downloads import download

KOBOLDCPP_VERSION = "v1.126.2"
RELEASE_URL = "https://github.com/LostRuins/koboldcpp/releases/download/{version}/{asset}"


class UnsupportedPlatform(Exception):
    pass


class BackendFailed(Exception):
    pass


def asset_name(system: str, machine: str, gpu_mode: str, old_cpu: bool = False) -> str:
    """The KoboldCpp download that fits this computer."""
    if system == "Windows" and machine in ("x86_64", "amd64"):
        if old_cpu:
            return "koboldcpp-oldpc.exe"
        return "koboldcpp.exe" if gpu_mode == "cuda" else "koboldcpp-nocuda.exe"
    if system == "Linux" and machine in ("x86_64", "amd64"):
        if old_cpu:
            return "koboldcpp-linux-x64-oldpc"
        return "koboldcpp-linux-x64" if gpu_mode == "cuda" else "koboldcpp-linux-x64-nocuda"
    if system == "Darwin" and machine == "arm64":
        return "koboldcpp-mac-arm64"
    raise UnsupportedPlatform(
        f"KoboldCpp has no ready-made download for {system} on {machine}.\n"
        "  You can still use Muse: run your model in LM Studio or Ollama, then start Muse with\n"
        "  python start.py --backend-url http://127.0.0.1:1234/v1/chat/completions   (LM Studio)\n"
        "  python start.py --backend-url http://127.0.0.1:11434/v1/chat/completions  (Ollama)"
    )


def binary_path(bin_dir: Path, asset: str, version: str = KOBOLDCPP_VERSION) -> Path:
    return bin_dir / "koboldcpp" / version / asset


def ensure_binary(bin_dir: Path, asset: str, version: str = KOBOLDCPP_VERSION, out=sys.stdout) -> Path:
    target = binary_path(bin_dir, asset, version)
    if not target.exists():
        print(f"  Getting KoboldCpp {version} (the engine that runs the model)...", file=out, flush=True)
        download(RELEASE_URL.format(version=version, asset=asset), target, label="KoboldCpp", out=out)
    if os.name != "nt":
        target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return target


def build_command(
    binary: Path,
    model: Path,
    context: int,
    port: int,
    gpu_mode: str,
    lora: Path | None = None,
    extra_args: list[str] | tuple[str, ...] = (),
) -> list[str]:
    cmd = [
        str(binary),
        "--model", str(model),
        "--contextsize", str(int(context)),
        "--host", "127.0.0.1",
        "--port", str(int(port)),
        "--skiplauncher",   # no settings window: Muse chose the settings
        "--quiet",          # don't print your chats into the log file
        "--singleinstance", # a leftover KoboldCpp on this port is closed first
        "--quantkv", "q8_0",  # halves the memory the chat history needs, quality stays the same
    ]
    if gpu_mode == "cuda":
        cmd.append("--usecuda")
    elif gpu_mode == "vulkan":
        cmd.append("--usevulkan")
    elif gpu_mode == "cpu":
        cmd += ["--usecpu", "--gpulayers", "0"]
    # metal (Apple Silicon) is used automatically. GPU layers default to "auto-fit".
    if lora:
        cmd += ["--lora", str(lora)]
    cmd += [str(a) for a in extra_args]
    return cmd


def probe_port(port: int, host: str = "127.0.0.1") -> str:
    """'free', 'koboldcpp' (an earlier KoboldCpp is still running) or 'other'."""
    with socket.socket() as sock:
        sock.settimeout(1)
        if sock.connect_ex((host, port)) != 0:
            return "free"
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/api/extra/version", timeout=3) as resp:
            data = json.loads(resp.read())
            return "koboldcpp" if data.get("result") == "KoboldCpp" else "other"
    except (OSError, ValueError, urllib.error.URLError):
        return "other"


def pick_port(preferred: int) -> int:
    """Use the preferred port unless some other program holds it."""
    for port in range(preferred, preferred + 50):
        if probe_port(port) in ("free", "koboldcpp"):
            return port
    raise BackendFailed(f"No free network port found near {preferred}.")


HINTS = [
    (re.compile(r"out of memory|cudaMalloc failed|failed to allocate|ErrorOutOfDeviceMemory|unable to allocate", re.I),
     "The model didn't fit in memory. Pick a smaller model with  python start.py --choose-model\n"
     "  or lower \"context_size\" under \"model\" in settings.json (e.g. 8192)."),
    (re.compile(r"CUDA driver version is insufficient|no CUDA-capable device|cuInit|CUDA error", re.I),
     "There's a problem with CUDA. Update your NVIDIA driver (nvidia.com/drivers) and try again,\n"
     "  or use the Vulkan engine instead: set \"gpu\": \"vulkan\" under \"backend\" in settings.json."),
    (re.compile(r"illegal instruction|0xc000001d", re.I),
     "Your processor may be too old for this KoboldCpp build. Set \"old_cpu\": true under \"backend\"\n"
     "  in settings.json and start Muse again."),
    (re.compile(r"Cannot find (model|lora) file|No such file", re.I),
     "A model file is missing. Run  python start.py --choose-model  to download it again."),
]


def explain_failure(log_text: str) -> str:
    for pattern, hint in HINTS:
        if pattern.search(log_text):
            return hint
    return "Check the log above for details, or try a smaller model with  python start.py --choose-model"


class KoboldProcess:
    def __init__(self, cmd: list[str], log_path: Path, port: int):
        self.cmd = cmd
        self.log_path = log_path
        self.port = port
        self.proc: subprocess.Popen | None = None
        self._log = None

    def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log_path, "w", encoding="utf-8", errors="replace")
        kwargs: dict = {}
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP  # Ctrl+C is ours to handle
        else:
            kwargs["start_new_session"] = True
        self.proc = subprocess.Popen(
            self.cmd, stdout=self._log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            cwd=str(Path(self.cmd[0]).parent), **kwargs,
        )

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def ready(self) -> bool:
        return probe_port(self.port) == "koboldcpp"

    def log_tail(self, lines: int = 30) -> str:
        try:
            with open(self.log_path, encoding="utf-8", errors="replace") as fh:
                return "".join(deque(fh, maxlen=lines))
        except OSError:
            return ""

    def wait_until_ready(self, timeout: float, tick: Callable[[float, str], None] | None = None) -> None:
        start = time.time()
        while time.time() - start < timeout:
            if not self.alive():
                tail = self.log_tail(40)
                raise BackendFailed(
                    "KoboldCpp stopped while loading the model.\n\n--- last lines of logs/koboldcpp.log ---\n"
                    + tail + "\n---\n  " + explain_failure(tail)
                )
            if self.ready():
                return
            if tick:
                last = ""
                for line in reversed(self.log_tail(8).splitlines()):
                    if line.strip():
                        last = line.strip()
                        break
                tick(time.time() - start, last)
            time.sleep(1.0)
        raise BackendFailed(
            f"KoboldCpp didn't finish loading within {int(timeout // 60)} minutes. The log is in logs/koboldcpp.log"
        )

    def stop(self, grace: float = 10.0) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        if self._log:
            self._log.close()
            self._log = None
