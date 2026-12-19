"""The public link: a free Cloudflare tunnel from the internet to Muse on your PC.

Janitor AI needs an https address on the internet to send your chats to (one that also
works from your phone), so "localhost" won't do. cloudflared (Cloudflare's free tunnel
program) makes one without an account and without opening ports on your router. The quick-tunnel address is
new every time Muse starts; for a permanent address see "Permanent link" in the README.
"""

from __future__ import annotations

import os
import re
import stat
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

from .downloads import download

RELEASE_URL = "https://github.com/cloudflare/cloudflared/releases/latest/download/{asset}"
URL_PATTERN = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com", re.I)
CONNECTED = re.compile(r"Registered tunnel connection|Connection [0-9a-f-]+ registered", re.I)


class TunnelFailed(Exception):
    pass


def asset_for(system: str, machine: str) -> str:
    if system == "Windows":
        return "cloudflared-windows-amd64.exe"
    if system == "Darwin":
        return "cloudflared-darwin-arm64.tgz" if machine == "arm64" else "cloudflared-darwin-amd64.tgz"
    if system == "Linux":
        return "cloudflared-linux-arm64" if machine == "arm64" else "cloudflared-linux-amd64"
    raise TunnelFailed(f"No cloudflared download for {system}/{machine}. Install cloudflared yourself and put it in bin/.")


def ensure_cloudflared(bin_dir: Path, system: str, machine: str, out=sys.stdout) -> Path:
    name = "cloudflared.exe" if system == "Windows" else "cloudflared"
    target = bin_dir / name
    if target.exists():
        return target
    asset = asset_for(system, machine)
    print("  Getting cloudflared (makes the free public link for Janitor AI)...", file=out, flush=True)
    downloaded = download(RELEASE_URL.format(asset=asset), bin_dir / asset, label="cloudflared", out=out)
    if asset.endswith(".tgz"):
        with tarfile.open(downloaded, "r:gz") as archive:
            member = next((m for m in archive.getmembers() if Path(m.name).name == "cloudflared" and m.isfile()), None)
            if member is None:
                raise TunnelFailed("The cloudflared download didn't contain the program.")
            data = archive.extractfile(member)
            assert data is not None
            target.write_bytes(data.read())
        downloaded.unlink(missing_ok=True)
    else:
        downloaded.replace(target)
    if os.name != "nt":
        target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return target


class Tunnel:
    def __init__(self, binary: Path, port: int, log_path: Path, token: str | None = None, fixed_url: str | None = None):
        self.binary = binary
        self.port = port
        self.log_path = log_path
        self.token = token
        self.fixed_url = (fixed_url or "").rstrip("/")
        self.url = ""
        self.proc: subprocess.Popen | None = None
        self._got_url = threading.Event()
        self._connected = threading.Event()

    def command(self) -> list[str]:
        cmd = [str(self.binary), "tunnel", "--no-autoupdate"]
        if self.token:
            return cmd + ["run", "--token", self.token]
        return cmd + ["--url", f"http://127.0.0.1:{self.port}"]

    def _read_output(self) -> None:
        assert self.proc and self.proc.stderr
        with open(self.log_path, "a", encoding="utf-8", errors="replace") as log:
            for line in self.proc.stderr:
                log.write(line)
                log.flush()
                if not self.url:
                    match = URL_PATTERN.search(line)
                    if match:
                        self.url = match.group(0)
                        self._got_url.set()
                if CONNECTED.search(line):
                    self._connected.set()

    def start(self, timeout: float = 60) -> str:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.url = self.fixed_url if self.token else ""
        self._got_url.clear()
        self._connected.clear()
        if self.url:
            self._got_url.set()
        kwargs: dict = {}
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        self.proc = subprocess.Popen(
            self.command(), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
            text=True, encoding="utf-8", errors="replace", **kwargs,
        )
        threading.Thread(target=self._read_output, name="cloudflared-log", daemon=True).start()
        deadline = time.time() + timeout
        while time.time() < deadline and self.alive() and not self._got_url.is_set():
            self._got_url.wait(0.25)
        if not self.alive():
            raise TunnelFailed("cloudflared stopped right after starting. See logs/cloudflared.log for why.")
        if not self.url:
            self.stop()
            raise TunnelFailed(
                "Cloudflare didn't hand out a link in time. This is usually temporary: wait a minute and\n"
                "  start Muse again. Details are in logs/cloudflared.log"
            )
        # The address can exist a moment before the first connection registers; give it a bit longer.
        self._connected.wait(max(0.0, min(15.0, deadline - time.time())))
        return self.url

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
