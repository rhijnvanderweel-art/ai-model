"""Downloads that survive a bad connection: resume where they stopped, retry, show progress."""

from __future__ import annotations

import os
import re
import shutil
import ssl
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

USER_AGENT = "muse-launcher/1.0"
CHUNK = 1024 * 1024


class DownloadError(Exception):
    pass


def human_size(num_bytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(num_bytes) < 1024 or unit == "TB":
            return f"{num_bytes:.1f} {unit}" if unit not in ("B", "KB") else f"{num_bytes:.0f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:.1f} TB"


def _eta(seconds: float) -> str:
    if seconds <= 0 or seconds > 99 * 3600:
        return "--"
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m" if hours else f"{minutes}m{secs:02d}s"


class Progress:
    def __init__(self, label: str, total: int | None, start_at: int, out=sys.stdout):
        self.label = label
        self.total = total
        self.done = start_at
        self.session_start = start_at
        self.started = time.time()
        self.last_draw = 0.0
        self.last_pct_printed = -10
        self.out = out
        self.tty = hasattr(out, "isatty") and out.isatty()

    def update(self, n: int, force: bool = False) -> None:
        self.done += n
        now = time.time()
        if not force and now - self.last_draw < 0.5:
            return
        self.last_draw = now
        speed = (self.done - self.session_start) / max(0.001, now - self.started)
        if self.total:
            pct = self.done / self.total * 100
            remaining = (self.total - self.done) / speed if speed > 0 else 0
            line = (f"  {self.label}: {pct:5.1f}%  {human_size(self.done)} of {human_size(self.total)}"
                    f"  {human_size(speed)}/s  about {_eta(remaining)} left")
            if self.tty:
                self.out.write("\r" + line.ljust(100)[:100])
                self.out.flush()
            elif pct - self.last_pct_printed >= 10 or force:
                self.last_pct_printed = int(pct // 10 * 10)
                print(line, file=self.out, flush=True)
        elif self.tty:
            self.out.write(f"\r  {self.label}: {human_size(self.done)}  {human_size(speed)}/s".ljust(100)[:100])
            self.out.flush()

    def finish(self) -> None:
        self.update(0, force=True)
        if self.tty:
            self.out.write("\n")
            self.out.flush()


def _total_from_headers(status: int, headers, already: int) -> int | None:
    content_range = headers.get("Content-Range", "")
    match = re.search(r"/(\d+)\s*$", content_range)
    if match:
        return int(match.group(1))
    length = headers.get("Content-Length")
    if length and length.isdigit():
        return int(length) + (already if status == 206 else 0)
    return None


def download(
    url: str,
    dest: Path,
    label: str = "Downloading",
    expected_size: int | None = None,
    retries: int = 8,
    opener: Callable[..., object] = urllib.request.urlopen,
    out=sys.stdout,
) -> Path:
    """Download url to dest. Interrupted downloads continue from a .part file next time."""
    if dest.exists() and (expected_size is None or dest.stat().st_size == expected_size):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    failures = 0

    while True:
        have = part.stat().st_size if part.exists() else 0
        if expected_size and have == expected_size:
            os.replace(part, dest)
            return dest
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        if have:
            request.add_header("Range", f"bytes={have}-")
        try:
            with opener(request, timeout=60) as resp:  # type: ignore[operator]
                status = getattr(resp, "status", 200)
                if have and status != 206:
                    have = 0  # the server ignored our resume request: start over
                # The server's own size wins: if a file was re-uploaded since Muse was made, the
                # size Muse remembers is out of date, and the download is still fine.
                reported = _total_from_headers(status, resp.headers, have)
                total = reported or expected_size
                if total:
                    free = shutil.disk_usage(dest.parent).free
                    if total - have > free - 256 * 1024 * 1024:
                        raise DownloadError(
                            f"Not enough disk space for {dest.name}: it needs {human_size(total - have)} "
                            f"and the drive has {human_size(free)} free. Free up some space and run Muse again."
                        )
                progress = Progress(label, total, have, out=out)
                with open(part, "ab" if have else "wb") as fh:
                    while True:
                        chunk = resp.read(CHUNK)
                        if not chunk:
                            break
                        fh.write(chunk)
                        progress.update(len(chunk))
                progress.finish()
            size = part.stat().st_size
            if total and size < total:
                raise ConnectionError(f"connection closed early ({human_size(size)} of {human_size(total)})")
            if total and size != total:
                part.unlink(missing_ok=True)
                raise DownloadError(
                    f"{dest.name} came out the wrong size ({size} bytes, expected {total}). "
                    "Run Muse again to download it fresh."
                )
            os.replace(part, dest)
            return dest
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and have:
                # "Range not satisfiable": usually means we already have the whole file.
                if expected_size is None or have == expected_size:
                    os.replace(part, dest)
                    return dest
                part.unlink(missing_ok=True)
                continue
            if exc.code in (401, 403, 404, 410):
                raise DownloadError(
                    f"Could not download {dest.name} (error {exc.code}). The file may have been "
                    f"moved or renamed online.\n  Address: {url}"
                ) from exc
            failures += 1
            reason = f"server error {exc.code}"
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
            cause = getattr(exc, "reason", exc)  # URLError wraps the real problem in .reason
            if isinstance(cause, ssl.SSLCertVerificationError):
                hint = ""
                if sys.platform == "darwin":
                    hint = (" On a Mac this usually means Python's certificates aren't installed: open the "
                            "Python folder in Applications and double-click 'Install Certificates.command'.")
                raise DownloadError(f"Secure connection failed ({cause.verify_message}).{hint}") from exc
            failures += 1
            reason = str(cause)
        if failures > retries:
            raise DownloadError(
                f"Download of {dest.name} keeps failing ({reason}). Check your internet connection and "
                "run Muse again: it will continue where it stopped."
            )
        wait = min(60, 2**failures)
        print(f"\n  Connection problem ({reason}). Trying again in {wait}s...", file=out, flush=True)
        time.sleep(wait)
