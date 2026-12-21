"""Tests for the launcher pieces: downloads, hardware parsing, KoboldCpp flags, tunnel, start.py."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from conftest import ROOT, free_port
from launcher import catalog, hardware, koboldcpp
from launcher.downloads import DownloadError, download, human_size
from launcher.tunnel import Tunnel, asset_for

# ----------------------------------------------------------------------------- downloads

PAYLOAD = bytes(range(256)) * 4000  # ~1 MB


class FlakyFileServer:
    """Serves PAYLOAD with Range support; the first `drops` responses are cut off halfway."""

    def __init__(self, drops: int = 1, honor_range: bool = True):
        self.drops = drops
        self.ranges: list[str | None] = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path.startswith("/missing"):
                    self.send_error(404)
                    return
                rng = self.headers.get("Range")
                server.ranges.append(rng)
                start = int(rng.split("=")[1].split("-")[0]) if (rng and honor_range) else 0
                body = PAYLOAD[start:]
                self.send_response(206 if (rng and honor_range) else 200)
                if rng and honor_range:
                    self.send_header("Content-Range", f"bytes {start}-{len(PAYLOAD) - 1}/{len(PAYLOAD)}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if server.drops > 0:
                    server.drops -= 1
                    self.wfile.write(body[: len(body) // 2])
                    self.wfile.flush()
                    self.connection.shutdown(2)
                    return
                self.wfile.write(body)

        self.port = free_port()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def url(self, name="file.bin"):
        return f"http://127.0.0.1:{self.port}/{name}"

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def no_sleep(monkeypatch):
    monkeypatch.setattr("launcher.downloads.time.sleep", lambda s: None)


def test_download_resumes_after_a_dropped_connection(tmp_path, no_sleep, capsys):
    srv = FlakyFileServer(drops=1)
    try:
        out = download(srv.url(), tmp_path / "m.gguf", label="Model", expected_size=len(PAYLOAD))
    finally:
        srv.close()
    assert out.read_bytes() == PAYLOAD
    assert srv.ranges[0] is None and srv.ranges[1].startswith("bytes=")  # second try resumed
    assert not (tmp_path / "m.gguf.part").exists()


def test_download_restarts_when_server_ignores_range(tmp_path, no_sleep):
    srv = FlakyFileServer(drops=1, honor_range=False)
    try:
        out = download(srv.url(), tmp_path / "m.gguf", expected_size=len(PAYLOAD))
    finally:
        srv.close()
    assert out.read_bytes() == PAYLOAD


def test_download_trusts_the_server_when_the_file_changed_online(tmp_path, no_sleep):
    # Muse remembers a size, but the file was re-uploaded since: the server's size wins.
    srv = FlakyFileServer(drops=1)
    try:
        out = download(srv.url(), tmp_path / "m.gguf", expected_size=len(PAYLOAD) + 123)
    finally:
        srv.close()
    assert out.read_bytes() == PAYLOAD


def test_download_skips_existing_file_and_reports_missing(tmp_path, no_sleep):
    done = tmp_path / "done.bin"
    done.write_bytes(b"x")
    assert download("http://127.0.0.1:9/never", done) == done  # already there: no network
    srv = FlakyFileServer(drops=0)
    try:
        with pytest.raises(DownloadError, match="404"):
            download(srv.url("missing"), tmp_path / "nope.bin")
    finally:
        srv.close()


def test_download_gives_up_with_a_clear_message(tmp_path, no_sleep):
    with pytest.raises(DownloadError, match="keeps failing"):
        download(f"http://127.0.0.1:{free_port()}/x", tmp_path / "x.bin", retries=1, out=open(os.devnull, "w"))


def test_human_size():
    assert human_size(512) == "512 B"
    assert human_size(7.5 * 1024**3) == "7.5 GB"


# ----------------------------------------------------------------------------- hardware + catalog


def test_parse_nvidia_smi():
    gpus = hardware.parse_nvidia_smi("NVIDIA GeForce RTX 3060, 12288\nNVIDIA RTX A6000, 49140\n")
    assert [(g.name, g.vram_gb) for g in gpus] == [("NVIDIA GeForce RTX 3060", 12.0), ("NVIDIA RTX A6000", 48.0)]


def test_gpu_mode_choice():
    hw = hardware.Hardware("Windows", "x86_64", 32, [hardware.GPU("amd", "AMD Radeon RX 7800 XT", 16)])
    assert hw.gpu_mode == "vulkan" and hw.vram_gb == 16
    hw.gpus.append(hardware.GPU("nvidia", "RTX 4060", 8))
    assert hw.gpu_mode == "cuda" and hw.vram_gb == 8  # CUDA wins over more memory
    assert hardware.Hardware("Linux", "x86_64", 16, [hardware.GPU("intel", "Intel UHD", 0.5)]).gpu_mode == "cpu"
    assert hardware.Hardware("Linux", "x86_64", 16, []).vram_gb == 0


def test_vendor_detection():
    assert hardware.vendor_of("NVIDIA GeForce RTX 4090") == "nvidia"
    assert hardware.vendor_of("AMD Radeon(TM) Graphics") == "amd"
    assert hardware.vendor_of("Intel(R) Arc(TM) A770 Graphics") == "intel"


def test_recommendations_by_vram():
    assert catalog.recommend(0, "cpu").key == "small"
    assert catalog.recommend(24, "cpu").key == "small"
    assert catalog.recommend(6, "cuda").key == "small"
    assert catalog.recommend(8, "cuda").key == "medium_lite"
    assert catalog.recommend(12, "cuda").key == "medium"
    assert catalog.recommend(16, "vulkan").key == "large"
    assert catalog.recommend(24, "cuda").key == "xl"
    for m in catalog.CATALOG:
        assert m.url.startswith("https://huggingface.co/") and m.file.endswith(".gguf")
        assert m.context >= 8192 and m.size_bytes > 1024**3  # real sizes, checked on Hugging Face
    trainable = [m.key for m in catalog.CATALOG if m.hf_base]
    assert trainable == ["small", "medium_lite", "medium", "large"]  # as training/README.md promises
    sizes = [m.size_bytes for m in catalog.CATALOG]
    assert sizes == sorted(sizes) and [m.min_vram_gb for m in catalog.CATALOG] == sorted(m.min_vram_gb for m in catalog.CATALOG)


# ----------------------------------------------------------------------------- koboldcpp


def test_koboldcpp_assets():
    assert koboldcpp.asset_name("Windows", "x86_64", "cuda") == "koboldcpp.exe"
    assert koboldcpp.asset_name("Windows", "x86_64", "vulkan") == "koboldcpp-nocuda.exe"
    assert koboldcpp.asset_name("Windows", "x86_64", "cuda", old_cpu=True) == "koboldcpp-oldpc.exe"
    assert koboldcpp.asset_name("Linux", "x86_64", "cpu") == "koboldcpp-linux-x64-nocuda"
    assert koboldcpp.asset_name("Darwin", "arm64", "metal") == "koboldcpp-mac-arm64"
    with pytest.raises(koboldcpp.UnsupportedPlatform, match="LM Studio"):
        koboldcpp.asset_name("Darwin", "x86_64", "cpu")


def test_koboldcpp_command_flags():
    cmd = koboldcpp.build_command(Path("k.exe"), Path("m.gguf"), 16384, 5001, "cuda", Path("my.gguf"), ["--threads", "8"])
    joined = " ".join(cmd)
    assert "--contextsize 16384" in joined and "--host 127.0.0.1" in joined and "--port 5001" in joined
    assert "--usecuda" in cmd and "--skiplauncher" in cmd and "--quiet" in cmd
    assert cmd[-4:] == ["--lora", "my.gguf", "--threads", "8"]
    assert "--usevulkan" in koboldcpp.build_command(Path("k"), Path("m"), 8192, 1, "vulkan")
    cpu = koboldcpp.build_command(Path("k"), Path("m"), 8192, 1, "cpu")
    assert "--usecpu" in cpu and "--gpulayers" in cpu
    metal = koboldcpp.build_command(Path("k"), Path("m"), 8192, 1, "metal")
    assert not any(flag in metal for flag in ("--usecuda", "--usevulkan", "--usecpu"))


def test_koboldcpp_flags_exist_in_the_pinned_version():
    """Every flag Muse passes must exist in the KoboldCpp version it downloads."""
    source = Path("/home/user/lostruins/koboldcpp/koboldcpp.py")
    if not source.exists():
        pytest.skip("KoboldCpp source not available")
    text = source.read_text(encoding="utf-8", errors="replace")
    assert f'KcppVersion = "{koboldcpp.KOBOLDCPP_VERSION.lstrip("v")}"' in text
    cmd = koboldcpp.build_command(Path("k"), Path("m"), 8192, 1, "cuda", Path("l"))
    cmd += koboldcpp.build_command(Path("k"), Path("m"), 8192, 1, "vulkan")
    cmd += koboldcpp.build_command(Path("k"), Path("m"), 8192, 1, "cpu")
    for flag in {c for c in cmd if c.startswith("--")}:
        assert f'"{flag}"' in text, f"{flag} is not a KoboldCpp option"


def test_failure_hints():
    assert "smaller model" in koboldcpp.explain_failure("ggml_cuda: cudaMalloc failed: out of memory")
    assert "driver" in koboldcpp.explain_failure("CUDA driver version is insufficient")
    assert "old_cpu" in koboldcpp.explain_failure("Illegal instruction (core dumped)")


def test_probe_port_free():
    assert koboldcpp.probe_port(free_port()) == "free"


# ----------------------------------------------------------------------------- tunnel


FAKE_CLOUDFLARED = r'''#!{python}
import sys, time
print("2026-12-18T10:00:00Z INF Requesting new quick Tunnel on trycloudflare.com...", file=sys.stderr, flush=True)
print("2026-12-18T10:00:01Z INF |  https://happy-otters-sing-loudly.trycloudflare.com  |", file=sys.stderr, flush=True)
print("2026-12-18T10:00:02Z INF Registered tunnel connection connIndex=0", file=sys.stderr, flush=True)
time.sleep(30)
'''


@pytest.mark.skipif(os.name == "nt", reason="uses a shebang script")
def test_tunnel_reads_the_public_link(tmp_path):
    fake = tmp_path / "cloudflared"
    fake.write_text(FAKE_CLOUDFLARED.format(python=sys.executable))
    fake.chmod(0o755)
    tunnel = Tunnel(fake, 5050, tmp_path / "cf.log")
    try:
        url = tunnel.start(timeout=20)
        assert url == "https://happy-otters-sing-loudly.trycloudflare.com"
        assert tunnel.alive()
        assert "--url" in tunnel.command() and "http://127.0.0.1:5050" in tunnel.command()
    finally:
        tunnel.stop()
    assert not tunnel.alive()
    assert "Registered tunnel connection" in (tmp_path / "cf.log").read_text()


def test_named_tunnel_command_uses_token_and_fixed_url(tmp_path):
    tunnel = Tunnel(Path("cloudflared"), 5050, tmp_path / "cf.log", token="TOKEN", fixed_url="https://rp.example.com/")
    assert tunnel.command()[-3:] == ["run", "--token", "TOKEN"]
    assert tunnel.fixed_url == "https://rp.example.com"


def test_cloudflared_assets():
    assert asset_for("Windows", "x86_64") == "cloudflared-windows-amd64.exe"
    assert asset_for("Darwin", "arm64") == "cloudflared-darwin-arm64.tgz"
    assert asset_for("Linux", "x86_64") == "cloudflared-linux-amd64"


# ----------------------------------------------------------------------------- start.py


def test_start_check_mode_runs_and_writes_nothing(tmp_path):
    env = dict(os.environ, NO_COLOR="1")
    had_settings = (ROOT / "settings.json").exists()
    result = subprocess.run(
        [sys.executable, str(ROOT / "start.py"), "--check", "--yes"],
        capture_output=True, text=True, timeout=60, env=env, cwd=str(tmp_path),
    )
    assert result.returncode == 0, result.stderr
    assert "Plan (nothing was downloaded or started)" in result.stdout
    assert "--contextsize" in result.stdout or "model server" in result.stdout
    assert (ROOT / "settings.json").exists() == had_settings


def test_janitor_context_leaves_room():
    sys.path.insert(0, str(ROOT))
    import start
    from engine.settings import DEFAULTS

    ctx = start.janitor_context(16384, "x" * 3500, DEFAULTS)
    assert ctx % 500 == 0 and 11000 <= ctx <= 14000
    assert start.janitor_context(4096, "x" * 3500, DEFAULTS) == 2048
    # The private plan sits in the prompt while the reply is written, so it needs room too.
    no_plan = {**DEFAULTS, "roleplay": {**DEFAULTS["roleplay"], "plan_scenes": False}}
    assert start.janitor_context(16501, "x" * 3500, DEFAULTS) < start.janitor_context(16501, "x" * 3500, no_plan)
    assert start.make_api_key().startswith("muse-") and len(start.make_api_key()) > 30


def test_ready_box_explains_both_janitor_save_buttons(tmp_path, monkeypatch, capsys):
    """Janitor AI keeps the old link unless the config's own Save button is clicked first."""
    sys.path.insert(0, str(ROOT))
    import start

    monkeypatch.setattr(start, "JANITOR_FILE", tmp_path / "YOUR_JANITOR_SETTINGS.txt")
    start.print_janitor_box("https://a-b-c.trycloudflare.com", "muse-key", "muse", 12000, local_only=False)
    out = capsys.readouterr().out
    saved = (tmp_path / "YOUR_JANITOR_SETTINGS.txt").read_text(encoding="utf-8")
    for text in (out, saved):
        assert "https://a-b-c.trycloudflare.com/v1/chat/completions" in text
        assert "its own Save button" in text and "active config" in text and "refresh" in text
    assert "Muse is running" in out


def test_each_model_gets_its_own_janitor_temperature(tmp_path, monkeypatch, capsys):
    """Mistral-based models muddle facts when they run hot, so the green box says what suits each model."""
    sys.path.insert(0, str(ROOT))
    import copy

    import start
    from engine.settings import DEFAULTS

    settings = copy.deepcopy(DEFAULTS)
    settings["model"]["id"] = "large"
    assert start.janitor_temperature(settings) == catalog.by_key("large").temperature == 0.75
    settings["model"]["id"] = None  # a model of your own: the temperature from settings.json
    assert start.janitor_temperature(settings) == DEFAULTS["sampler"]["temperature"]
    assert all(0.5 <= model.temperature <= 1.2 for model in catalog.CATALOG)

    monkeypatch.setattr(start, "JANITOR_FILE", tmp_path / "YOUR_JANITOR_SETTINGS.txt")
    start.print_janitor_box("https://a-b-c.trycloudflare.com", "muse-key", "muse", 11000, local_only=False,
                            temperature=0.75)
    out = capsys.readouterr().out
    saved = (tmp_path / "YOUR_JANITOR_SETTINGS.txt").read_text(encoding="utf-8")
    assert "Temperature 0.75" in out and "Temperature 0.75" in saved and "Context size 11000" in out
