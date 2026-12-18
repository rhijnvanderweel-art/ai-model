"""Find out what graphics card (and how much video memory) this PC has.

NVIDIA cards are read with nvidia-smi. On Windows every card (AMD and Intel too) is also
read from the registry, which reports the real amount of video memory. Apple Silicon Macs
share memory between CPU and GPU, so we count about 70% of it. Anything we can't detect,
the user can simply tell us.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

GIB = 1024**3


@dataclass
class GPU:
    vendor: str  # nvidia | amd | intel | apple | other
    name: str
    vram_gb: float


@dataclass
class Hardware:
    system: str  # Windows | Linux | Darwin
    machine: str  # x86_64 | arm64 | ...
    ram_gb: float
    gpus: list[GPU]

    @property
    def best_gpu(self) -> GPU | None:
        if not self.gpus:
            return None
        # Prefer NVIDIA (CUDA is fastest), then the card with the most memory.
        return max(self.gpus, key=lambda g: (g.vendor == "nvidia", g.vram_gb))

    @property
    def gpu_mode(self) -> str:
        """How KoboldCpp should use the hardware: cuda | vulkan | metal | cpu."""
        gpu = self.best_gpu
        if gpu is None:
            return "cpu"
        if gpu.vendor == "nvidia":
            return "cuda"
        if gpu.vendor == "apple":
            return "metal"
        if gpu.vram_gb >= 3.5:
            return "vulkan"
        return "cpu"

    @property
    def vram_gb(self) -> float:
        gpu = self.best_gpu
        if gpu is None or self.gpu_mode == "cpu":
            return 0.0
        return gpu.vram_gb


def vendor_of(name: str) -> str:
    low = name.lower()
    if "nvidia" in low or "geforce" in low or "quadro" in low or "tesla" in low or "rtx" in low:
        return "nvidia"
    if "amd" in low or "radeon" in low or "ati " in low:
        return "amd"
    if "intel" in low or " arc" in low:
        return "intel"
    if "apple" in low:
        return "apple"
    return "other"


_VIRTUAL = re.compile(r"basic display|basic render|virtual|parsec|citrix|remote|vmware|hyper-v|spacedesk|meta|dummy|idd", re.I)


def parse_nvidia_smi(output: str) -> list[GPU]:
    gpus = []
    for line in output.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            mib = float(parts[-1])
        except ValueError:
            continue
        gpus.append(GPU("nvidia", ",".join(parts[:-1]), round(mib / 1024, 1)))
    return gpus


def _nvidia_smi_path() -> str | None:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    if os.name == "nt":
        for candidate in (
            Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe",
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe",
        ):
            if candidate.exists():
                return str(candidate)
    return None


def detect_nvidia() -> list[GPU]:
    smi = _nvidia_smi_path()
    if not smi:
        return []
    try:
        out = subprocess.run(
            [smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_nvidia_smi(out.stdout) if out.returncode == 0 else []


def detect_windows_registry() -> list[GPU]:
    """Every display adapter Windows knows about, with its real video memory."""
    try:
        import winreg  # type: ignore[import-not-found]
    except ImportError:
        return []
    gpus: list[GPU] = []
    path = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    try:
        root = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path)
    except OSError:
        return []
    with root:
        index = 0
        while True:
            try:
                sub = winreg.EnumKey(root, index)
            except OSError:
                break
            index += 1
            if not sub.isdigit():
                continue
            try:
                with winreg.OpenKey(root, sub) as key:
                    name = str(winreg.QueryValueEx(key, "DriverDesc")[0])
                    memory = None
                    for value_name in ("HardwareInformation.qwMemorySize", "HardwareInformation.MemorySize"):
                        try:
                            memory = winreg.QueryValueEx(key, value_name)[0]
                            break
                        except OSError:
                            continue
            except OSError:
                continue
            if isinstance(memory, (bytes, bytearray)):
                memory = int.from_bytes(bytes(memory[:8]).ljust(8, b"\0"), "little")
            if not memory or _VIRTUAL.search(name):
                continue
            gpus.append(GPU(vendor_of(name), name, round(int(memory) / GIB, 1)))
    return gpus


def detect_linux_amd() -> list[GPU]:
    gpus = []
    for vram_file in Path("/sys/class/drm").glob("card*/device/mem_info_vram_total"):
        try:
            total = int(vram_file.read_text().strip())
        except (OSError, ValueError):
            continue
        name = "AMD GPU"
        product = vram_file.parent / "product_name"
        if product.exists():
            name = product.read_text(errors="replace").strip() or name
        gpus.append(GPU("amd", name, round(total / GIB, 1)))
    return gpus


def total_ram_gb() -> float:
    try:
        if os.name == "nt":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatus()
            status.dwLength = ctypes.sizeof(MemoryStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))  # type: ignore[attr-defined]
            return round(status.ullTotalPhys / GIB, 1)
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=10)
            return round(int(out.stdout.strip()) / GIB, 1)
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) * 1024 / GIB, 1)
    except (OSError, ValueError, AttributeError, subprocess.SubprocessError):
        pass
    return 0.0


def detect() -> Hardware:
    system = platform.system()
    machine = platform.machine().lower()
    machine = {"amd64": "x86_64", "aarch64": "arm64"}.get(machine, machine)
    ram = total_ram_gb()
    gpus = detect_nvidia()
    if system == "Darwin" and machine == "arm64":
        gpus.append(GPU("apple", "Apple Silicon (shared memory)", round(ram * 0.7, 1)))
    elif system == "Windows":
        have_nvidia_smi = bool(gpus)
        for gpu in detect_windows_registry():
            if gpu.vendor == "nvidia" and have_nvidia_smi:
                continue  # nvidia-smi already gave exact numbers for NVIDIA cards
            gpus.append(gpu)
    elif system == "Linux":
        gpus += detect_linux_amd()
    return Hardware(system=system, machine=machine, ram_gb=ram, gpus=gpus)
