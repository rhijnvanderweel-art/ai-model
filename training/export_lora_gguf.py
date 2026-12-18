#!/usr/bin/env python3
"""Turn your trained LoRA into a GGUF file that KoboldCpp can load, and tell Muse to use it.

  python training/export_lora_gguf.py                 # training/output/lora -> models/muse-lora.gguf
  python training/export_lora_gguf.py --out models/my-style.gguf
  python training/export_lora_gguf.py --off           # go back to the plain model

The first run downloads the official converter (from llama.cpp, the exact version KoboldCpp
v1.126.2 ships, about 3 MB) and checks every file against the hashes in converter_files.txt.
It reads the original model's config.json from Hugging Face (or from --base, a local folder).

A LoRA only works with the model it was trained on: the GGUF you run must be a version of
the same model (any quantization is fine).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.settings import ROOT as PROJECT_ROOT, SETTINGS_FILE, load_settings, save_settings  # noqa: E402
from launcher.koboldcpp import KOBOLDCPP_VERSION  # noqa: E402

MANIFEST = Path(__file__).resolve().parent / "converter_files.txt"
RAW_URL = "https://raw.githubusercontent.com/LostRuins/koboldcpp/{version}/{path}"
USER_AGENT = "muse-launcher/1.0"


class ExportError(Exception):
    pass


def read_manifest(path: Path = MANIFEST) -> list[tuple[str, str]]:
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            digest, name = line.split(None, 1)
            entries.append((digest, name.strip()))
    return entries


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ensure_converter(dest: Path, version: str = KOBOLDCPP_VERSION, manifest: Path = MANIFEST,
                     url_template: str = RAW_URL, log=print) -> Path:
    """Download (once) and verify the converter files. Returns the converter script."""
    entries = read_manifest(manifest)
    todo = [(d, n) for d, n in entries if not (dest / n).exists() or _sha256(dest / n) != d]
    if todo:
        log(f"Downloading the LoRA converter ({len(todo)} files) ...")

        def fetch(entry):
            digest, name = entry
            url = url_template.format(version=version, path=name)
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            last = None
            for _ in range(4):
                try:
                    with urllib.request.urlopen(request, timeout=60) as resp:
                        data = resp.read()
                    break
                except (urllib.error.URLError, OSError) as exc:
                    last = exc
            else:
                raise ExportError(f"Could not download {name}: {last}")
            if hashlib.sha256(data).hexdigest() != digest:
                raise ExportError(f"{name} doesn't match its expected hash; not using it.")
            target = dest / name
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".part")
            tmp.write_bytes(data)
            os.replace(tmp, target)

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(fetch, todo))
    return dest / "convert_lora_to_gguf.py"


def read_adapter(lora_dir: Path) -> dict:
    config = lora_dir / "adapter_config.json"
    if not config.exists():
        raise ExportError(f"No trained LoRA in {lora_dir} (adapter_config.json is missing). "
                          "Run  python training/train.py  first.")
    if not any((lora_dir / n).exists() for n in ("adapter_model.safetensors", "adapter_model.bin")):
        raise ExportError(f"{lora_dir} has no adapter weights (adapter_model.safetensors).")
    return json.loads(config.read_text(encoding="utf-8"))


def convert(lora_dir: Path, out: Path, base: str | None, outtype: str, converter: Path, log=print) -> Path:
    adapter = read_adapter(lora_dir)
    base = base or adapter.get("base_model_name_or_path")
    if not base:
        raise ExportError("I can't tell which model this LoRA belongs to; pass --base <model id or folder>.")
    cmd = [sys.executable, str(converter), "--outfile", str(out), "--outtype", outtype]
    cmd += ["--base", str(base)] if Path(base).is_dir() else ["--base-model-id", base]
    cmd.append(str(lora_dir))
    out.parent.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k != "NO_LOCAL_GGUF"}
    log(f"Converting the LoRA for {base} ...")
    result = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if result.returncode != 0 or not out.exists():
        tail = "\n".join((result.stderr or result.stdout).strip().splitlines()[-15:])
        raise ExportError(f"The converter failed:\n{tail}")
    with open(out, "rb") as fh:
        if fh.read(4) != b"GGUF":
            raise ExportError(f"{out} is not a GGUF file; something went wrong.")
    return out


def use_lora(path: Path | None, settings_file: Path = SETTINGS_FILE, log=print) -> None:
    settings = load_settings(settings_file)
    if path is None:
        settings["model"]["lora"] = None
    else:
        try:
            settings["model"]["lora"] = path.resolve().relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            settings["model"]["lora"] = str(path.resolve())
    save_settings(settings, settings_file)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lora", default=str(ROOT / "training" / "output" / "lora"), help="the trained LoRA folder")
    p.add_argument("--out", default=str(ROOT / "models" / "muse-lora.gguf"), help="the GGUF file to write")
    p.add_argument("--base", default=None, help="original model id or local folder (default: from the LoRA)")
    p.add_argument("--outtype", default="f16", choices=["f16", "bf16", "f32", "q8_0"])
    p.add_argument("--converter-dir", default=str(ROOT / "training" / "llama.cpp" / KOBOLDCPP_VERSION))
    p.add_argument("--no-settings", action="store_true", help="don't switch Muse over to the new LoRA")
    p.add_argument("--off", action="store_true", help="stop using a LoRA (Muse runs the plain model again)")
    args = p.parse_args(argv)

    try:
        if args.off:
            use_lora(None)
            print("Muse will run without a LoRA from the next start.")
            return 0
        lora_dir = Path(args.lora)
        adapter = read_adapter(lora_dir)
        current = (load_settings()["model"].get("hf_base") or "").lower()
        trained_on = str(args.base or adapter.get("base_model_name_or_path") or "")
        if current and trained_on and not Path(trained_on).is_dir() and current != trained_on.lower():
            print(f"Warning: this LoRA was trained on {trained_on}, but Muse is set up for {current}.\n"
                  "It only works with the model it was trained on.")
        converter = ensure_converter(Path(args.converter_dir))
        out = convert(lora_dir, Path(args.out), args.base, args.outtype, converter)
    except ExportError as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 1
    size = out.stat().st_size / 1024 ** 2
    print(f"Saved {out} ({size:.0f} MB).")
    if not args.no_settings:
        use_lora(out)
        print("Muse will load it from the next start (look for '+ your LoRA' when it starts).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
