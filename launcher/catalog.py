"""The models Muse can set up for you, by how much video memory (VRAM) your graphics card has.

All of them are open models fine-tuned by the community specifically for roleplay and
storytelling, in GGUF format (the format KoboldCpp runs). Bigger models know more about
shows, books and games and play characters with more nuance, but need more memory.

Each entry also names the original model it came from ("hf_base"): that's what
training/train.py fine-tunes if you train your own version.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelChoice:
    key: str
    name: str
    for_whom: str
    min_vram_gb: float
    repo: str
    file: str
    size_bytes: int
    context: int
    hf_base: str
    about: str

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/main/{self.file}?download=true"

    @property
    def size_gb(self) -> float:
        return self.size_bytes / 1024**3


CATALOG: list[ModelChoice] = [
    ModelChoice(
        key="small",
        name="Stheno 8B (Llama 3)",
        for_whom="6-8 GB graphics cards, or no graphics card (slow)",
        min_vram_gb=0,
        repo="bartowski/L3-8B-Stheno-v3.2-GGUF",
        file="L3-8B-Stheno-v3.2-Q4_K_M.gguf",
        size_bytes=0,
        context=8192,
        hf_base="Sao10K/L3-8B-Stheno-v3.2",
        about="A small, much-loved roleplay model: lively, emotional, follows character cards well.",
    ),
    ModelChoice(
        key="medium",
        name="Mag-Mell 12B (Mistral Nemo)",
        for_whom="10-12 GB graphics cards",
        min_vram_gb=10,
        repo="bartowski/MN-12B-Mag-Mell-R1-GGUF",
        file="MN-12B-Mag-Mell-R1-Q4_K_M.gguf",
        size_bytes=0,
        context=16384,
        hf_base="inflatebot/MN-12B-Mag-Mell-R1",
        about="One of the best-rated 12B storytelling models: rich prose, strong characters.",
    ),
    ModelChoice(
        key="large",
        name="Cydonia 24B (Mistral Small)",
        for_whom="16 GB graphics cards",
        min_vram_gb=15,
        repo="bartowski/TheDrummer_Cydonia-24B-v4.1-GGUF",
        file="TheDrummer_Cydonia-24B-v4.1-IQ4_XS.gguf",
        size_bytes=0,
        context=16384,
        hf_base="TheDrummer/Cydonia-24B-v4.1",
        about="A big step up: knows far more about shows and keeps characters consistent for longer.",
    ),
    ModelChoice(
        key="xl",
        name="Cydonia 24B, high quality",
        for_whom="24 GB graphics cards and up",
        min_vram_gb=22,
        repo="bartowski/TheDrummer_Cydonia-24B-v4.1-GGUF",
        file="TheDrummer_Cydonia-24B-v4.1-Q5_K_M.gguf",
        size_bytes=0,
        context=32768,
        hf_base="TheDrummer/Cydonia-24B-v4.1",
        about="The same model at higher precision, with twice the memory for long chats.",
    ),
]


def by_key(key: str | None) -> ModelChoice | None:
    return next((m for m in CATALOG if m.key == key), None)


def recommend(vram_gb: float, gpu_mode: str) -> ModelChoice:
    """The biggest model that comfortably fits this graphics card."""
    if gpu_mode == "cpu":
        return CATALOG[0]
    best = CATALOG[0]
    for model in CATALOG:
        if vram_gb >= model.min_vram_gb:
            best = model
    return best
