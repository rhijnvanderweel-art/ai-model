"""The models Muse can set up for you, by how much video memory (VRAM) your graphics card has.

All of them are open models fine-tuned by the community specifically for roleplay and
storytelling, in GGUF format (the format KoboldCpp runs). Bigger models know more about
shows, books and games and play characters with more nuance, but need more memory.
Sizes are the exact file sizes on Hugging Face, so a download can be checked when it ends.

Each entry also names the original model it came from ("hf_base"): that's what
training/train.py fine-tunes if you train your own version. The XL model has none:
Muse's training kit doesn't support that model family (Gemma 4) yet.

"temperature" is the Temperature to set in Janitor AI for that model. Mistral-based models
(Nemo, Small) get muddled and invent things sooner when it runs hot, so they get a calmer one.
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
    hf_base: str | None
    about: str
    temperature: float = 0.9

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
        for_whom="4-6 GB graphics cards, or no graphics card (slow)",
        min_vram_gb=0,
        repo="bartowski/L3-8B-Stheno-v3.2-GGUF",
        file="L3-8B-Stheno-v3.2-Q4_K_M.gguf",
        size_bytes=4_920_734_240,
        context=8192,
        hf_base="Sao10K/L3-8B-Stheno-v3.2",
        about="A small, much-loved roleplay model: lively, emotional, follows character cards well.",
    ),
    ModelChoice(
        key="medium_lite",
        name="Rocinante-X 12B, compact",
        for_whom="8 GB graphics cards",
        min_vram_gb=7.5,
        repo="bartowski/TheDrummer_Rocinante-X-12B-v1-GGUF",
        file="TheDrummer_Rocinante-X-12B-v1-IQ3_M.gguf",
        size_bytes=5_722_235_552,
        context=12288,
        hf_base="TheDrummer/Rocinante-X-12B-v1",
        about="The 12B below, packed tighter to fit 8 GB cards: a bigger brain and longer memory than the 8B.",
        temperature=0.8,
    ),
    ModelChoice(
        key="medium",
        name="Rocinante-X 12B (Mistral Nemo)",
        for_whom="10-12 GB graphics cards",
        min_vram_gb=10,
        repo="bartowski/TheDrummer_Rocinante-X-12B-v1-GGUF",
        file="TheDrummer_Rocinante-X-12B-v1-Q4_K_M.gguf",
        size_bytes=7_477_207_712,
        context=16384,
        hf_base="TheDrummer/Rocinante-X-12B-v1",
        about="A 12B made for roleplay: warm, vivid writing and characters that feel alive.",
        temperature=0.8,
    ),
    ModelChoice(
        key="large",
        name="Cydonia 24B (Mistral Small)",
        for_whom="16 GB graphics cards",
        min_vram_gb=15,
        repo="bartowski/TheDrummer_Cydonia-24B-v4.3-GGUF",
        file="TheDrummer_Cydonia-24B-v4.3-IQ4_XS.gguf",
        size_bytes=12_758_916_512,
        context=16384,
        hf_base="TheDrummer/Cydonia-24B-v4.3",
        about="A big step up: knows far more about shows, brings up story details on its own, stays in character.",
        temperature=0.75,
    ),
    ModelChoice(
        key="xl",
        name="Artemis 31B (Gemma 4)",
        for_whom="24 GB graphics cards and up",
        min_vram_gb=22,
        repo="bartowski/TheDrummer_Artemis-31B-v1.2-GGUF",
        file="TheDrummer_Artemis-31B-v1.2-IQ4_XS.gguf",
        size_bytes=17_232_447_936,
        context=16384,
        hf_base=None,
        about="The smartest choice: the most show knowledge and emotional depth, and sharp at keeping a story straight.",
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
