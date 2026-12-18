"""A tiny random Llama model in Hugging Face format, for testing the training tools offline.

It has a real SentencePiece tokenizer (byte fallback, so any text works) and a ChatML chat
template, like the real models, but only ~0.2M parameters. Needs: torch, transformers,
sentencepiece.

    python tests/tiny_hf_model.py OUT_DIR
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

CHATML = (
    "{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\\n' + m['content'] + '<|im_end|>' + '\\n' }}"
    "{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)

CORPUS = """The fog rolled over the harbour as the lamplighter climbed the ladder.
"You're late," she said, not unkindly, and handed him the lantern.
He laughed, a short tired sound. The rain had soaked through his coat hours ago.
Somewhere below, a bell rang twice; the night watch was changing.
She watched him for a long moment, then looked away before he could see her smile.
Holmes steepled his fingers. "You have been in Afghanistan, I perceive."
I asked whether he would take the case. He only lit his pipe and said nothing.
Her voice cracked on the last word. She set the cup down very carefully.
What do you want from me? Tell me the truth, just this once.
The tavern smelled of woodsmoke and spilled ale, and somebody was singing badly.
"""


def build(out_dir: str | Path, hidden: int = 64, layers: int = 2, heads: int = 2, seed: int = 0) -> Path:
    import sentencepiece as spm
    import torch
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_io = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter((CORPUS * 3).splitlines()), model_writer=model_io,
        vocab_size=400, model_type="bpe", byte_fallback=True, character_coverage=1.0,
        user_defined_symbols=["<|im_start|>", "<|im_end|>"], unk_id=0, bos_id=1, eos_id=2, pad_id=-1,
        normalization_rule_name="identity", remove_extra_whitespaces=False, minloglevel=2,
    )
    (out / "tokenizer.model").write_bytes(model_io.getvalue())
    (out / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "LlamaTokenizer", "bos_token": "<s>", "eos_token": "<|im_end|>", "unk_token": "<unk>",
        "add_bos_token": False, "add_eos_token": False, "legacy": False, "chat_template": CHATML,
    }), encoding="utf-8")
    tok = AutoTokenizer.from_pretrained(out)
    tok.chat_template = CHATML
    tok.save_pretrained(out)

    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=len(tok), hidden_size=hidden, intermediate_size=hidden * 2, num_hidden_layers=layers,
        num_attention_heads=heads, num_key_value_heads=heads, max_position_embeddings=4096,
        bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id, tie_word_embeddings=False,
    )
    LlamaForCausalLM(config).save_pretrained(out)
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(build(sys.argv[1]))
