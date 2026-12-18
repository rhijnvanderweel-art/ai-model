#!/usr/bin/env python3
"""Fine-tune your roleplay model on your training set, on your own NVIDIA GPU (QLoRA).

What it does
  Loads the original (Hugging Face) version of the model Muse runs, in 4-bit, and trains a
  small LoRA "add-on" on top of it: the replies in training/data/train.jsonl, and optionally
  (--dpo) your swipe choices in training/data/preferences.jsonl. Only the replies are learned,
  never the character cards or your own messages. The base model is not changed.
  Then run export_lora_gguf.py, and Muse loads the add-on next time you start it.

You need
  An NVIDIA GPU: about 10 GB of VRAM for 8B models, 12-16 GB for 12B, 20-24 GB for 24B.
  The packages in training/requirements.txt (see training/README.md).

Examples
  python training/train.py                      # base model from settings.json, sensible defaults
  python training/train.py --epochs 3 --max-len 4096
  python training/train.py --dpo                # also learn from your swipes (experimental)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.prompting import attach_notes  # noqa: E402

IGNORE = -100


def need_packages():
    try:
        import peft  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as exc:
        sys.exit(f"Missing package: {exc.name}. Install the training packages first:\n"
                 f"  see training/README.md, step 1 (pip install -r training/requirements.txt)")


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ----------------------------------------------------------------------------- turning chats into tokens


class ChatEncoder:
    """Renders chats with the model's own chat template and marks the tokens to learn."""

    def __init__(self, tokenizer):
        if not getattr(tokenizer, "chat_template", None):
            sys.exit("This model has no chat template, so I don't know how it expects chats to look. "
                     "Train an instruct/roleplay model (the ones in Muse's list all have one).")
        if not tokenizer.is_fast:
            sys.exit("This model has no fast tokenizer (tokenizer.json); I can't line up replies with tokens.")
        self.tok = tokenizer
        self.fold_system = self._loses_system()

    def _apply(self, messages: list[dict], generation_prompt: bool = False) -> str:
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=generation_prompt)

    def _loses_system(self) -> bool:
        """Some templates (Mistral Nemo's, for one) only show the system message together with
        the LAST user message, so a chat that ends on a reply - every training example - would
        lose the character card. Others refuse a system message altogether."""
        probe = [{"role": "system", "content": "MUSESYSTEM"}, {"role": "user", "content": "Q"},
                 {"role": "assistant", "content": "A"}]
        try:
            return "MUSESYSTEM" not in self._apply(probe)
        except Exception:
            return True

    def prepare(self, messages: list[dict]) -> list[dict]:
        """For those templates, the system text goes at the top of the first user message instead,
        which is close to how KoboldCpp shows it to the model when you chat."""
        if not (self.fold_system and messages and messages[0]["role"] == "system"):
            return messages
        system, rest = messages[0]["content"], [dict(m) for m in messages[1:]]
        if rest and rest[0]["role"] == "user":
            rest[0]["content"] = f"{system}\n\n{rest[0]['content']}"
        else:
            rest.insert(0, {"role": "user", "content": system})
        return rest

    def render(self, messages: list[dict], generation_prompt: bool = False) -> str:
        return self._apply(self.prepare(messages), generation_prompt)

    def _end_marker(self) -> str:
        """What the template writes after a reply (e.g. <|eot_id|>), found with a probe."""
        probe = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "MUSEPROBE"}]
        text = self.render(probe)
        return text[text.rindex("MUSEPROBE") + len("MUSEPROBE"):].rstrip("\n ")

    def encode(self, messages: list[dict], targets: list[int]) -> tuple[list[int], list[int]] | None:
        """(input_ids, labels) with labels set only on the target replies (+ their end marker)."""
        full = self.render(messages)
        spans = []
        cursor = 0
        for i in targets:
            before = self.render(messages[:i], generation_prompt=True)
            upto = self.render(messages[: i + 1])
            if full.startswith(before) and full.startswith(upto) and len(upto) > len(before):
                spans.append((len(before), len(upto)))
            else:  # unusual template: find the reply text itself
                content = messages[i]["content"].strip()
                pos = full.find(content, cursor)
                if pos < 0:
                    return None
                end = pos + len(content)
                marker = self._end_marker()
                if marker and full.startswith(marker, end):
                    end += len(marker)
                spans.append((pos, end))
            cursor = spans[-1][1]
        enc = self.tok(full, add_special_tokens=False, return_offsets_mapping=True)
        ids = list(enc["input_ids"])
        labels = [IGNORE] * len(ids)
        for k, (a, b) in enumerate(enc["offset_mapping"]):
            if b > a and any(s <= a < e for s, e in spans):
                labels[k] = ids[k]
        if all(label == IGNORE for label in labels):
            return None
        return ids, labels


def with_reminder(messages: list[dict], last_target: int, reminder: str) -> list[dict]:
    """Copy of messages[:last_target+1] with the reminder on the user message before that reply,
    the way Muse sends it."""
    window = [dict(m) for m in messages[: last_target + 1]]
    if reminder:
        attach_notes(window[:-1], "", reminder)  # changes those message dicts in place
    return window


def windows(encoder: ChatEncoder, example: dict, max_len: int,
            force_start: int | None = None) -> list[tuple[int, tuple[list[int], list[int]]]]:
    """Split one conversation into pieces that fit in max_len tokens, newest first, so every
    learned reply gets as much of the chat before it as fits. Returns [(start, (ids, labels))]."""
    messages = example["messages"]
    reminder = example.get("reminder", "")
    head = messages[:1] if messages and messages[0]["role"] == "system" else []
    remaining = sorted(t for t in example["targets"] if len(head) <= t < len(messages))
    pieces = []
    while remaining:
        last = remaining[-1]

        def build(start: int):
            body = with_reminder(head + messages[start:], last - start + len(head), reminder)
            return encoder.encode(body, [t - start + len(head) for t in remaining if start <= t <= last])

        # A piece starts at one of your messages; the earliest start that still fits wins.
        starts = [force_start] if force_start is not None else \
            [i for i in range(len(head), last) if messages[i]["role"] == "user"]
        best, lo, hi = None, 0, len(starts) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            enc = build(starts[mid])
            if enc and len(enc[0]) <= max_len:
                best, hi = (starts[mid], enc), mid - 1
            else:
                lo = mid + 1
        if best is None:
            print(f"  ! A reply doesn't fit in --max-len {max_len} tokens with its context; skipped.")
            remaining.pop()
            continue
        pieces.append(best)
        remaining = [t for t in remaining if t < best[0]]
    return pieces


def preference_pair(encoder: ChatEncoder, row: dict, max_len: int):
    """Tokens for (chosen, rejected), cut at the same point in the chat so they compare fairly."""
    def convo(reply):
        return {"messages": row["messages"] + [{"role": "assistant", "content": reply}],
                "targets": [len(row["messages"])], "reminder": row.get("reminder", "")}
    longer, shorter = sorted((row["chosen"], row["rejected"]), key=len, reverse=True)
    first = windows(encoder, convo(longer), max_len)
    if not first:
        return None
    start = first[0][0]
    second = windows(encoder, convo(shorter), max_len, force_start=start)
    if not second:
        return None
    pieces = {longer: first[0][1], shorter: second[0][1]}
    return pieces[row["chosen"]], pieces[row["rejected"]]


# ----------------------------------------------------------------------------- model


def load_model(args, torch, transformers, peft):
    use_cuda = torch.cuda.is_available() and not args.cpu
    if not use_cuda and not args.cpu:
        sys.exit("No NVIDIA GPU found (or PyTorch was installed without CUDA). Training needs one;\n"
                 "see training/README.md step 1 for the right PyTorch install command.")
    if use_cuda:
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        print(f"GPU: {name} ({vram:.0f} GB)")
        bf16 = torch.cuda.is_bf16_supported()
        compute = torch.bfloat16 if bf16 else torch.float16
    else:
        print("Running on the CPU (only useful for tiny test models).")
        compute = torch.float32

    tok = transformers.AutoTokenizer.from_pretrained(args.base_model)
    kwargs = {}
    if use_cuda:
        kwargs["device_map"] = {"": 0}
        if not args.no_4bit:
            kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute,
            )
    dtype_key = "dtype" if _version(transformers.__version__) >= (4, 56) else "torch_dtype"
    kwargs[dtype_key] = compute
    print(f"Loading {args.base_model} ... (the first time, this downloads it)")
    try:
        model = transformers.AutoModelForCausalLM.from_pretrained(args.base_model, **kwargs)
    except OSError as exc:
        sys.exit(f"Could not load {args.base_model}: {exc}\n"
                 "If the model page on huggingface.co asks you to accept a license, accept it, then run\n"
                 "  huggingface-cli login   and paste a token from huggingface.co/settings/tokens")
    model.config.use_cache = False
    if use_cuda and not args.no_4bit:
        model = peft.prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=not args.no_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    elif not args.no_checkpointing:
        if hasattr(model, "activation_checkpointing_enable"):  # newer transformers
            model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        else:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if args.resume:
        model = peft.PeftModel.from_pretrained(model, args.resume, is_trainable=True)
    else:
        config = peft.LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                                 target_modules="all-linear", bias="none", task_type="CAUSAL_LM")
        model = peft.get_peft_model(model, config)
    model.print_trainable_parameters()
    device = torch.device("cuda" if use_cuda else "cpu")
    return model, tok, device, compute, use_cuda


def _version(text: str) -> tuple[int, int]:
    parts = [int("".join(ch for ch in p if ch.isdigit()) or 0) for p in text.split(".")[:2]]
    return parts[0], parts[1]


# ----------------------------------------------------------------------------- training


class Runner:
    def __init__(self, torch, model, device, compute, use_cuda):
        self.torch = torch
        self.model = model
        self.device = device
        self.use_cuda = use_cuda
        self.amp_dtype = compute if use_cuda else None
        self.scaler = torch.amp.GradScaler("cuda") if use_cuda and compute == torch.float16 else None

    def autocast(self):
        if self.amp_dtype is None:
            import contextlib
            return contextlib.nullcontext()
        return self.torch.autocast("cuda", dtype=self.amp_dtype)

    def token_logps(self, ids: list[int], labels: list[int]):
        """Log-probabilities of the labelled tokens (a 1-D tensor)."""
        torch = self.torch
        x = torch.tensor([ids], device=self.device)
        y = torch.tensor(labels[1:], device=self.device)
        with self.autocast():
            logits = self.model(input_ids=x).logits[0, :-1]
        keep = y != IGNORE
        logits = logits[keep].float()
        return torch.log_softmax(logits, dim=-1).gather(-1, y[keep].unsqueeze(-1)).squeeze(-1)

    def backward(self, loss):
        (self.scaler.scale(loss) if self.scaler else loss).backward()

    def step(self, optimizer, scheduler, params):
        if self.scaler:
            self.scaler.unscale_(optimizer)
        self.torch.nn.utils.clip_grad_norm_(params, 1.0)
        if self.scaler:
            self.scaler.step(optimizer)
            self.scaler.update()
        else:
            optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)


def make_optimizer(torch, transformers, params, lr, total_steps):
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    warmup = max(1, int(total_steps * 0.05))
    scheduler = transformers.get_cosine_schedule_with_warmup(optimizer, warmup, max(total_steps, warmup + 1))
    return optimizer, scheduler


def train_sft(runner: Runner, samples, args, transformers, save):
    torch = runner.torch
    params = [p for p in runner.model.parameters() if p.requires_grad]
    groups_per_epoch = math.ceil(len(samples) / args.grad_accum)
    optimizer, scheduler = make_optimizer(torch, transformers, params, args.lr, groups_per_epoch * args.epochs)
    runner.model.train()
    rng = random.Random(args.seed)
    step, started = 0, time.time()
    for epoch in range(1, args.epochs + 1):
        order = list(range(len(samples)))
        rng.shuffle(order)
        for g in range(0, len(order), args.grad_accum):
            group = [samples[i] for i in order[g:g + args.grad_accum]]
            n_tokens = sum(sum(1 for t in labels[1:] if t != IGNORE) for _, labels in group)
            total = 0.0
            for ids, labels in group:
                loss = -runner.token_logps(ids, labels).sum() / max(1, n_tokens)
                runner.backward(loss)
                total += loss.item()
            runner.step(optimizer, scheduler, params)
            step += 1
            if step == 1 or step % args.log_every == 0 or g + args.grad_accum >= len(order):
                elapsed = time.time() - started
                print(f"  epoch {epoch}/{args.epochs}  step {step}/{groups_per_epoch * args.epochs}  "
                      f"loss {total:.3f}  ({elapsed / 60:.1f} min)", flush=True)
        save(f"after epoch {epoch}")


def train_dpo(runner: Runner, pairs, args, transformers, save):
    """Direct Preference Optimization: prefer the reply you kept over the ones you swiped away."""
    torch = runner.torch
    model = runner.model
    for module in model.modules():  # dropout makes the comparison noisy
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    print("  Measuring the starting point ...")
    reference = []
    with torch.no_grad():
        for chosen, rejected in pairs:
            reference.append((runner.token_logps(*chosen).sum().item(), runner.token_logps(*rejected).sum().item()))
    params = [p for p in model.parameters() if p.requires_grad]
    groups_per_epoch = math.ceil(len(pairs) / args.grad_accum)
    optimizer, scheduler = make_optimizer(torch, transformers, params, args.dpo_lr, groups_per_epoch * args.dpo_epochs)
    model.train()
    rng = random.Random(args.seed + 1)
    step = 0
    for epoch in range(1, args.dpo_epochs + 1):
        order = list(range(len(pairs)))
        rng.shuffle(order)
        for g in range(0, len(order), args.grad_accum):
            batch = order[g:g + args.grad_accum]
            wins, total = 0, 0.0
            for i in batch:
                chosen, rejected = pairs[i]
                ref_c, ref_r = reference[i]
                logp_c = runner.token_logps(*chosen).sum()
                logp_r = runner.token_logps(*rejected).sum()
                margin = args.dpo_beta * ((logp_c - ref_c) - (logp_r - ref_r))
                loss = -torch.nn.functional.logsigmoid(margin) / len(batch)
                runner.backward(loss)
                total += loss.item()
                wins += int(margin.item() > 0)
            runner.step(optimizer, scheduler, params)
            step += 1
            if step == 1 or step % args.log_every == 0 or g + args.grad_accum >= len(order):
                print(f"  preference epoch {epoch}/{args.dpo_epochs}  step {step}  loss {total:.3f}  "
                      f"prefers your choice in {wins}/{len(batch)}", flush=True)
        save(f"after preference epoch {epoch}")


# ----------------------------------------------------------------------------- main


def default_base_model() -> str | None:
    try:
        from engine.settings import load_settings
        return load_settings()["model"].get("hf_base")
    except Exception:
        return None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-model", default=None,
                   help="Hugging Face model id or folder (default: the original of the model in settings.json)")
    p.add_argument("--data", default=str(ROOT / "training" / "data" / "train.jsonl"))
    p.add_argument("--prefs", default=str(ROOT / "training" / "data" / "preferences.jsonl"))
    p.add_argument("--out", default=str(ROOT / "training" / "output" / "lora"))
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4, help="learning rate (default 1e-4)")
    p.add_argument("--rank", type=int, default=16, help="LoRA rank: bigger learns more, uses more memory")
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--max-len", type=int, default=2048, help="tokens per training piece (4096 needs more VRAM)")
    p.add_argument("--grad-accum", type=int, default=8, help="conversations per training step")
    p.add_argument("--dpo", action="store_true", help="after the normal training, learn from your swipes")
    p.add_argument("--dpo-only", action="store_true", help="skip the normal training (use with --resume)")
    p.add_argument("--dpo-epochs", type=int, default=1)
    p.add_argument("--dpo-lr", type=float, default=2e-5)
    p.add_argument("--dpo-beta", type=float, default=0.1)
    p.add_argument("--resume", default=None, help="continue training an existing LoRA folder")
    p.add_argument("--no-4bit", action="store_true", help="load the model in 16-bit (needs much more VRAM)")
    p.add_argument("--no-checkpointing", action="store_true", help="faster, but uses much more VRAM")
    p.add_argument("--cpu", action="store_true", help="train on the CPU (only for tiny test models)")
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args(argv)

    args.base_model = args.base_model or default_base_model()
    if not args.base_model:
        sys.exit("Which model should I train? Your settings.json has no original model for the current one\n"
                 "(custom models and the XL model don't). Pass it, e.g.  --base-model TheDrummer/Cydonia-24B-v4.3")
    examples = [] if args.dpo_only else load_jsonl(Path(args.data))
    pref_rows = load_jsonl(Path(args.prefs)) if (args.dpo or args.dpo_only) else []
    if not examples and not pref_rows:
        sys.exit(f"No training data at {args.data}. Run  python training/build_dataset.py  first.")
    if (args.dpo or args.dpo_only) and not pref_rows:
        print("No swipe pairs found (preferences.jsonl), so only the normal training runs.")

    need_packages()
    import peft
    import torch
    import transformers

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model, tok, device, compute, use_cuda = load_model(args, torch, transformers, peft)
    encoder = ChatEncoder(tok)

    samples = [piece for example in examples for _, piece in windows(encoder, example, args.max_len)]
    pairs = []
    for row in pref_rows:
        if row["chosen"] != row["rejected"]:
            pair = preference_pair(encoder, row, args.max_len)
            if pair:
                pairs.append(pair)
    reply_tokens = sum(sum(1 for t in labels if t != IGNORE) for _, labels in samples)
    print(f"Training pieces: {len(samples)} ({reply_tokens:,} reply tokens to learn); swipe pairs: {len(pairs)}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def save(when: str):
        model.save_pretrained(out)
        info = {"base_model": args.base_model, "saved": time.strftime("%Y-%m-%d %H:%M"), "when": when,
                "pieces": len(samples), "pairs": len(pairs),
                "settings": {k: v for k, v in vars(args).items() if k not in ("data", "prefs", "out")}}
        (out / "muse_training.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(f"  Saved the LoRA to {out} ({when})")

    runner = Runner(torch, model, device, compute, use_cuda)
    try:
        if samples:
            print("Learning from your replies ...")
            train_sft(runner, samples, args, transformers, save)
        if pairs:
            print("Learning from your swipes ...")
            train_dpo(runner, pairs, args, transformers, save)
    except torch.cuda.OutOfMemoryError:
        sys.exit("\nThe GPU ran out of memory. Try  --max-len 1024 , close other programs (games, browsers),\n"
                 "or train a smaller model. Whatever was saved before this point is still in " + str(out))
    print("\nDone! Next: python training/export_lora_gguf.py  (turns it into a file Muse can load)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
