# Train Muse on your own taste (optional)

Muse already works without this. Training is for later, when you have chatted a while and
want the model to write **more like the replies you love**: your favourite pacing, tone,
humour and emotional depth.

> **Good to know first**
> - Training teaches *style and taste*, not facts. To make the model know a show, use
>   lorebooks (see the main README): cheaper, more accurate, and instant.
> - You need an **NVIDIA graphics card**. AMD/Intel cards and Macs can run Muse, but not
>   this trainer.
> - Everything stays on your PC: your chats, the training, the result.

| Model you run in Muse | What gets trained (downloaded once) | Graphics card memory |
|---|---|---|
| Small (8B) | `Sao10K/L3-8B-Stheno-v3.2` | about 10 GB |
| Medium or Medium compact (12B) | `TheDrummer/Rocinante-X-12B-v1` | 12 to 16 GB |
| Large (24B) | `TheDrummer/Cydonia-24B-v4.3` | 20 to 24 GB |

The original model is a big download (16 to 48 GB) the first time.

The XL model (Artemis 31B, a Gemma 4 model) can't be trained with this kit yet. With a
24 GB card you can switch Muse to the Large model (`python start.py --choose-model`) and
train that one instead.

## Step 0: collect good chats

1. Open `settings.json` (in the Muse folder) with Notepad and change
   `"save_chats_for_training": false` to `true`. Save, then restart Muse.
2. Roleplay as usual. From now on Muse keeps a copy of each chat in `data/chats/`.
3. Curate as you go: **swipe away** replies you don't like, and **edit** replies into what you
   wish the model had written. The trainer learns from exactly that:
   - replies you answered = approved, they are learned;
   - when you swiped, the reply you kept beats the ones you swiped away;
   - when you edited a reply a lot, your version beats the original.

A few hundred approved replies make a real difference. You can also add hand-written
examples in `training/examples/` (seven are included; see the README there).

## Step 1: install (once)

Open a terminal in the Muse folder (in File Explorer: click the address bar, type `cmd`,
press Enter) and run:

```
py -3 -m venv .venv
.venv\Scripts\activate
```

Then install PyTorch **with CUDA**: go to <https://pytorch.org/get-started/locally/>, pick
*Stable, Windows, Pip, Python* and the newest *CUDA*, and run the command it shows
(it looks like `pip install torch --index-url https://download.pytorch.org/whl/cu...`).
On Linux, `pip install torch` already includes CUDA. Then:

```
pip install -r training\requirements.txt
```

(Mac/Linux: `python3 -m venv .venv`, `source .venv/bin/activate`, and forward slashes.)

Next time you only need `.venv\Scripts\activate`.

## Step 2: build the training set

```
python training\build_dataset.py
```

It prints how many replies it found and saves them in `training/data/`.

## Step 3: train

```
python training\train.py
```

Add `--dpo` to also learn from your swipes (experimental, needs swipe data). It shows the
progress; expect roughly 15 to 90 minutes for a few hundred replies, depending on your card.
If it runs out of memory: add `--max-len 1024`, and close games and browsers.

## Step 4: use it

```
python training\export_lora_gguf.py
```

This turns the result into `models/muse-lora.gguf` and tells Muse to use it. Start Muse
again (START.bat); it says *+ your LoRA muse-lora.gguf* while starting.

Don't like the result? `python training\export_lora_gguf.py --off` switches back to the
plain model. Nothing is deleted.

## Tips

- **Quality over quantity.** Ten replies you love beat a hundred okay ones. Delete chats you
  didn't enjoy from `data/chats/` before building the training set.
- **Too much of a good thing:** if the model starts repeating phrases from your chats or
  sounds samey, train with `--epochs 1`, or a lower learning rate like `--lr 5e-5`.
- **Train again any time:** build the training set again after more chats and retrain. Each
  run starts fresh from the original model.
- **Changed models in Muse?** Retrain: an add-on only works with the model it was trained on.

## How it works (for the curious)

- **QLoRA:** the original model is loaded in 4-bit and only a small add-on (a LoRA, about
  80 to 200 MB) is trained. KoboldCpp applies it on top of the model you already run.
- **Only replies are learned.** The character cards and your messages are context; the loss
  is computed only on the character's replies (and the end-of-reply marker).
- **Same prompts as in use.** Each example is built exactly like Muse builds prompts
  (director prompt, card, the reminder on the latest message), so training matches use.
- **Long chats are split** into pieces that fit (`--max-len`), each with as much of the chat
  before it as fits, so every approved reply is learned once.
- **Swipes become preferences** (`--dpo`): Direct Preference Optimization nudges the model
  toward the replies you kept and away from the ones you swiped.
- **Export** uses llama.cpp's official converter, the exact version KoboldCpp v1.126.2
  ships, downloaded once and checked against the hashes in `converter_files.txt`.
