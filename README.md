# Muse: your own roleplay AI for Janitor AI

Muse turns your PC into a private roleplay AI that plugs straight into Janitor AI. Double-click
one file and Muse:

1. looks at your graphics card and picks the best roleplay model it can run,
2. downloads everything it needs (only the first time),
3. starts the model and gives you the three things Janitor AI asks for:
   a **model name**, a **proxy URL** and an **API key**.

On top of the model, Muse adds its own roleplay engine. Before each reply, the model quietly
plans the scene: who is there, what just changed, and whose moment it is. Then it writes.
Characters stay in character and react the way *they* would, everyone in a scene gets to
speak in their own voice, what happens to *your* character comes first, big moments get big,
long replies (small talk stays short), and nobody talks like an assistant.

> **Honest note: what "your own AI" means here**
>
> Muse doesn't train a brand-new AI from scratch. That takes thousands of top-end GPUs and
> months of work, far beyond any home PC. Instead, Muse runs the best **open roleplay models**
> the community has fine-tuned, on *your* PC, and wraps them in a roleplay engine made for
> Janitor AI.
>
> - **Show knowledge** comes from two places: what the model learned in training (big shows,
>   anime, games and books are usually well known, and bigger models know more), and
>   **lorebooks**, which give it the exact canon of any show you like (see below).
> - **Your own fine-tune** is possible too, later: Muse can save your chats, and
>   [`training/`](training/README.md) teaches the model to write more like the replies you
>   loved. That part needs an NVIDIA graphics card.

---

## What you need

- A **Windows PC** (Mac and Linux work too), ideally with a graphics card that has 6 GB of
  video memory (VRAM) or more. Not sure how much you have? Task Manager > Performance > GPU >
  "Dedicated GPU memory".
- **Python** (free): get it from [python.org/downloads](https://www.python.org/downloads/).
  While installing, **tick "Add python.exe to PATH"** at the bottom of the first screen.
- **Disk space**: 5 to 17 GB for the model, plus about 1 GB for the programs.
- An internet connection (Janitor AI reaches your PC through a free, secure Cloudflare link).

Muse suggests a model for your card. You can always pick another one.

| Your graphics card | Model Muse suggests | Download | Chat memory in Janitor |
|---|---|---|---|
| None, or 4-6 GB | Stheno 8B (Llama 3) | 4.6 GB | about 3,000 tokens |
| 8 GB | Rocinante-X 12B, compact | 5.3 GB | about 7,000 tokens |
| 10-12 GB | Rocinante-X 12B (Mistral Nemo) | 7.0 GB | about 11,000 tokens |
| 16 GB | Cydonia 24B v4.3 (Mistral Small) | 11.9 GB | about 11,000 tokens |
| 24 GB or more | Artemis 31B v1.2 (Gemma 4) | 16.0 GB | about 11,000 tokens |

Bigger models know more about shows and play characters with more nuance. "Chat memory" is
how much of the conversation (plus the character card) the model can see at once:
roughly 1,000 tokens is 750 words. Without a graphics card everything still works, it's
just slow (think a minute per reply instead of seconds).

---

## Start Muse

**Windows:** double-click **`START.bat`**.
**Mac / Linux:** open a terminal in the Muse folder and run `./start.sh`.

The first time:

1. Muse shows your graphics card and the models. Press **Enter** to take the recommended one.
2. It downloads KoboldCpp (the program that runs the model), the model itself, and
   cloudflared (for the link). This can take a while. If it gets interrupted, just start
   Muse again: downloads continue where they stopped.
3. A green box appears:

```
==========================================================================
  MUSE IS READY  -  paste these three into Janitor AI
==========================================================================
    Model name ..... muse
    Proxy URL ...... https://something-random.trycloudflare.com/v1/chat/completions
    API Key ........ muse-AbC123...
```

**Keep this window open while you roleplay.** Each reply shows up in it, so you can see Muse
working. Close it (or press Ctrl+C) to stop.

The same details are saved in `YOUR_JANITOR_SETTINGS.txt` in the Muse folder.

## Connect Janitor AI

1. Open a chat with any character on Janitor AI.
2. Open the menu (top right) > **API Settings** > **Proxy**, and click **+ New** (on older
   versions of the site: **Add Configuration**).
3. Give it a name (for example "Muse") and paste in:
   - **Proxy URL:** the address from the green box (it ends in `/v1/chat/completions`)
   - **API key:** the key from the green box
   - **Model:** `muse`
4. Leave **Thinking** off and the **custom prompt** empty: Muse adds its own roleplay
   instructions.
5. Save it. Janitor AI has **two Save buttons**, so do this in order:
   1. Scroll down **inside the config box** and click its own **Save** button. Until you do,
      Janitor AI shows "Save or cancel proxy config first" and keeps the old settings.
   2. Make sure **Muse** is the active configuration.
   3. Click **Save** at the bottom, then refresh the page.
6. In **Generation Settings**: Temperature and Context size: **the numbers shown in the green
   box** (each model has its own best temperature, for example 0.75 for Cydonia 24B), and Max
   new tokens **0** (the model decides how long each reply should be).

Say hi to your character. 🎭

**The Proxy URL changes every time you start Muse**, so each time, paste the new one into your
Muse config and do step 5 again. The API key stays the same. To check that a link works, open
it in your browser: it should say "Muse is running". Want a link that never changes? See
[Permanent link](#permanent-link-optional).

---

## Make it know your show: lorebooks

A lorebook is a list of canon facts (characters, places, relationships, events), each with a
few keywords. When a keyword comes up in the chat, Muse slips that fact to the model as a
"canon note" right when it matters, so names, history and relationships come out right.

**Make one from a fan wiki in two minutes:**

1. Double-click **`IMPORT_WIKI.bat`**.
2. Paste the address of the show's wiki, for example `https://strangerthings.fandom.com`.
3. Choose what to import: a category such as `Main characters`, or a list of page names.

Muse reads the pages through the wiki's official API and writes a lorebook to
`lorebooks/<wiki name>.json`. It works with Fandom, wiki.gg, Wikipedia and other MediaWiki
sites. Muse picks up new or changed lorebooks by itself, without a restart.

**Included:** *Avatar: The Last Airbender* (focused on Book One: the main cast, the Moon and
Ocean spirits, the Siege of the North, how bending works, and who shows up when) and a small
Sherlock Holmes example.

**Already have a lorebook?** SillyTavern World Info, chub.ai character books and NovelAI
lorebooks work too: drop the `.json` file into the `lorebooks` folder.

**When is a lorebook used?** Automatically, as soon as the character card or the recent chat
mentions two different things from it (say "Hawkins" and "Eleven"), so your Stranger Things
lorebook stays quiet in a Naruto chat. You can also give it `"activation_keys"`, or make it
`"always_active": true`. `lorebooks/example-sherlock-holmes.json` shows the format if you
want to write one by hand.

---

## Make it yours

These files are plain text. Open them with Notepad; changes apply from the next message.

| File | What it does |
|---|---|
| `prompts/director.md` | Muse's roleplay instructions: how characters think, feel and talk. |
| `prompts/planner.md` | The private plan the model makes before each reply: what just happened, who is there, whose moment it is, the beats, the ending. |
| `prompts/reminder.md` | A short reminder sent with every message, to keep long chats on track. |
| `prompts/banned_phrases.txt` | Clichés the model may never write ("a shiver ran down her spine"...). Add your own pet peeves. |
| `settings.json` | Everything else: the longest a reply may get, samplers, lorebook budget, saving chats for training. Restart Muse after changing it. |

**Replies too short or too long for your taste?** The section "Give every moment the size it
deserves" in `prompts/director.md` decides that: change the paragraph counts there. Muse never
lets a small "Max new tokens" in Janitor AI cut a big scene short; if a reply ever runs into
Muse's own limit (900 tokens, about 650 words), the Muse window tells you how to raise it.

**Replies too slow?** The private plan costs a little time before each reply (on a slow PC,
roughly half a minute to a minute). For faster replies, set `"plan_scenes": false` in
`settings.json`. The replies get a bit less careful.

**Curious what the model plans?** Set `"show_plans": true` in `settings.json` and every plan
shows up in the Muse window (never in the chat): what just happened, when and where the reply
takes place, who is where, what is now impossible, whose moment it is, the beats and the ending.

**Time skips.** Start your narration with the jump, for example `*Two weeks later.*`,
`*The next morning, ...*` or `*A few days pass.*`, and the story starts over at that moment
instead of carrying on with the old scene. You can add where you are and who's there
(`*Two weeks later, in Ba Sing Se...*`); if you don't, the model picks what fits the story. The
Muse window says `Time skip noticed` when it spots one. Muse only looks at your narration, so a
character saying "see you two weeks later" doesn't count.

**XTC** (in `"sampler"`) is off by default. It makes wording less predictable, but on small and
mid-size models it also swaps names and facts (a character who isn't in the story yet, a
villain saying things they never would). With a 24B or bigger model you can try
`"xtc_probability": 0.1`.

Handy start options (add them after `START.bat` in a terminal, or after `./start.sh`):

| Option | What it does |
|---|---|
| `--choose-model` | Pick a different model. |
| `--model FILE_OR_LINK` | Use a `.gguf` model you already have, or a download link to one. |
| `--new-key` | Make a new API key (the old one stops working). |
| `--no-tunnel` | No public link, only `http://127.0.0.1:5050` (for SillyTavern and other apps on this PC). |
| `--backend-url URL` | Use LM Studio, Ollama or another server you already run, instead of KoboldCpp. |
| `--check` | Show what Muse would do, without downloading or starting anything. |

## Train it on your taste (optional)

Once you've roleplayed a while, Muse can learn from your chats: the replies you kept, the
ones you swiped away, and the ones you edited. The guide is in
[`training/README.md`](training/README.md). It needs an NVIDIA graphics card and some
patience, and it teaches style and taste. (For facts, use lorebooks.)

---

## Permanent link (optional)

The free quick link changes every start. For a fixed address you need a free Cloudflare
account and a domain name that uses Cloudflare.

1. In the Cloudflare dashboard, go to **Zero Trust** > **Networks** > **Tunnels** >
   **Create a tunnel** > **Cloudflared**, and give it a name.
2. Cloudflare shows an install command with a long **token** after `--token`. Copy only that
   token (you don't need to install anything).
3. Add a **public hostname**, for example `rp.yourdomain.com`, with service type **HTTP**
   and URL **`localhost:5050`**.
4. In `settings.json`, under `"server"`, fill in:
   ```json
   "cloudflare_tunnel_token": "the token you copied",
   "public_url": "https://rp.yourdomain.com"
   ```
5. Restart Muse. Your Proxy URL is now always `https://rp.yourdomain.com/v1/chat/completions`.

Keep the token private: it controls your tunnel.

---

## Troubleshooting

- **"Muse needs Python"**: install Python from python.org and tick "Add python.exe to
  PATH", then double-click `START.bat` again.
- **Replies are slow**: the model may be too big for your graphics card, so part of it runs
  on the processor. The Muse window shows how long each reply took. Close games and other
  heavy programs, or run `START.bat --choose-model` and pick a smaller model.
- **Janitor AI says "A network error occurred, you may be rate limited or having connection
  issues"**: this isn't a real rate limit (Muse has no limits). It means a message didn't
  make it to Muse and back. Send a message and watch the Muse window:
  - **Nothing shows up**: the message never reached Muse. Open the Proxy URL in your
    browser. If it says "Muse is running", the link works and Janitor AI is still using an
    older one: paste the new link into your Muse config and do all of step 5 of
    [Connect Janitor AI](#connect-janitor-ai) (both Save buttons, then refresh). If the page
    doesn't load, is the Muse window still open? Ad blockers, VPNs and DNS filters sometimes
    block `trycloudflare.com` links, so try without them.
  - **"Message received from Janitor AI" shows up, then the error**: the reply took too long
    for the connection. Since version 1.1 (the first line of the Muse window shows the
    version), Muse keeps the line open while the model writes, so update if yours is older.
    If replies take minutes, a smaller model will feel much snappier: run
    `START.bat --choose-model`.
- **"Wrong or missing API key"**: copy the key again from `YOUR_JANITOR_SETTINGS.txt`.
- **KoboldCpp stops right away with "illegal instruction"**: your processor is older. In
  `settings.json`, set `"old_cpu": true` under `"backend"`.
- **Your antivirus removes `koboldcpp.exe` or `cloudflared.exe`**: both are open-source
  programs that Muse downloads from their official GitHub pages, and both are known false
  alarms. Allow the `bin` folder inside the Muse folder.
- **Something else**: the logs are in the `logs` folder (`koboldcpp.log`,
  `cloudflared.log`). The Muse window usually tells you what went wrong and what to try.

## Privacy

- The model runs on **your** PC. No AI company reads your roleplays. Janitor AI still sees
  your chats (it's their website), and messages travel encrypted (https) through Cloudflare's
  tunnel to your PC.
- The **API key** keeps strangers from using your PC through the link. Don't share it; if it
  ever leaks, start Muse with `--new-key`.
- Muse saves chats **only** if you switch on `save_chats_for_training` in `settings.json`,
  and then only on your PC, in `data/chats`.
- `settings.json` (with your key), your chats and the downloads are never uploaded to
  GitHub: `.gitignore` excludes them.

## How it works

```
Janitor AI --https--> Cloudflare tunnel --> Muse on your PC (127.0.0.1:5050) --> KoboldCpp --> the model
                                            checks the API key,
                                            adds the director, canon notes, reminder
                                            (and a note when you skip ahead in time),
                                            lets the model plan the scene privately,
                                            sets the samplers and phrase bans,
                                            streams the reply back (and keeps the
                                            connection alive while the model thinks)
```

| Folder | What's inside |
|---|---|
| `engine/` | The roleplay engine: an OpenAI-compatible server that Janitor AI talks to. |
| `launcher/` | Hardware detection, the model list, downloads, KoboldCpp and the tunnel. |
| `prompts/` | The director prompt, the planner, the reminder and the banned phrases. |
| `lorebooks/` | Your lorebooks. |
| `tools/import_wiki.py` | The fan-wiki to lorebook importer. |
| `training/` | The optional fine-tuning kit (QLoRA, then export for KoboldCpp). |
| `tests/` | Tests, including a real KoboldCpp run: `python -m pytest tests`. |

## Credits

- [KoboldCpp](https://github.com/LostRuins/koboldcpp) by LostRuins runs the models (AGPL-3.0).
- [cloudflared](https://github.com/cloudflare/cloudflared) by Cloudflare makes the link (Apache-2.0).
- The models are fine-tunes by [Sao10K](https://huggingface.co/Sao10K/L3-8B-Stheno-v3.2) and
  [TheDrummer](https://huggingface.co/TheDrummer), in GGUF files by
  [bartowski](https://huggingface.co/bartowski), built on Llama 3, Mistral Nemo, Mistral Small
  and Gemma 4. Each model has its own license, shown on its Hugging Face page.
- Fan-wiki text is usually CC BY-SA: fine for your own roleplay. Credit the wiki if you ever
  share a lorebook made from it.
