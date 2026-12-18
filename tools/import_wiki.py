#!/usr/bin/env python3
"""Turn fan-wiki pages into a Muse lorebook, so the model knows a show's canon.

Works with Fandom wikis and any other MediaWiki site (Wikipedia, wiki.gg, ...) through their
official API. For each page it keeps the introduction, the infobox facts (age, status,
family, ...), personality, relationships, background, appearance and abilities, trimmed to a
few hundred words. Page titles, nicknames and redirects become the entry's keywords.

Easiest: double-click IMPORT_WIKI.bat (Windows) or run this file with no arguments, and
answer the questions. Or, from a terminal:

  python tools/import_wiki.py https://strangerthings.fandom.com --category "Main characters"
  python tools/import_wiki.py https://strangerthings.fandom.com --pages "Eleven" "Jim Hopper" "Hawkins"
  python tools/import_wiki.py https://strangerthings.fandom.com/wiki/Eleven

The result lands in lorebooks/<wiki name>.json; running it again adds to that file. Muse
notices the change by itself, no restart needed. Fan-wiki text is usually licensed CC BY-SA:
fine for your own roleplay; credit the wiki if you ever share the file.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
USER_AGENT = "MuseLoreImporter/1.0 (personal roleplay lorebook builder)"

# Links to pictures, categories, templates and other languages carry no story text.
DROP_LINK = re.compile(r"^\s*:?\s*(file|image|media|category|template|[a-z]{2,3}(-[a-z]+)?)\s*:", re.I)
LINK = re.compile(r"\[\[([^\[\]]*)\]\]")
SECTION_RE = re.compile(r"^(={2,6})\s*(.+?)\s*\1\s*$", re.M)

# (heading pattern, label in the entry, max characters), in order of importance for roleplay.
WANTED_SECTIONS = [
    (re.compile(r"^personality", re.I), "Personality", 350),
    (re.compile(r"^relationships?\b", re.I), "Relationships", 250),
    (re.compile(r"^(background|biography|history|backstory|early life|story)\b", re.I), "Background", 350),
    (re.compile(r"^(plot|synopsis|summary)\b", re.I), "Plot", 350),
    (re.compile(r"^(physical )?appearance|^description\b", re.I), "Appearance", 200),
    (re.compile(r"^(powers|abilities|skills)", re.I), "Abilities", 200),
]
GROUP_HEADINGS = {"family", "friends", "friendships", "allies", "enemies", "romance", "romantic",
                  "love interests", "rivals", "relatives", "others", "other", "antagonists",
                  "acquaintances", "colleagues", "minor", "main", "season 1", "season 2"}
ALIAS_PARAMS = ["alias", "aliases", "alias(es)", "nickname", "nicknames", "nickname(s)", "other names",
                "also known as", "aka", "othernames", "alternate names", "alt names", "nick"]
FACT_PARAMS = ["age", "species", "race", "status", "occupation", "job", "family", "relatives", "affiliation",
               "residence", "home", "nationality", "title", "titles", "rank", "spouse", "partner", "born",
               "birthday", "gender"]
PERSON_PARAMS = {"age", "born", "birthday", "status", "gender", "species", "occupation", "family", "relatives"}
# Too common to be keywords on their own.
GENERIC = {
    "will", "may", "mark", "rose", "grace", "hope", "faith", "joy", "bill", "frank", "jack", "max", "sky",
    "summer", "winter", "april", "june", "august", "dawn", "art", "ray", "guy", "rob", "pat", "don", "sue",
    "gene", "amber", "ruby", "crystal", "lily", "ivy", "holly", "violet", "angel", "king", "queen", "prince",
    "princess", "lord", "lady", "sir", "doctor", "the", "and", "von", "van", "der", "del", "de", "la", "le",
    "jr", "sr", "mr", "mrs", "miss", "ms", "dr", "chase", "hunter", "major", "general", "captain", "young",
    "old", "big", "little", "red", "black", "white", "brown", "green", "gray", "grey", "stone", "wolf",
    "mom", "mother", "dad", "father", "kid", "boss", "chief", "doc", "sweetheart", "honey", "babe", "baby",
    "buddy", "pal", "dude", "girl", "boy", "man", "woman", "madam", "brother", "sister", "son", "daughter",
    "uncle", "aunt", "grandma", "grandpa", "commander", "master", "teacher", "professor", "nurse",
    "sheriff", "officer", "detective", "agent", "freak", "monster", "hero", "friend",
}


# ----------------------------------------------------------------------------- wikitext


def _strip_nested(text: str, open_tok: str, close_tok: str) -> str:
    """Remove everything between open_tok and its matching close_tok (nesting-aware)."""
    out, depth, i = [], 0, 0
    while i < len(text):
        if text.startswith(open_tok, i):
            depth += 1
            i += len(open_tok)
        elif depth and text.startswith(close_tok, i):
            depth -= 1
            i += len(close_tok)
        else:
            if depth == 0:
                out.append(text[i])
            i += 1
    return "".join(out)


def _split_top_level(text: str, sep: str = "|") -> list[str]:
    """Split on sep, ignoring separators inside {{...}} and [[...]]."""
    parts, buf, depth, i = [], [], 0, 0
    while i < len(text):
        two = text[i:i + 2]
        if two in ("{{", "[["):
            depth += 1
            buf.append(two)
            i += 2
            continue
        if two in ("}}", "]]") and depth:
            depth -= 1
            buf.append(two)
            i += 2
            continue
        if text[i] == sep and depth == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(text[i])
        i += 1
    parts.append("".join(buf))
    return parts


def _link_text(inner: str) -> str:
    target, bar, label = inner.partition("|")
    if DROP_LINK.match(target):
        return ""
    if label.strip():
        return label
    target = target.strip().lstrip(":")
    if ":" in target:  # interwiki such as [[w:c:otherwiki:Page]]
        target = target.rsplit(":", 1)[-1]
    if bar:  # "pipe trick": [[Page (disambiguation)|]] shows "Page"
        target = re.sub(r"\s*\(.*?\)\s*$", "", target)
    return target.split("#")[0] or target.lstrip("#")


def replace_links(text: str) -> str:
    for _ in range(10):  # innermost first, so links inside [[File:...]] captions are handled
        new = LINK.sub(lambda m: _link_text(m.group(1)), text)
        if new == text:
            break
        text = new
    text = re.sub(r"\[(?:https?:)?//[^\s\]]+\s+([^\]]+)\]", r"\1", text)
    return re.sub(r"\[(?:https?:)?//[^\]]*\]", "", text)


def clean_wikitext(text: str) -> str:
    """Wikitext -> plain text. List items come out as lines starting with "- "."""
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"<references\b[^>]*/>|<references\b[^>]*>.*?</references>", "", text, flags=re.I | re.S)
    text = re.sub(r"<ref\b[^>]*/>", "", text, flags=re.I)
    text = re.sub(r"<ref\b[^>]*>.*?</ref>", "", text, flags=re.I | re.S)
    text = re.sub(r"<(gallery|tabber|tabview|imagemap|math|timeline|syntaxhighlight|score)\b[^>]*>.*?</\1>",
                  "", text, flags=re.I | re.S)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    text = _strip_nested(text, "{|", "|}")  # tables
    text = _strip_nested(text, "{{", "}}")  # templates
    text = replace_links(text)
    text = re.sub(r"</?[a-zA-Z][^>]*>", "", text)  # other HTML tags: keep their text
    text = re.sub(r"__[A-Z]+__", "", text)
    text = re.sub(r"'{2,}", "", text)  # bold / italic
    text = html.unescape(text).replace("\u00a0", " ")
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line[0] in "|!" or line.startswith("----") or re.fullmatch(r"=+.*=+", line):
            continue
        if line[0] in "*#":
            line = "- " + line.lstrip("*#:; ").strip()
        elif line[0] in ":;":
            line = line.lstrip(":; ").strip()
        line = re.sub(r"\(\s*[,;]?\s*\)", "", line)  # "( )" left behind by removed templates
        line = re.sub(r"\s{2,}", " ", line)
        line = re.sub(r" +([,.;:!?])", r"\1", line).strip()
        if line and line != "-":
            lines.append(line)
    return "\n".join(lines)


def to_prose(text: str) -> str:
    """Cleaned text -> one paragraph; list items become "a; b; c."."""
    parts: list[str] = []
    items: list[str] = []

    def flush() -> None:
        if items:
            parts.append("; ".join(items) + ".")
            items.clear()

    for line in text.splitlines():
        if line.startswith("- "):
            item = line[2:].strip().rstrip(".;,")
            if item:
                items.append(item)
        else:
            flush()
            parts.append(line.strip())
    flush()
    return " ".join(p for p in parts if p)


def shorten(text: str, limit: int) -> str:
    """Cut at a sentence end before `limit` characters."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[:limit]
    end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "), cut.rfind('." '), cut.rfind("; "))
    if end > limit * 0.35:
        return cut[: end + 1].rstrip(";") + ("" if cut[end] in ".!?\"" else ".")
    space = cut.rfind(" ")
    return (cut[:space] if space > 0 else cut).rstrip(",;:") + "..."


def split_sections(wikitext: str) -> tuple[str, list[tuple[int, str, str]]]:
    """(intro, [(level, heading, body), ...])."""
    matches = list(SECTION_RE.finditer(wikitext))
    intro = wikitext[: matches[0].start()] if matches else wikitext
    sections = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(wikitext)
        heading = clean_wikitext(m.group(2)).replace("\n", " ")
        sections.append((len(m.group(1)), heading, wikitext[m.end():end]))
    return intro, sections


def top_level_templates(text: str) -> list[str]:
    found, depth, start, i = [], 0, 0, 0
    while i < len(text):
        if text.startswith("{{", i):
            if depth == 0:
                start = i
            depth += 1
            i += 2
        elif text.startswith("}}", i) and depth:
            depth -= 1
            i += 2
            if depth == 0:
                found.append(text[start + 2: i - 2])
        else:
            i += 1
    return found


def _param_value(raw: str) -> str:
    raw = raw.strip()
    single = re.fullmatch(r"\{\{[^{}|]+\|([^{}|=]+)\}\}", raw)  # {{Status|Alive}} -> Alive
    if single:
        raw = single.group(1)
    raw = re.sub(r"<br\s*/?>", "\n", raw, flags=re.I)
    lines = [re.sub(r"^- ", "", line) for line in clean_wikitext(raw).splitlines()]
    return ", ".join(line.strip(" ,") for line in lines if line.strip(" ,"))


def parse_infobox(intro: str) -> dict[str, str]:
    """The character/infobox template's parameters, cleaned. {} when there is none."""
    known = set(FACT_PARAMS) | set(ALIAS_PARAMS) | {"name", "image", "first", "last", "portrayed", "voiced"}
    best: dict[str, str] = {}
    best_score = 0
    for template in top_level_templates(intro):
        parts = _split_top_level(template)
        name = parts[0].strip().lower()
        if not any(word in name for word in ("infobox", "character", "box", "person", "bio", "char")):
            continue
        params = {}
        for part in parts[1:]:
            key, eq, value = part.partition("=")
            if not eq:
                continue
            key = key.strip().lower().replace("_", " ")
            value = _param_value(value)
            if value and len(value) < 400:
                params[key] = value
        score = sum(1 for k in params if k in known) + (2 if "infobox" in name else 0)
        if params and score > best_score:
            best, best_score = params, score
    return best


# ----------------------------------------------------------------------------- building entries


def _usable_key(key: str) -> str:
    key = re.sub(r"\s*\(.*?\)\s*", " ", key).strip(" \"'-.,;:")
    key = " ".join(key.split())
    if not 3 <= len(key) <= 40 or not (key[0].isupper() or key[0].isdigit()):
        return ""
    low = key.lower()
    if low in GENERIC or (low.startswith("the ") and low[4:] in GENERIC):
        return ""
    return key


def name_parts(title: str) -> list[str]:
    """First and last name of a person-like title ("Jim Hopper" -> Jim, Hopper)."""
    words = [w.strip(".,'\"") for w in re.sub(r"\(.*?\)", "", title).split()]
    if not 2 <= len(words) <= 3:
        return []
    return [w for w in (words[0], words[-1]) if len(w) >= 3 and w[0].isupper() and w.lower() not in GENERIC]


def summarize_sections(sections: list[tuple[int, str, str]]) -> list[str]:
    parts = []
    for pattern, label, limit in WANTED_SECTIONS:
        for index, (level, heading, body) in enumerate(sections):
            if not pattern.search(heading):
                continue
            subs = []
            for sub_level, sub_heading, _ in sections[index + 1:]:
                if sub_level <= level:
                    break
                subs.append(sub_heading)
            if label == "Relationships":
                names = [h for h in subs if h.lower() not in GROUP_HEADINGS]
                if names:
                    parts.append(f"Relationships: {', '.join(names[:10])}.")
                    break
            text = to_prose(clean_wikitext(body))
            if not text and subs:  # e.g. "Biography" holds only "Early life", "Season 1", ...
                text = to_prose(clean_wikitext(sections[index + 1][2]))
            if text:
                parts.append(f"{label}: {shorten(text, limit)}")
            break
    return parts


def make_entry(title: str, wikitext: str, redirects: list[str], max_chars: int = 1400) -> dict | None:
    """One lorebook entry from a wiki page, or None if the page has too little text."""
    intro_raw, sections = split_sections(wikitext)
    infobox = parse_infobox(intro_raw)

    parts = []
    intro = shorten(to_prose(clean_wikitext(intro_raw)), 480)
    if intro:
        parts.append(intro)
    facts = []
    for key in FACT_PARAMS:
        if key in infobox and len(facts) < 6:
            facts.append(f"{key.capitalize()}: {shorten(infobox[key], 100).rstrip('.')}")
    if facts:
        parts.append("Facts: " + "; ".join(facts) + ".")
    parts += summarize_sections(sections)

    content = ""
    for part in parts:  # whole parts while they fit, then a shortened last one
        room = max_chars - len(content) - 1
        if len(part) <= room:
            content = f"{content} {part}".strip()
        elif room > 150:
            content = f"{content} {shorten(part, room)}".strip()
            break
        else:
            break
    if len(content) < 60:
        return None

    keys = [title]
    base_title = re.sub(r"\s*\(.*?\)\s*", " ", title).strip()
    if base_title and base_title != title:
        keys.append(base_title)
    for param in ALIAS_PARAMS:
        for alias in re.split(r"[,;/\n]| or ", infobox.get(param, "")):
            keys.append(_usable_key(alias))
    keys += [_usable_key(r) for r in redirects if not re.search(r"[/:]", r)]
    unique, seen = [], set()
    for key in keys:
        if key and key.lower() not in seen:
            seen.add(key.lower())
            unique.append(key)

    entry = {"name": title, "keys": unique, "content": content}
    if PERSON_PARAMS & set(infobox):
        entry["_name_parts"] = name_parts(base_title or title)
    return entry


def add_name_keys(new_entries: list[dict], other_entries: list[dict]) -> None:
    """First/last names become weak keys, but only when no other entry shares them."""
    count: Counter[str] = Counter()
    for entry in other_entries + new_entries:
        words = {k.lower() for k in entry.get("keys", [])} | {k.lower() for k in entry.get("weak_keys", [])}
        words |= {p.lower() for p in entry.get("_name_parts", []) + name_parts(str(entry.get("name", "")))}
        count.update(words)
    for entry in new_entries:
        own = {k.lower() for k in entry["keys"]}
        weak = [p for p in entry.pop("_name_parts", []) if count[p.lower()] == 1 and p.lower() not in own]
        if weak:
            entry["weak_keys"] = weak


# ----------------------------------------------------------------------------- the wiki API


class WikiError(Exception):
    pass


class Wiki:
    def __init__(self, url: str, delay: float = 0.3):
        self.delay = delay
        self.page_from_url = None
        url = url.strip()
        if "://" not in url:
            url = "https://" + url
        if "/wiki/" in url:
            url, _, page = url.partition("/wiki/")
            page = urllib.parse.unquote(page.split("?")[0].split("#")[0]).replace("_", " ").strip()
            self.page_from_url = page or None
        elif "/index.php" in url:
            query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
            if query.get("title"):
                self.page_from_url = query["title"][0].replace("_", " ")
            url = url.split("/index.php")[0]
        url = url.split("?")[0].rstrip("/")
        if url.endswith("/wiki"):
            url = url[: -len("/wiki")]
        self.base = url
        self.api = ""
        self.sitename = ""

    def _get(self, api: str, params: dict) -> dict:
        query = urllib.parse.urlencode({**params, "format": "json", "formatversion": "2"})
        request = urllib.request.Request(
            f"{api}?{query}", headers={"User-Agent": USER_AGENT, "Accept": "application/json"}
        )
        last_error: object = None
        for attempt in range(3):
            if attempt:
                time.sleep(2 * attempt)
            try:
                with urllib.request.urlopen(request, timeout=30) as resp:
                    raw = resp.read()
            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code in (400, 401, 403, 404, 410):
                    break
                continue
            except OSError as exc:  # URLError, timeouts, resets
                last_error = getattr(exc, "reason", exc)
                continue
            if self.delay:
                time.sleep(self.delay)  # be polite to the wiki
            try:
                data = json.loads(raw.decode("utf-8", errors="replace"))
            except ValueError:
                raise WikiError(
                    f"{api} answered with a web page instead of data. It may not be a MediaWiki "
                    "site, or it blocks automated tools."
                ) from None
            if not isinstance(data, dict):
                raise WikiError(f"{api} sent something unexpected.")
            error = data.get("error")
            if isinstance(error, dict) and error.get("code") not in ("missingtitle", "invalidtitle"):
                raise WikiError(f"The wiki said: {error.get('info') or error.get('code')}")
            return data
        raise WikiError(f"Could not reach {api}: {last_error}")

    def connect(self) -> None:
        if self.base.endswith("api.php"):
            candidates = [self.base]
        else:
            candidates = [self.base + "/api.php", self.base + "/w/api.php"]
        problem = None
        for api in candidates:
            try:
                data = self._get(api, {"action": "query", "meta": "siteinfo"})
            except WikiError as exc:
                problem = exc
                continue
            general = data.get("query", {}).get("general", {})
            if general:
                self.api = api
                self.sitename = general.get("sitename", "")
                return
        raise WikiError(f"{self.base} doesn't look like a wiki I can read ({problem}).")

    def category_members(self, category: str, limit: int) -> list[str]:
        if not category.lower().startswith("category:"):
            category = "Category:" + category
        titles: list[str] = []
        cont: dict = {}
        for _ in range(100):
            data = self._get(self.api, {"action": "query", "list": "categorymembers", "cmtitle": category,
                                        "cmnamespace": "0", "cmlimit": str(min(500, limit)), **cont})
            titles += [m["title"] for m in data.get("query", {}).get("categorymembers", [])]
            cont = data.get("continue") or {}
            if not cont or len(titles) >= limit:
                break
        return titles[:limit]

    def page(self, title: str) -> tuple[str, str] | None:
        """(real title, wikitext), following redirects; None if the page doesn't exist."""
        data = self._get(self.api, {"action": "parse", "page": title, "prop": "wikitext", "redirects": "1"})
        parsed = data.get("parse")
        if not parsed:
            return None
        wikitext = parsed.get("wikitext", "")
        if isinstance(wikitext, dict):  # older wikis answer in the version-1 shape
            wikitext = wikitext.get("*", "")
        return parsed.get("title", title), wikitext

    def redirects(self, titles: list[str]) -> dict[str, list[str]]:
        """Other names that redirect to each page (nicknames, spellings)."""
        found: dict[str, list[str]] = {t: [] for t in titles}
        for i in range(0, len(titles), 50):
            cont: dict = {}
            for _ in range(20):
                data = self._get(self.api, {"action": "query", "prop": "redirects",
                                            "titles": "|".join(titles[i:i + 50]),
                                            "rdlimit": "max", "rdnamespace": "0", **cont})
                pages = data.get("query", {}).get("pages", [])
                if isinstance(pages, dict):
                    pages = list(pages.values())
                for page in pages:
                    found.setdefault(page.get("title", ""), []).extend(
                        r["title"] for r in page.get("redirects", [])
                    )
                cont = data.get("continue") or {}
                if not cont:
                    break
        return found


# ----------------------------------------------------------------------------- main


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "lorebook"


def run(args: argparse.Namespace, out=print) -> Path:
    wiki = Wiki(args.wiki, delay=args.delay)
    out(f"Connecting to {wiki.base} ...")
    wiki.connect()
    book_name = args.name or re.sub(r"\s+wiki$", "", wiki.sitename, flags=re.I).strip() or "Imported lore"

    titles: list[str] = []
    categories = list(args.category or [])
    if wiki.page_from_url:
        if wiki.page_from_url.lower().startswith("category:"):
            categories.append(wiki.page_from_url)
        else:
            titles.append(wiki.page_from_url)
    titles += args.pages or []
    for category in categories:
        found = wiki.category_members(category, args.limit)
        out(f"Category '{category}': {len(found)} pages.")
        titles += found
    titles = list(dict.fromkeys(t.strip() for t in titles if t.strip()))
    if not titles:
        raise WikiError('tell me what to import: --pages "Name" ... or --category "Characters".')

    pages: dict[str, str] = {}
    for number, title in enumerate(titles, 1):
        result = wiki.page(title)
        if not result:
            out(f"  [{number}/{len(titles)}] {title}: page not found, skipped")
            continue
        real_title, wikitext = result
        pages.setdefault(real_title, wikitext)
        out(f"  [{number}/{len(titles)}] {real_title}")
    redirect_map = wiki.redirects(list(pages)) if pages else {}

    new_entries = []
    for title, wikitext in pages.items():
        entry = make_entry(title, wikitext, redirect_map.get(title, []), args.max_chars)
        if entry:
            new_entries.append(entry)
        else:
            out(f"  - {title}: not enough text, skipped")

    out_path = Path(args.out) if args.out else ROOT / "lorebooks" / f"{slugify(book_name)}.json"
    book = {"name": book_name,
            "about": f"Imported from {wiki.base} with tools/import_wiki.py. "
                     "Wiki text is usually licensed CC BY-SA.",
            "entries": []}
    if out_path.exists():
        try:
            book = json.loads(out_path.read_text(encoding="utf-8-sig"))
        except ValueError:
            raise WikiError(f"{out_path} exists but isn't valid JSON; choose another file with --out.") from None
        if not isinstance(book, dict) or not isinstance(book.get("entries"), list):
            raise WikiError(f"{out_path} isn't a Muse lorebook; choose another file with --out.")
    if args.always_active:
        book["always_active"] = True

    new_names = {e["name"] for e in new_entries}
    kept = [e for e in book["entries"] if isinstance(e, dict) and e.get("name") not in new_names]
    add_name_keys(new_entries, kept)
    for entry in new_entries:
        out(f"  + {entry['name']}  (keywords: {', '.join(entry['keys'] + entry.get('weak_keys', []))})")
    book["entries"] = kept + new_entries
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(book, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    out(f"\nSaved {len(new_entries)} entries to {out_path} ({len(book['entries'])} in this lorebook).")
    out("Muse picks the change up by itself; no restart needed.")
    return out_path


def ask_questions() -> list[str]:
    print("Make a lorebook from a fan wiki, so Muse knows your show.\n")
    wiki = input("1. Paste the wiki's address (e.g. https://strangerthings.fandom.com): ").strip()
    if not wiki:
        return []
    argv = [wiki]
    print("\n2. Which pages? Wikis group pages in categories, listed at the bottom of a page")
    print("   (e.g. Characters, Main characters, Locations).")
    category = input("   Category to import (or press Enter to skip): ").strip()
    if category:
        argv += ["--category", category]
    pages = input("3. Any other pages? Page names separated by commas (or press Enter): ").strip()
    if pages:
        argv += ["--pages"] + [p.strip() for p in pages.split(",") if p.strip()]
    print()
    return argv


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        try:
            argv = ask_questions()
        except (EOFError, KeyboardInterrupt):
            return 1
        if not argv:
            return 1
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("wiki", help="the wiki's address, e.g. https://strangerthings.fandom.com (or a page link)")
    p.add_argument("--pages", nargs="+", help="page titles to import")
    p.add_argument("--category", action="append", help='a wiki category to import, e.g. "Characters" (repeatable)')
    p.add_argument("--limit", type=int, default=40, help="max pages per category (default 40)")
    p.add_argument("--name", help="name for the lorebook (default: the wiki's name)")
    p.add_argument("--out", help="output file (default: lorebooks/<name>.json)")
    p.add_argument("--max-chars", type=int, default=1400, help="max length of each entry (default 1400)")
    p.add_argument("--always-active", action="store_true",
                   help="use this lorebook in every chat (default: only when the chat is about this show)")
    p.add_argument("--delay", type=float, default=0.3, help="seconds between requests, to be polite")
    args = p.parse_args(argv)
    try:
        run(args)
    except WikiError as exc:
        print(f"\nCould not import: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
