"""Tests for tools/import_wiki.py, against a fake MediaWiki API on localhost."""

from __future__ import annotations

import json
import sys
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import import_wiki as iw  # noqa: E402
from engine.lorebook import LoreLibrary  # noqa: E402

MARA = """{{Mbox|text=This article contains spoilers.}}
{{Infobox character
|image = Mara.png
|name = Mara Quill
|alias = The Lamplighter<br>Mars<br>mom<br>[[Captain]] Quill<br>El
|age = {{Age|1990|2|2024}}
|status = {{Status|Alive}}
|species = Human
|occupation = Lamplighter of [[Vell]]
|family = [[Osric Quill]] (father)<br>[[Tamsin Quill]] (sister)
|affiliation = *[[Lantern Guild]]
*[[Night Watch]] (formerly)
}}
{{Quote|The dark is only the light, resting.|Mara Quill}}
'''Mara Quill''', known as '''The Lamplighter''', is the main [[Protagonist|protagonist]] of ''[[Lanterns of Vell]]''.<ref>{{Cite web|url=http://example.com|title=Interview}}</ref> She keeps the [[Great Lantern]] burning, a duty she took over from [[w:c:otherwiki:Osric Quill|her father]] and the [[Night Watch (organization)|]].[[File:Mara.png|thumb|Mara in [[Episode 1|the pilot]]]]

== Personality ==
Mara is '''stubborn''', dry-humoured and fiercely protective of [[Tamsin Quill|her sister]].<ref name="a"/> She hides fear behind jokes.
<!-- editors: keep this short -->

== Relationships ==
=== Family ===
==== [[Osric Quill]] ====
Her father taught her the trade.
==== Tamsin Quill ====
Her younger sister.
=== [[Captain Ilse Brandt|Ilse Brandt]] ===
Her rival.

== Biography ==
=== Early life ===
Mara was born in the [[Low Quarter]] during the Long Night.
{| class="wikitable"
|-
| Year || Event
|}

== Powers and abilities ==
* '''Flamecraft''': She can shape lantern-fire.
* '''Night sight''': She sees in near-total darkness.

== Trivia ==
* Mara was originally called Maren.

[[Category:Characters]]
[[de:Mara Quill]]
"""

TAMSIN = """{{Infobox character|name=Tamsin Quill|age=17|status=Alive}}
'''Tamsin Quill''' is [[Mara Quill]]'s younger sister, a gifted clockmaker's apprentice in [[Vell]].
== Personality ==
Curious, reckless and endlessly cheerful.
"""

OSRIC = """{{Infobox character|name=Osric Quill|status=Deceased|occupation=Lamplighter (retired)}}
'''Osric Quill''' was the old lamplighter of [[Vell]] and the father of Mara and Tamsin. He vanished during the Long Night.
"""

VELL = """{{Infobox location|name=Vell|type=City}}
'''Vell''' is a fog-bound harbour city where the sun has not risen in nine years. Its streets are lit only by the lanterns of the Lantern Guild.
"""

PAGES = {"Mara Quill": MARA, "Tamsin Quill": TAMSIN, "Osric Quill": OSRIC, "Vell": VELL,
         "Stub": "{{Stub}}\nA stub."}
REDIRECTS = {"The Lamplighter": "Mara Quill", "Tam": "Tamsin Quill"}
CATEGORY = ["Mara Quill", "Tamsin Quill", "Osric Quill"]


class FakeWiki:
    """Just enough of the MediaWiki API (formatversion=2) for the importer."""

    def __init__(self, api_path="/api.php", html_only=False):
        self.api_path = api_path
        self.html_only = html_only
        self.requests: list[dict] = []
        self.user_agents: set[str] = set()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                url = urllib.parse.urlparse(self.path)
                params = {k: v[0] for k, v in urllib.parse.parse_qs(url.query).items()}
                outer.requests.append({"path": url.path, **params})
                outer.user_agents.add(self.headers.get("User-Agent", ""))
                if outer.html_only:
                    return self._send(200, b"<html><body>Not a wiki</body></html>", "text/html")
                if url.path != outer.api_path:
                    return self._send(404, b"not found", "text/plain")
                body = outer.answer(params)
                self._send(200, json.dumps(body).encode(), "application/json")

            def _send(self, code, data, ctype):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"

    def answer(self, p: dict) -> dict:
        if p.get("action") == "query" and p.get("meta") == "siteinfo":
            return {"query": {"general": {"sitename": "Lanterns of Vell Wiki", "generator": "MediaWiki 1.39"}}}
        if p.get("action") == "query" and p.get("list") == "categorymembers":
            if p["cmtitle"] != "Category:Main characters":
                return {"query": {"categorymembers": []}}
            start = int(p.get("cmcontinue", 0))
            members = [{"ns": 0, "title": t} for t in CATEGORY[start:start + 2]]
            body = {"query": {"categorymembers": members}}
            if start + 2 < len(CATEGORY):
                body["continue"] = {"cmcontinue": str(start + 2), "continue": "-||"}
            return body
        if p.get("action") == "parse":
            title = REDIRECTS.get(p["page"], p["page"])
            if title not in PAGES:
                return {"error": {"code": "missingtitle", "info": "The page you specified doesn't exist."}}
            return {"parse": {"title": title, "pageid": 1, "wikitext": PAGES[title]}}
        if p.get("action") == "query" and p.get("prop") == "redirects":
            titles = p["titles"].split("|")
            redirects = {t: [{"ns": 0, "title": r} for r, target in REDIRECTS.items() if target == t] for t in titles}
            redirects.get("Mara Quill", []).append({"ns": 0, "title": "Mara Quill/Gallery"})
            # Answer in two parts, like a real wiki does when there are many redirects.
            first = "rdcontinue" not in p
            pages = []
            for i, t in enumerate(titles):
                part = redirects[t] if (i == 0) == first else []
                pages.append({"ns": 0, "title": t, **({"redirects": part} if part else {})})
            body = {"query": {"pages": pages}}
            if first and len(titles) > 1:
                body["continue"] = {"rdcontinue": "1|2", "continue": "||"}
            return body
        return {"error": {"code": "badvalue", "info": f"unexpected request {p}"}}

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def wiki():
    fake = FakeWiki()
    yield fake
    fake.close()


# ----------------------------------------------------------------------------- wikitext


def test_cleans_wikitext():
    clean = iw.clean_wikitext
    assert clean("'''Bold''' and ''italic''") == "Bold and italic"
    assert clean("A [[Page|label]] and [[Plain]] and [[Page (thing)|]].") == "A label and Plain and Page."
    assert clean("Hi.<ref>{{cite|x}}</ref> Bye.<ref name=a/>") == "Hi. Bye."
    assert clean("x [[File:a.png|thumb|A [[Link]] caption]] y") == "x y"
    assert clean("{{Quote|{{nested|deep}}|who}}Text") == "Text"
    assert clean("[[w:c:other:Page|shown]] [[es:Pagina]] [[Category:X]]") == "shown"
    assert clean("[http://example.com the site] [http://example.com]") == "the site"
    assert clean("a\n{|\n|cell\n|}\nb") == "a\nb"
    assert clean("* one\n* two\n# three") == "- one\n- two\n- three"
    assert clean("<!-- hidden -->Tom &amp; Jerry<br/>next") == "Tom & Jerry\nnext"
    assert clean("Born ({{date|1990}}) in Vell.") == "Born in Vell."


def test_prose_and_shorten():
    assert iw.to_prose("Intro.\n- a.\n- b\nOutro.") == "Intro. a; b. Outro."
    text = "First sentence here. Second sentence is a bit longer. Third one."
    assert iw.shorten(text, 45) == "First sentence here."
    assert iw.shorten("word " * 30, 50).endswith("...")
    assert iw.shorten("short", 50) == "short"


def test_reads_the_real_infobox_not_a_message_box():
    intro, _ = iw.split_sections(MARA)
    box = iw.parse_infobox(intro)
    assert box["status"] == "Alive"  # {{Status|Alive}} unwrapped
    assert "age" not in box  # {{Age|1990|2|2024}} can't be read as text, so it's left out
    assert box["family"] == "Osric Quill (father), Tamsin Quill (sister)"
    assert box["affiliation"] == "Lantern Guild, Night Watch (formerly)"
    assert "text" not in box


def test_makes_a_rich_entry():
    entry = iw.make_entry("Mara Quill", MARA, ["The Lamplighter", "Mara Quill/Gallery", "Marra"])
    content = entry["content"]
    assert content.startswith("Mara Quill, known as The Lamplighter, is the main protagonist of Lanterns of Vell.")
    assert "her father and the Night Watch." in content  # interwiki label + pipe trick
    assert "Facts: Species: Human; Status: Alive; Occupation: Lamplighter of Vell;" in content
    assert "Personality: Mara is stubborn, dry-humoured" in content
    assert "Relationships: Osric Quill, Tamsin Quill, Ilse Brandt." in content  # "Family" heading skipped
    assert "Background: Mara was born in the Low Quarter during the Long Night." in content
    assert "Abilities: Flamecraft: She can shape lantern-fire; Night sight:" in content
    for junk in ("{{", "}}", "[[", "]]", "<ref", "'''", "Trivia", "Maren", "Mara.png", "wikitable", "spoilers"):
        assert junk not in content
    # Nicknames and redirects become keys; "mom" (generic), "El" (too short) and subpages don't.
    assert entry["keys"] == ["Mara Quill", "The Lamplighter", "Mars", "Captain Quill", "Marra"]
    assert entry["_name_parts"] == ["Mara", "Quill"]


def test_long_pages_are_trimmed_and_tiny_pages_skipped():
    entry = iw.make_entry("Mara Quill", MARA, [], max_chars=300)
    assert len(entry["content"]) <= 300
    assert iw.make_entry("Stub", "{{Stub}}\nA stub.", []) is None


def test_first_and_last_names_become_weak_keys_only_when_unique():
    entries = [iw.make_entry(t, PAGES[t], []) for t in ("Mara Quill", "Tamsin Quill", "Osric Quill", "Vell")]
    iw.add_name_keys(entries, other_entries=[{"name": "Old", "keys": ["Osric"]}])
    by_name = {e["name"]: e for e in entries}
    assert by_name["Mara Quill"]["weak_keys"] == ["Mara"]
    assert by_name["Tamsin Quill"]["weak_keys"] == ["Tamsin"]
    assert "weak_keys" not in by_name["Osric Quill"]  # "Osric" is already another entry's key
    assert "weak_keys" not in by_name["Vell"]  # a place, not a person
    assert all("_name_parts" not in e for e in entries)


# ----------------------------------------------------------------------------- talking to a wiki


def test_imports_a_category_from_a_wiki(wiki, tmp_path):
    out = tmp_path / "lore" / "vell.json"
    code = iw.main([wiki.url, "--category", "Main characters", "--pages", "Vell", "Nobody",
                    "--out", str(out), "--delay", "0"])
    assert code == 0
    book = json.loads(out.read_text(encoding="utf-8"))
    assert book["name"] == "Lanterns of Vell"
    assert "CC BY-SA" in book["about"]
    names = [e["name"] for e in book["entries"]]
    assert names == ["Vell", "Mara Quill", "Tamsin Quill", "Osric Quill"]
    mara = book["entries"][1]
    assert "The Lamplighter" in mara["keys"] and mara["weak_keys"] == ["Mara"]
    assert book["entries"][2]["keys"] == ["Tamsin Quill", "Tam"]  # "Tam": a nickname from a redirect
    assert "Mara Quill/Gallery" not in mara["keys"]
    assert wiki.user_agents == {iw.USER_AGENT}
    # The category came in two pages, and so did the redirects.
    assert sum(1 for r in wiki.requests if r.get("list") == "categorymembers") == 2
    assert sum(1 for r in wiki.requests if r.get("prop") == "redirects") == 2

    # Running again adds to the same lorebook instead of duplicating entries.
    assert iw.main([wiki.url, "--pages", "The Lamplighter", "--out", str(out), "--delay", "0"]) == 0
    book = json.loads(out.read_text(encoding="utf-8"))
    assert sorted(e["name"] for e in book["entries"]) == sorted(names)
    mara = next(e for e in book["entries"] if e["name"] == "Mara Quill")
    assert mara["weak_keys"] == ["Mara"]  # "Quill" is still shared with Tamsin and Osric

    # Muse can use it: it stays off in unrelated chats (first names alone don't count)...
    library = LoreLibrary(out.parent, log=lambda *_: None)
    assert library.select("", ["Mara and Tamsin went to the market."], 5000) == []
    # ...and switches on when the card is about this show; then first names work too.
    chosen = library.select("The Lamplighter of Vell.", ["Tamsin waves at Mara."], 5000)
    assert {e.name for _, e in chosen} == {"Tamsin Quill", "Mara Quill"}


def test_page_link_on_a_wikipedia_style_wiki(tmp_path):
    fake = FakeWiki(api_path="/w/api.php")
    try:
        out = tmp_path / "one.json"
        code = iw.main([fake.url + "/wiki/The_Lamplighter", "--out", str(out), "--delay", "0"])
        assert code == 0
        book = json.loads(out.read_text(encoding="utf-8"))
        assert [e["name"] for e in book["entries"]] == ["Mara Quill"]
    finally:
        fake.close()


def test_explains_when_the_site_is_not_a_wiki(tmp_path, capsys):
    fake = FakeWiki(html_only=True)
    try:
        code = iw.main([fake.url, "--pages", "X", "--out", str(tmp_path / "x.json"), "--delay", "0"])
    finally:
        fake.close()
    assert code == 1
    err = capsys.readouterr().err
    assert "doesn't look like a wiki I can read" in err and "web page instead of data" in err
    assert not (tmp_path / "x.json").exists()


def test_refuses_to_overwrite_a_lorebook_in_another_format(wiki, tmp_path, capsys):
    out = tmp_path / "st.json"
    out.write_text(json.dumps({"entries": {"0": {"key": ["a"], "content": "b"}}}), encoding="utf-8")
    assert iw.main([wiki.url, "--pages", "Vell", "--out", str(out), "--delay", "0"]) == 1
    assert "isn't a Muse lorebook" in capsys.readouterr().err


def test_asks_questions_when_started_without_arguments(wiki, tmp_path, monkeypatch):
    answers = iter([wiki.url, "", "Vell, Tamsin Quill"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    monkeypatch.setattr(iw, "ROOT", tmp_path)
    monkeypatch.setattr(iw.Wiki, "__init__", _no_delay(iw.Wiki.__init__))
    assert iw.main([]) == 0
    book = json.loads((tmp_path / "lorebooks" / "lanterns-of-vell.json").read_text(encoding="utf-8"))
    assert [e["name"] for e in book["entries"]] == ["Vell", "Tamsin Quill"]


def _no_delay(init):
    def patched(self, url, delay=0.3):
        init(self, url, delay=0)
    return patched
