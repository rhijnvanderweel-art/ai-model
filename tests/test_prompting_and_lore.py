"""Unit tests for prompt assembly and lorebook matching."""

from __future__ import annotations

import json

from engine.lorebook import LoreLibrary, format_lore, parse_lorebook
from engine.prompting import (
    OPENING_PLACEHOLDER,
    assemble,
    clean_messages,
    find_time_skip,
    fit_to_budget,
    flatten_content,
    normalize_turns,
    time_skip_note,
)
from engine.server import trim_incomplete_sentence


# ----------------------------------------------------------------------------- prompting


def test_flatten_content_handles_parts():
    assert flatten_content([{"type": "text", "text": "a"}, {"type": "image_url"}, "b"]) == "a\nb"
    assert flatten_content(None) == ""


def test_clean_messages_maps_roles_and_drops_tools():
    msgs = clean_messages([
        {"role": "developer", "content": "x"}, {"role": "model", "content": "y"},
        {"role": "tool", "content": "z"}, "junk",
    ])
    assert msgs == [{"role": "system", "content": "x"}, {"role": "assistant", "content": "y"}]


def test_normalize_turns_merges_and_starts_with_user():
    chat = [
        {"role": "assistant", "content": "Greeting"},
        {"role": "user", "content": "One"},
        {"role": "user", "content": "Two"},
        {"role": "assistant", "content": ""},
        {"role": "assistant", "content": "Reply"},
    ]
    out = normalize_turns(chat)
    assert [m["role"] for m in out] == ["user", "assistant", "user", "assistant"]
    assert out[0]["content"] == OPENING_PLACEHOLDER
    assert out[2]["content"] == "One\n\nTwo"
    assert out[3]["content"] == "Reply"


def test_trailing_empty_assistant_turn_is_kept_for_continue():
    out = normalize_turns([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": ""}])
    assert out[-1] == {"role": "assistant", "content": ""}


def test_fit_to_budget_drops_oldest_and_fixes_order():
    chat = [{"role": "user" if i % 2 == 0 else "assistant", "content": "x" * 350} for i in range(10)]
    kept, dropped = fit_to_budget("system", chat, budget_tokens=400)
    assert dropped > 0
    assert kept[0]["role"] == "user"
    assert kept[-1] is chat[-1] or kept[-1] == chat[-1]


def test_assemble_puts_everything_in_one_system_message():
    msgs = [
        {"role": "system", "content": "Card text"},
        {"role": "assistant", "content": "Hello there."},
        {"role": "user", "content": "Hi!"},
        {"role": "system", "content": "Late note"},
    ]
    final, stats = assemble(msgs, "DIRECTOR", "REMIND", "[Canon notes: x\n- a: b]", budget_tokens=10_000)
    assert [m["role"] for m in final] == ["system", "user", "assistant", "user"]
    system = final[0]["content"]
    assert system.index("DIRECTOR") < system.index("Card text") < system.index("Late note")
    # Canon notes and the reminder ride on the latest message, so the system prompt never changes.
    assert "Canon" not in system
    assert final[-1]["content"] == "Hi!\n\n[Canon notes: x\n- a: b]\n\n[System note: REMIND]"
    assert stats["dropped_messages"] == 0
    final, _ = assemble(msgs, "DIRECTOR", "", "", budget_tokens=10_000)
    assert final[-1]["content"] == "Hi!"


def test_trim_incomplete_sentence():
    assert trim_incomplete_sentence('He nods. "Fine." Then he') == 'He nods. "Fine."'
    assert trim_incomplete_sentence("All done.") == "All done."
    # If the only finished sentence is near the start, cutting would lose too much: keep it all.
    long_tail = "Yes. " + "and then the long unfinished thought goes on " * 5
    assert trim_incomplete_sentence(long_tail) == long_tail
    assert trim_incomplete_sentence("*She smiles.* And then") == "*She smiles.*"


# ----------------------------------------------------------------------------- lorebooks


def make_book(tmp_path, data, name="book.json"):
    folder = tmp_path / "lore"
    folder.mkdir(exist_ok=True)
    (folder / name).write_text(json.dumps(data), encoding="utf-8")
    return LoreLibrary(folder, log=lambda *_: None)


STRANGE = {
    "name": "Hawkins",
    "entries": [
        {"name": "Will", "keys": ["Will", "Will Byers"], "content": "Will Byers vanished in 1983."},
        {"name": "Eleven", "keys": ["Eleven", "El"], "content": "Eleven has psychokinetic powers."},
        {"name": "Hawkins Lab", "keys": ["the lab", "Hawkins Lab"], "content": "A secret lab."},
    ],
}


def test_book_auto_activates_only_when_two_entries_are_mentioned(tmp_path):
    lib = make_book(tmp_path, STRANGE)
    # A card from another story: "will" (lowercase verb) must not count as "Will".
    assert lib.select("You will love this pirate ship.", ["I will go to the lab."], 5000) == []
    # A Stranger Things card mentions two entries: the book switches on.
    picked = lib.select("Eleven lives near Hawkins Lab.", ["Where is Will?"], 5000)
    assert [e.name for _, e in picked] == ["Will"]


def test_activation_keys_switch_a_book_on(tmp_path):
    data = dict(STRANGE, activation_keys=["Stranger Things"])
    lib = make_book(tmp_path, data)
    assert lib.select("Eleven lives near Hawkins Lab.", ["Where is Will?"], 5000) == []
    picked = lib.select("A Stranger Things roleplay.", ["Did you see Eleven?"], 5000)
    assert [e.name for _, e in picked] == ["Eleven"]


def test_priority_recency_and_budget(tmp_path):
    data = {
        "name": "x", "always_active": True,
        "entries": [
            {"name": "old", "keys": ["apple"], "content": "A" * 100},
            {"name": "new", "keys": ["pear"], "content": "B" * 100},
            {"name": "vip", "keys": ["plum"], "content": "C" * 100, "priority": 99},
            {"name": "always", "keys": [], "always": True, "content": "D" * 50},
        ],
    }
    lib = make_book(tmp_path, data)
    picked = lib.select("", ["apple", "plum", "pear"], budget_chars=10_000)
    assert [e.name for _, e in picked] == ["vip", "always", "new", "old"]
    picked = lib.select("", ["apple", "plum", "pear"], budget_chars=300)
    assert [e.name for _, e in picked] == ["vip", "always", "new"]


def test_regex_keys_and_case_sensitive_entries(tmp_path):
    data = {"name": "x", "always_active": True, "entries": [
        {"name": "door", "keys": ["/\\bdoor(way)?s?\\b/i"], "content": "The door is cursed."},
        {"name": "Mark", "keys": ["Mark"], "content": "Mark is the butler.", "case_sensitive": True},
    ]}
    lib = make_book(tmp_path, data)
    assert [e.name for _, e in lib.select("", ["She stands in the DOORWAY."], 5000)] == ["door"]
    assert lib.select("", ["leave a mark"], 5000) == []
    assert [e.name for _, e in lib.select("", ["Ask Mark."], 5000)] == ["Mark"]


def test_reads_sillytavern_world_info():
    st = {"entries": {
        "0": {"uid": 0, "key": ["Gotham"], "keysecondary": [], "comment": "Gotham City",
              "content": "A crime-ridden city.", "constant": False, "disable": False, "order": 100},
        "1": {"uid": 1, "key": ["off"], "content": "disabled", "disable": True},
    }}
    book = parse_lorebook(st, fallback_name="gotham")
    assert book.name == "gotham"
    assert book.entries[0].name == "Gotham City" and book.entries[0].priority == 100
    assert book.entries[1].enabled is False


def test_reads_character_card_v2_book():
    card = {"spec": "chara_card_v2", "data": {"name": "Bob", "character_book": {
        "name": "Bob's world", "entries": [
            {"keys": ["tavern"], "content": "The Rusty Nail tavern.", "enabled": True, "insertion_order": 5},
        ]}}}
    book = parse_lorebook(card, fallback_name="file")
    assert book.name == "Bob's world" and book.entries[0].keys == ["tavern"]


def test_reads_novelai_lorebook():
    nai = {"lorebookVersion": 5, "entries": [
        {"text": "An airship.", "keys": ["Skylark"], "displayName": "The Skylark", "enabled": True}]}
    book = parse_lorebook(nai, fallback_name="nai")
    assert book.entries[0].name == "The Skylark" and book.entries[0].content == "An airship."


def test_library_reloads_changed_files_and_skips_broken_ones(tmp_path):
    lib = make_book(tmp_path, {"name": "a", "always_active": True,
                               "entries": [{"keys": ["x"], "content": "one"}]})
    (tmp_path / "lore" / "broken.json").write_text("{not json", encoding="utf-8")
    lib.refresh()
    assert [b.name for b in lib.books] == ["a"]
    (tmp_path / "lore" / "book.json").write_text(json.dumps(
        {"name": "a", "always_active": True, "entries": [{"keys": ["x"], "content": "two!"}]}))
    assert lib.select("", ["x"], 1000)[0][1].content == "two!"


def test_format_lore():
    assert format_lore([]) == ""
    book = parse_lorebook({"entries": [{"keys": ["k"], "content": "c", "name": "N"}]}, "b")
    text = format_lore([(book, book.entries[0])])
    assert text.startswith("[Canon notes:") and text.endswith("\n- N: c]")


def test_shipped_avatar_lorebook_fires_for_avatar_chats_only():
    from conftest import ROOT

    library = LoreLibrary(ROOT / "lorebooks", log=lambda *_: None)
    chat = ["*Zhao reaches into the pond of the Spirit Oasis.*",
            "Zhao, don't! *It's too late. Zhao killed Tui. Every waterbender freezes.*"]
    names = [entry.name for _, entry in library.select("An Avatar roleplay.", chat, 4200)]
    # The rules that matter most come first: the moon, the timeline (no Toph yet), waterbending.
    assert names[:3] == ["Tui and La", "Siege of the North", "Waterbending and the moon"]
    assert "Zhao" in names
    assert all(n not in names for n in ("Toph", "Azula"))  # not mentioned, not pulled in
    quiet = library.select("A cozy café romance.", ["She hands him a coffee. 'Fire away,' he says."], 4200)
    assert [e.name for _, e in quiet] == []


# ----------------------------------------------------------------------------- time skips


def test_time_skips_in_the_users_narration_are_noticed():
    found = {
        "*Two weeks later.*": "Two weeks later",
        "Two weeks later, Ray wakes up in the healing hut.": "Two weeks later",
        "*The next morning, the camp is quiet.*": "The next morning",
        "*A few days pass.*": "A few days pass",
        "\u2014 THREE YEARS LATER \u2014": "THREE YEARS LATER",
        "*After two weeks of travel, they reach Ba Sing Se.*": "After two weeks",
        "*And then, about a month later, the letter arrives.*": "a month later",
        "Ray nods. *Later that night, he can't sleep.*": "Later that night",
        "*Time skip: a month.*": "Time skip: a month",
        "(Time skip) Ray is back on his feet.": "Time skip",
        "TWO WEEKS LATER\n*Ray limps into the tea shop.*": "TWO WEEKS LATER",  # a heading line
        "## Two weeks later\n*Ray stretches.*": "Two weeks later",
        "*The next few days pass in a blur.*": "The next few days pass",
        "*Three weeks have gone by.*": "Three weeks have gone by",
        "*Over the next few weeks, Ray trains with Katara.*": "the next few weeks",
        "*By dawn, they reach the coast.*": "By dawn",
        "*Days turned into weeks.*": "Days turned into weeks",
        "(OOC: skip ahead two weeks) *Ray rests.*": "two weeks",
        "*An hour later, the healers leave.*": "An hour later",
    }
    for text, skip in found.items():
        assert find_time_skip(text) == skip, text


def test_dialogue_and_plans_are_not_time_skips():
    for text in (
        "See you two weeks later! *She waves.*",  # spoken, outside the *narration*
        "*She promises to return the next morning.*",  # not at the start of a sentence
        '"The next morning we leave," she says.',
        "The next morning I'll go to the market",  # no asterisks: could be speech, so it must stand alone
        "*Ray nods.*\nTwo weeks later than planned, huh?\n*He grins.*",  # a spoken line, not a heading
        "*Ray nods.* Let's skip the next day of training.",
        "*For the next minute, nobody speaks.*",  # the scene goes on
        "*Moments later, Zuko bursts in.*",
        "*Time flies when you're having fun, Ray thinks.*",
        "*Zhao killed Tui.*",
    ):
        assert find_time_skip(text) == "", text


def test_a_short_hop_keeps_the_story_going_a_long_skip_ends_the_scene():
    assert "the last scene is over" in time_skip_note("Two weeks later")
    assert "the last scene is over" in time_skip_note("The next morning")
    short = time_skip_note("An hour later")
    assert "the last scene is over" not in short and "Don't continue the old moment" in short


def test_a_time_skip_gets_its_own_note_before_the_reminder():
    msgs = [
        {"role": "system", "content": "Katara's card."},
        {"role": "assistant", "content": "*Katara kneels beside you.*"},
        {"role": "user", "content": "*Two weeks later.*"},
    ]
    final, stats = assemble(msgs, "Director.", "Remember the rules.", "[Canon notes: Tui.]", 4000)
    latest = final[-1]["content"]
    assert stats["time_skip"] == "Two weeks later"
    assert latest.index("[Canon notes") < latest.index('[System note: Time skip ("Two weeks later")')
    assert latest.index("Time skip") < latest.index("[System note: Remember the rules.]")
    assert "the last scene is over" in latest and latest.endswith("[System note: Remember the rules.]")
    # Turned off, or when the model continues its own reply: no note.
    final, stats = assemble(msgs, "Director.", "Remember the rules.", "", 4000, time_skips=False)
    assert "Time skip" not in final[-1]["content"] and stats["time_skip"] == ""
    final, stats = assemble(msgs + [{"role": "assistant", "content": "*The healers"}], "D.", "R.", "", 4000)
    assert all("Time skip" not in m["content"] for m in final) and stats["time_skip"] == ""
