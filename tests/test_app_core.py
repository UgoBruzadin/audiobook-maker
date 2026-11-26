"""App pipeline helpers that don't need a TTS model or an LLM."""
from types import SimpleNamespace

import pytest

from audiobook_maker.annotate.annotator import ScriptEntry, _text_of
from audiobook_maker.app import core

BOOK = {"title": "T", "author": "A", "chapters": [
    {"index": 0, "title": "One", "paragraphs": [{"text": "Hello there."}, {"text": "  "}]},
    {"index": 2, "title": None, "paragraphs": [{"text": "Bye now."}]},
]}


def test_narrator_script_skips_blank_paragraphs_and_keeps_chapter_index():
    entries = core.narrator_script(BOOK)
    assert [(e.speaker, e.text, e.chapter_index) for e in entries] == [
        ("NARRATOR", "Hello there.", 0), ("NARRATOR", "Bye now.", 2)]


def test_select_chapters_by_label():
    labels = [core.chapter_label(BOOK["chapters"][1])]
    assert labels == ["3. Untitled (2 words)"]
    assert [c["index"] for c in core.select_chapters(BOOK, labels)["chapters"]] == [2]


def test_default_cast_puts_narrator_first_and_gives_characters_other_voices():
    entries = [ScriptEntry("MARA", "a", ""), ScriptEntry("NARRATOR", "b", ""), ScriptEntry("MARA", "c", ""),
               ScriptEntry("TOM", "d", "")]
    rows = core.default_cast(entries, "af_heart", "kokoro")
    assert rows[0] == ["NARRATOR", 1, "af_heart"]
    assert [r[0] for r in rows[1:]] == ["MARA", "TOM"]
    assert all(r[2] != "af_heart" for r in rows[1:]) and rows[1][2] != rows[2][2]


def test_text_of_skips_thinking_blocks_and_raises_on_refusal():
    ok = SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="thinking", thinking=""),
                                                         SimpleNamespace(type="text", text=" [1] ")])
    assert _text_of(ok) == "[1]"
    with pytest.raises(RuntimeError):
        _text_of(SimpleNamespace(stop_reason="refusal", content=[]))
