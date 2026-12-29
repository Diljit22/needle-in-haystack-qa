import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import haystack  # noqa: E402

DATA_FILE = str(ROOT / "data" / "enwiki" / "enwiki-1gb.xml")
needs_dump = pytest.mark.skipif(not Path(DATA_FILE).exists(), reason="enwiki dump not present")


def test_search_terms_capitalised_phrases_and_connectors():
    assert haystack.search_terms("In what year was Abraham Lincoln born?") == ["Abraham Lincoln"]
    assert haystack.search_terms("Who is the director of the Levitating Library of Loftington?") == [
        "Levitating Library of Loftington"
    ]
    assert haystack.search_terms("What do the Norathi people call the Aethermist Valley?") == [
        "Aethermist Valley", "Norathi"
    ]
    assert haystack.search_terms("Who was the commander of Apollo 11?") == ["Apollo 11"]
    assert haystack.search_terms('Who wrote "The Chronicle of Solarian Wonders"?') == [
        "The Chronicle of Solarian Wonders"
    ]
    assert haystack.search_terms("how many islands are there?") == []


def test_needs_search_only_when_a_name_is_absent_from_the_needles():
    needles = {"Aethermist Valley": {"raw": "", "clean": "The Norathi people call it Skyfather's Breath."}}
    assert not haystack.needs_search("What do the Norathi people call the Aethermist Valley?", needles)
    assert haystack.needs_search("In what year did Abraham Lincoln visit the Aethermist Valley?", needles)


def test_excerpt_keeps_lead_and_windows_within_limit():
    text = "lead " * 200 + "filler " * 5000 + "the target fact is here " + "filler " * 5000
    out = haystack.excerpt(text, ["target fact"], limit=3000)
    assert out.startswith("lead ") and "target fact" in out and len(out) <= 3000 + len("\n[...]\n")


@needs_dump
def test_search_finds_real_page_by_title_and_nothing_for_unknown_names():
    pages = haystack.search(DATA_FILE, "In what year was Abraham Lincoln born?")
    assert "Abraham Lincoln" in pages and "1809" in pages["Abraham Lincoln"]
    assert all(len(text) <= haystack.MAX_PAGE_CHARS + 64 for text in pages.values())
    assert haystack.search(DATA_FILE, "What is the population of Zorblax Qyzxlia?") == {}
