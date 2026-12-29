import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import corpus  # noqa: E402

DATA_FILE = str(ROOT / "data" / "enwiki" / "enwiki-1gb.xml")
needs_dump = pytest.mark.skipif(not Path(DATA_FILE).exists(), reason="enwiki dump not present")


@needs_dump
def test_needles_extracted_in_full_and_cleaned():
    pages = corpus.load_needles(DATA_FILE)
    assert len(pages) == 28
    for title in ["Dr. Yuki Sasamoto", "Lunar Cartography Expedition of 1689", "Dr. Amelia Thornwick"]:
        assert len(pages[title]["raw"]) >= 7000, title
    assert "Skyfather's Breath" in pages["Aethermist Valley"]["clean"]
    assert "23 km" in pages["Aethermist Valley"]["clean"]
    assert "fewer than 3,000" in pages["Luminous Tree Frog"]["clean"]
    assert not any("<ref" in p["clean"] or "[[" in p["clean"] for p in pages.values())


def test_clean_wikitext_links_and_refs():
    text = "The [[Nordhelm Mountains|Nordhelm]] range<ref>{{cite book |title=X}}</ref>.[[Category:Valleys]]"
    assert corpus.clean_wikitext(text) == "The Nordhelm range."
