import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import grounding  # noqa: E402

PAGES = {
    "Aethermist Valley": "The valley, measuring approximately 23 kilometers in length and 8 kilometers wide. "
    "The Norathi call it 'Skyfather's Breath'.",
    "Luminous Tree Frog": "Current population estimates suggest fewer than 3,000 individuals remain.",
}


def test_numbers_and_names_in_cited_page_are_grounded():
    assert grounding.is_grounded("3000", ["Luminous Tree Frog"], PAGES)
    assert grounding.is_grounded("Skyfather's Breath", ["Aethermist Valley"], PAGES)
    assert grounding.is_grounded("23 km", ["Aethermist Valley"], PAGES)  # unit words may differ


def test_derived_number_or_invented_name_is_not_grounded():
    assert not grounding.is_grounded("184 square kilometers", ["Aethermist Valley"], PAGES)
    assert not grounding.is_grounded("Windbreath", ["Aethermist Valley"], PAGES)


def test_unknown_source_title_falls_back_to_all_pages():
    assert grounding.is_grounded("3000", ["Some Misspelled Title"], PAGES)
    assert not grounding.is_grounded("5000", [], PAGES)
