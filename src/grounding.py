#!/usr/bin/env python3
"""Deterministic citation check: an answer is returned only if its numbers and content words occur in the cited pages."""
import re

# Function words, hedges and units may differ between the answer and the article ("23 km" vs "23 kilometres").
ALLOWED = {
    "about", "approximately", "around", "nearly", "roughly", "almost", "over", "under", "fewer", "less",
    "more", "than", "between", "from", "into", "with", "without", "within", "during", "before", "after",
    "since", "until", "while", "every", "each", "once", "twice", "per", "the", "and", "that", "this",
    "these", "those", "there", "their", "they", "them", "which", "where", "when", "what", "were",
    "been", "being", "have", "has", "had", "also", "only", "some", "most", "many", "much", "such",
    "very", "just", "like", "near", "both", "either", "neither",
    "year", "years", "day", "days", "month", "months", "hour", "hours", "minute", "minutes", "second",
    "seconds", "week", "weeks", "kilometers", "kilometres", "kilometer", "kilometre", "meters", "metres",
    "meter", "metre", "miles", "mile", "feet", "foot", "inches", "inch", "kilograms", "kilogram", "pounds",
    "pound", "tonnes", "tons", "percent", "degrees", "celsius", "fahrenheit", "square", "cubic",
    "hundred", "thousand", "million", "billion",
}
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_WORD = re.compile(r"[a-z][a-z'-]{3,}")


def normalize(text: str) -> str:
    text = text.replace("’", "'")
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)  # 3,000 -> 3000
    return text.lower()


def is_grounded(answer: str, sources: list[str], pages: dict[str, str]) -> bool:
    """True if every number and every content word of the answer occurs in the cited pages
    (in any of the given pages when no cited title matches)."""
    cited = [pages[title] for title in sources if title in pages] or list(pages.values())
    text = normalize("\n".join(cited))
    ans = normalize(answer)
    numbers_ok = all(number in text for number in _NUMBER.findall(ans))
    words_ok = all(word in text for word in _WORD.findall(ans) if word not in ALLOWED)
    return numbers_ok and words_ok
