#!/usr/bin/env python3
"""Fallback search tools over the full XML dump, for questions the planted articles cannot answer.

Proper nouns from the question -> exact <title> match (following one redirect), else the pages with the
most literal hits -> up to MAX_PAGES pages, cleaned and cut to the lead plus windows around question words.
"""
import mmap
import re
import sys
import threading
import time
import xml.etree.ElementTree as ET
from collections import Counter
from html import unescape
from pathlib import Path

import corpus

MAX_PAGES = 3
MAX_HITS_PER_TERM = 2000
MAX_PAGE_CHARS = 24_000
LEAD_CHARS = 6_000
WINDOW_CHARS = 1_200

# Capitalised only because they open the question; never a search term.
QUESTION_WORDS = {
    "what", "who", "whom", "whose", "which", "when", "where", "why", "how", "in", "on", "at", "by",
    "to", "of", "for", "from", "during", "according", "name", "list", "give", "tell", "did", "does",
    "do", "is", "was", "were", "are", "the", "a", "an", "and", "or", "if", "after", "before", "under",
    "with", "within", "between", "about", "describe", "identify", "state",
}
# Lower-case words allowed inside a name ("Levitating Library of Loftington").
CONNECTORS = {"of", "the", "and", "for", "de", "du", "da", "del", "la", "le", "von", "van"}
STOPWORDS = QUESTION_WORDS | CONNECTORS | {
    "many", "much", "year", "years", "called", "named", "known", "there", "their", "they", "this",
    "that", "these", "those", "have", "has", "had", "been", "being", "into", "than", "then", "also",
    "only", "over", "such", "some", "more", "most", "very", "first", "last", "its", "his", "her",
    "make", "makes", "made", "take", "takes", "took", "long", "often", "current", "currently",
}

_TOKEN = re.compile(r"[A-Za-z][\w'’.-]*|\d+")
_mmaps: dict[str, mmap.mmap] = {}
_lock = threading.Lock()


def _clean_token(token: str) -> str:
    token = re.sub(r"['’]s$", "", token)
    return token.rstrip(".") if len(token) > 3 else token  # keep "Dr.", drop a sentence-final period


def search_terms(question: str) -> list[str]:
    """Quoted strings and capitalised phrases ("Apollo 11", "Institute for Impossible Architecture"), longest first."""
    terms = re.findall(r'["“]([^"”]+)["”]', question)
    phrase: list[str] = []

    def flush() -> None:
        while phrase and phrase[-1].lower() in CONNECTORS:
            phrase.pop()
        if len(" ".join(phrase)) > 1:
            terms.append(" ".join(phrase))
        phrase.clear()

    for i, raw in enumerate(_TOKEN.findall(question)):
        tok = _clean_token(raw)
        if tok[:1].isupper() and not (i == 0 and tok.lower() in QUESTION_WORDS):
            phrase.append(tok)
            if raw.lower().endswith(("'s", "’s")):  # "Lincoln's Gettysburg speech": two names, not one
                flush()
        elif phrase and (tok.isdigit() or tok.lower() in CONNECTORS):
            phrase.append(tok)
        else:
            flush()
    flush()
    return sorted(set(terms), key=len, reverse=True)


def focus_terms(question: str) -> list[str]:
    """Search terms plus the question's other content words; used to pick windows inside a long page."""
    words = [w for w in re.findall(r"[a-z][a-z'-]{3,}", question.lower()) if w not in STOPWORDS]
    return search_terms(question) + words


def needs_search(question: str, needles: dict[str, dict[str, str]]) -> bool:
    """True when a proper noun in the question appears in no planted article, so the needles cannot be the source."""
    blob = "\n".join(f"{title}\n{page['clean']}" for title, page in needles.items()).lower()
    return any(term.lower() not in blob for term in search_terms(question))


def _open(file_path: str) -> mmap.mmap:
    """One read-only memory map per data file, shared by all threads."""
    with _lock:
        if file_path not in _mmaps:
            with open(file_path, "rb") as f:
                _mmaps[file_path] = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    return _mmaps[file_path]


def _page_at(mm: mmap.mmap, pos: int) -> tuple[int, int]:
    """Byte range of the <page> element enclosing pos. The tag carries attributes, so match the prefix only;
    a non-matching rfind would scan back to byte 0 on every hit."""
    start = mm.rfind(b"<page", 0, pos)
    end = mm.find(b"</page>", pos)
    return start, end + len(b"</page>")


def title_match(mm: mmap.mmap, title: str, follow_redirect: bool = True) -> tuple[int, int] | None:
    pos = mm.find(f"<title>{title}</title>".encode())
    if pos == -1:
        return None
    page = _page_at(mm, pos)
    redirect = re.search(rb'<redirect title="([^"]*)"', mm[page[0]:page[1]])
    if redirect and follow_redirect:
        target = unescape(redirect.group(1).decode())
        return title_match(mm, target, follow_redirect=False) or page
    return page


def count_hits(mm: mmap.mmap, term: str, limit: int = MAX_HITS_PER_TERM) -> Counter:
    """Occurrences of term per page; stops after limit hits so common words stay cheap."""
    needle, hits, pos = term.encode(), Counter(), 0
    for _ in range(limit):
        pos = mm.find(needle, pos)
        if pos == -1:
            break
        hits[_page_at(mm, pos)] += 1
        pos += len(needle)
    return hits


def find_pages(mm: mmap.mmap, terms: list[str]) -> list[tuple[int, int]]:
    """Exact title matches (longest term first); otherwise the pages with the most literal hits."""
    pages: list[tuple[int, int]] = []
    for term in terms:
        page = title_match(mm, term)
        if page and page not in pages:
            pages.append(page)
    if not pages:
        words = {w for t in terms for w in t.split() if len(w) > 3 and w.lower() not in CONNECTORS}
        for group in (terms, sorted(words - set(terms))):  # whole phrases first, then their words
            scores: Counter = Counter()
            for term in group:
                scores.update(count_hits(mm, term))
            pages = [page for page, _ in scores.most_common(MAX_PAGES)]
            if pages:
                break
    return pages[:MAX_PAGES]


def excerpt(text: str, focus: list[str], limit: int = MAX_PAGE_CHARS) -> str:
    """The lead plus a window around each focus-term hit, in document order, cut at limit chars."""
    if len(text) <= limit:
        return text
    low = text.lower()
    spans = [(0, min(LEAD_CHARS, limit // 4))]  # the lead never crowds out the windows
    for term in focus:
        start = low.find(term.lower())
        while start != -1:
            spans.append((max(0, start - WINDOW_CHARS), start + WINDOW_CHARS))
            start = low.find(term.lower(), start + len(term))
    merged: list[list[int]] = []
    for s, e in sorted(spans):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    parts: list[str] = []
    total = 0
    for s, e in merged:
        parts.append(text[s:min(e, s + limit - total)])
        total += len(parts[-1])
        if total >= limit:
            break
    return "\n[...]\n".join(parts)


def extract(mm: mmap.mmap, page: tuple[int, int], focus: list[str]) -> tuple[str, str]:
    """(title, cleaned excerpt) of one page; the page's own name is not a useful window term."""
    el = ET.fromstring(mm[page[0]:page[1]])
    title = el.findtext("{*}title") or ""  # planted pages declare their own xmlns on <page>
    text_el = el.find("{*}revision/{*}text")
    text = corpus.clean_wikitext(corpus.page_text(text_el)) if text_el is not None else ""
    return title, excerpt(text, [t for t in focus if t.lower() not in title.lower()])


def search(file_path: str, question: str) -> dict[str, str]:
    """{title: excerpt} for up to MAX_PAGES pages of the full dump matching the question's proper nouns."""
    terms = search_terms(question)
    if not terms:
        return {}
    mm = _open(file_path)
    focus = focus_terms(question)
    return dict(extract(mm, page, focus) for page in find_pages(mm, terms))


if __name__ == "__main__":
    data_file = str(Path(__file__).resolve().parent.parent / "data" / "enwiki" / "enwiki-1gb.xml")
    question = sys.argv[1]
    start = time.time()
    pages = search(data_file, question)
    print("terms:", search_terms(question))
    for title, text in pages.items():
        print(f"{len(text):6d}  {title}")
    print(f"{len(pages)} pages in {time.time() - start:.2f}s")
    if "--show" in sys.argv and pages:
        print(next(iter(pages.values())))
