#!/usr/bin/env python3
"""Tools the model can call: hybrid search (BM25 + literal grep), read one article, grep a literal string, count citations.

Every tool returns plain text for the model and records what it showed under `seen[title]`, so the final answer can be
checked against text the model actually saw."""
import re
from collections import Counter
from html import unescape

import haystack
import index

SEARCH_RESULTS = 8
SNIPPET_CHARS = 220
READ_CHARS = 12_000
GREP_RESULTS = 8
GREP_LIMIT = 2000
RRF_K = 60  # reciprocal rank fusion constant; standard value

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Hybrid search over all articles (BM25 ranking plus exact-phrase grep). Returns the best "
            "matching article titles with snippets. Use the distinctive names and words from the question; put exact "
            "phrases in double quotes.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Return the text of one article by title (redirects are followed). Long articles are cut to "
            "the lead plus the passages around the focus words, so pass the words you are looking for as focus.",
            "parameters": {
                "type": "object",
                "properties": {"title": {"type": "string"}, "focus": {"type": "string"}},
                "required": ["title", "focus"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Exact, case-sensitive search for a literal string across all articles. Returns the total "
            "number of occurrences and the articles with the most, each with a snippet. Good for numbers, dates and "
            "exact phrases.",
            "parameters": {
                "type": "object",
                "properties": {"pattern": {"type": "string"}},
                "required": ["pattern"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "citations",
            "description": "How many other articles link to the given article title ([[Title]]), and which ones. "
            "0 means no other article references it.",
            "parameters": {
                "type": "object",
                "properties": {"title": {"type": "string"}},
                "required": ["title"],
                "additionalProperties": False,
            },
        },
    },
]


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"[A-Za-z0-9][\w'-]+", text) if w.lower() not in haystack.STOPWORDS]


def _snippets(text: str, terms: list[str], n: int = 2, width: int = SNIPPET_CHARS) -> str:
    """Up to n windows, one around the first hit of each term, in document order; the lead if nothing matches."""
    low = text.lower()
    spans = []
    for term in terms:
        i = low.find(term.lower())
        if i != -1:
            spans.append((max(0, i - width), i + len(term) + width))
    spans = sorted(set(spans))[:n] or [(0, 2 * width)]
    return " … ".join(" ".join(text[s:e].split()) for s, e in spans)


def _title_at(mm, page: tuple[int, int]) -> str:
    m = re.search(rb"<title>([^<]*)</title>", mm[page[0]:min(page[1], page[0] + 400)])
    return unescape(m.group(1).decode()) if m else ""


def _note(seen: dict[str, str], title: str, text: str) -> None:
    seen[title] = f"{seen.get(title, '')}\n{text}"


def search(file_path: str, query: str, seen: dict[str, str]) -> str:
    con = index.connect(file_path)
    bm25 = index.search(con, query, k=2 * SEARCH_RESULTS)
    phrases = haystack.search_terms(query) or re.findall(r'"([^"]+)"', query)
    mm = haystack._open(file_path)
    grep_hits: Counter = Counter()
    for phrase in phrases[:2]:  # exact matches complement the tokenised BM25 ranking
        for page, n in haystack.count_hits(mm, phrase, limit=500).items():
            grep_hits[_title_at(mm, page)] += n
    fused: Counter = Counter()
    for rank, (title, _, _) in enumerate(bm25):
        fused[title] += 1 / (RRF_K + rank)
    for rank, (title, _) in enumerate(grep_hits.most_common(2 * SEARCH_RESULTS)):
        fused[title] += 1 / (RRF_K + rank)
    if not fused:
        return "No matching articles."
    texts = {title: text for title, _, text in bm25}
    focus = phrases + _words(query)
    lines = []
    for i, (title, _) in enumerate(fused.most_common(SEARCH_RESULTS), 1):
        page = (title, texts[title]) if title in texts else index.get_page(con, title)
        if not page:
            continue
        title, text = page
        snippet = _snippets(text, focus)
        _note(seen, title, snippet)
        lines.append(f"{i}. {title} ({len(text):,} chars)\n   {snippet}")
    return "\n".join(lines)


def read(file_path: str, title: str, focus: str, seen: dict[str, str]) -> str:
    con = index.connect(file_path)
    page = index.get_page(con, title)
    if not page:
        closest = [t for t, _, _ in index.search(con, title, k=5)]
        return f"No article titled {title!r}. Closest titles: {closest}"
    title, text = page
    excerpt = haystack.excerpt(text, haystack.focus_terms(focus), limit=READ_CHARS)
    _note(seen, title, excerpt)
    note = f", showing lead and passages around: {focus}" if len(excerpt) < len(text) else ""
    return f"=== {title} ({len(text):,} chars{note}) ===\n{excerpt}"


def grep(file_path: str, pattern: str, seen: dict[str, str]) -> str:
    mm = haystack._open(file_path)
    hits = haystack.count_hits(mm, pattern, limit=GREP_LIMIT)
    if not hits:
        return f"No occurrences of {pattern!r}."
    total = sum(hits.values())
    con = index.connect(file_path)
    lines = [f"{total}{'+' if total >= GREP_LIMIT else ''} occurrences in {len(hits)} articles:"]
    for page, n in hits.most_common(GREP_RESULTS):
        title = _title_at(mm, page)
        row = index.get_page(con, title)
        snippet = _snippets(row[1], [pattern], n=1) if row else ""
        _note(seen, title, snippet)
        lines.append(f"- {title}: {n} — {snippet}")
    return "\n".join(lines)


def citations(file_path: str, title: str, seen: dict[str, str]) -> str:
    mm = haystack._open(file_path)
    linking: Counter = Counter()
    for variant in dict.fromkeys([title, title[:1].lower() + title[1:]]):
        needle, pos = f"[[{variant}".encode(), 0
        for _ in range(GREP_LIMIT):
            pos = mm.find(needle, pos)
            if pos == -1:
                break
            if mm[pos + len(needle):pos + len(needle) + 1] in (b"]", b"|", b"#"):
                source = _title_at(mm, haystack._page_at(mm, pos))
                if source != title:
                    linking[source] += 1
            pos += len(needle)
    names = ", ".join(t for t, _ in linking.most_common(10))
    return f"{len(linking)} articles link to [[{title}]]" + (f": {names}" if names else ".")


def run_tool(name: str, args: dict, file_path: str, seen: dict[str, str]) -> str:
    """Dispatch one tool call; errors go back to the model as text instead of aborting the question."""
    try:
        if name == "search":
            return search(file_path, args["query"], seen)
        if name == "read":
            return read(file_path, args["title"], args.get("focus", ""), seen)
        if name == "grep":
            return grep(file_path, args["pattern"], seen)
        if name == "citations":
            return citations(file_path, args["title"], seen)
        return f"Unknown tool {name!r}."
    except Exception as e:
        return f"Tool error: {e!r}"
