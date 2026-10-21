#!/usr/bin/env python3
"""Extract, clean and cache the planted (fictional) articles from the Wikipedia XML dump."""
import json
import re
import sys
import threading
import xml.etree.ElementTree as ET
from pathlib import Path

NS = "{http://www.mediawiki.org/xml/export-0.11/}"
CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
HEX_SHA1 = re.compile(r"^[0-9a-f]{40}$")
MAX_REAL_PAGE_ID = 40_027

_lock = threading.Lock()
_pages: dict[str, dict[str, str]] = {}


def _is_needle(page_id: int, sha1: str) -> bool:
    # Real dump pages carry a 31-char base36 sha1 and ids <= 40,027; planted pages have neither.
    return bool(HEX_SHA1.match(sha1)) or page_id > MAX_REAL_PAGE_ID


def page_text(text_el: ET.Element) -> str:
    # Some pages contain raw <br/> tags that the parser turns into child elements,
    # so text_el.text alone would truncate the article.
    parts = [text_el.text or ""]
    for child in text_el:
        parts.append("\n")
        parts.append("".join(child.itertext()))
        parts.append(child.tail or "")
    return "".join(parts)


def clean_wikitext(text: str) -> str:
    text = re.sub(r"<ref[^>]*/>", "", text)
    text = re.sub(r"<ref[^>]*>.*?</ref>", "", text, flags=re.S)
    for _ in range(3):
        text = re.sub(r"\{\{\s*[Cc]ite[^{}]*\}\}", "", text)
    text = re.sub(r"\{\{convert\|([\d.,]+)\|([^|}]+)[^}]*\}\}", r"\1 \2", text)
    text = re.sub(r"\[\[Category:[^\]]*\]\]", "", text)
    text = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", text)
    text = re.sub(r"'{2,}", "", text)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = "\n".join(line.strip() for line in text.splitlines())
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def iter_pages(file_path: str):
    """Stream every page with constant memory: yields (title, ns, redirect target or None, id, <text> element)."""
    for _, el in ET.iterparse(file_path, events=("end",)):
        if el.tag != NS + "page":
            continue
        redirect = el.find(NS + "redirect")
        yield (
            el.findtext(NS + "title") or "",
            int(el.findtext(NS + "ns") or 0),
            redirect.get("title") if redirect is not None else None,
            int(el.findtext(NS + "id") or 0),
            el.find(f"{NS}revision/{NS}text"),
        )
        el.clear()


def extract_needles(file_path: str) -> dict[str, dict[str, str]]:
    pages = {}
    for title, _ns, redirect, page_id, text_el in iter_pages(file_path):
        if text_el is not None and redirect is None and _is_needle(page_id, text_el.get("sha1") or ""):
            raw = page_text(text_el)
            pages[title] = {"raw": raw, "clean": clean_wikitext(raw)}
    return dict(sorted(pages.items()))


def _cache_path(file_path: str) -> Path:
    st = Path(file_path).stat()
    return CACHE_DIR / f"needles_{st.st_size}_{int(st.st_mtime)}.json"


def load_needles(file_path: str) -> dict[str, dict[str, str]]:
    """Return {title: {"raw", "clean"}}; built once per process, cached on disk."""
    with _lock:
        if not _pages:
            cache = _cache_path(file_path)
            try:
                _pages.update(json.loads(cache.read_text()))
            except (OSError, ValueError):  # missing or corrupt cache: rebuild it
                _pages.update(extract_needles(file_path))
                CACHE_DIR.mkdir(exist_ok=True)
                tmp = cache.with_suffix(".tmp")
                tmp.write_text(json.dumps(_pages))
                tmp.replace(cache)
    return _pages


def format_context(pages: dict[str, str]) -> str:
    """{title: cleaned text} -> the article block that goes into the prompt."""
    return "\n\n".join(f"=== ARTICLE: {title} ===\n{text}" for title, text in pages.items())


def build_context(file_path: str) -> str:
    return format_context({title: p["clean"] for title, p in load_needles(file_path).items()})


if __name__ == "__main__":
    data_file = str(Path(__file__).resolve().parent.parent / "data" / "enwiki" / "enwiki-1gb.xml")
    pages = load_needles(data_file)
    if len(sys.argv) > 1:
        print(pages[sys.argv[1]]["clean"])
    else:
        for title, p in pages.items():
            print(f"{len(p['raw']):6d} {len(p['clean']):6d}  {title}")
        print(f"{len(pages)} pages, TOTAL clean {sum(len(p['clean']) for p in pages.values())} chars")
