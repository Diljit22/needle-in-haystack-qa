#!/usr/bin/env python3
"""Full-text index over every article in the dump: SQLite FTS5 with BM25 ranking, cleaned text stored alongside.

Built once per data file into cache/ (a search index, not a shortlist of pages); opened read-only per call, so it is
thread-safe. Redirect titles are kept so a page can be found by any of its names."""
import re
import sqlite3
import sys
import threading
import time
from pathlib import Path

import corpus

TITLE_WEIGHT = 8.0  # a query word in the title counts this much more than in the body
_WORD = re.compile(r"\w+")
_lock = threading.Lock()


def index_path(file_path: str) -> Path:
    st = Path(file_path).stat()
    return corpus.CACHE_DIR / f"index_{st.st_size}_{int(st.st_mtime)}.sqlite"


def build(file_path: str, db_path: Path) -> int:
    """Stream the XML once, store each non-redirect page cleaned, index it; atomic rename at the end."""
    tmp = db_path.with_suffix(".building")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    con.executescript(
        """
        PRAGMA journal_mode = OFF; PRAGMA synchronous = OFF; PRAGMA cache_size = -262144;
        CREATE TABLE pages(id INTEGER PRIMARY KEY, title TEXT UNIQUE, ns INTEGER, text TEXT);
        CREATE TABLE redirects(title TEXT PRIMARY KEY, target TEXT);
        CREATE VIRTUAL TABLE pages_fts USING fts5(
            title, text, content='pages', content_rowid='id', tokenize='unicode61 remove_diacritics 2');
        """
    )
    count = 0
    for title, ns, redirect, page_id, text_el in corpus.iter_pages(file_path):
        if redirect is not None:
            con.execute("INSERT OR IGNORE INTO redirects VALUES (?, ?)", (title, redirect))
        elif text_el is not None:
            text = corpus.clean_wikitext(corpus.page_text(text_el))
            if con.execute("INSERT OR IGNORE INTO pages VALUES (?, ?, ?, ?)", (page_id, title, ns, text)).rowcount:
                con.execute("INSERT INTO pages_fts(rowid, title, text) VALUES (?, ?, ?)", (page_id, title, text))
                count += 1
    con.commit()
    con.close()
    tmp.replace(db_path)
    return count


def connect(file_path: str) -> sqlite3.Connection:
    """Read-only connection to the index for this data file, building it first if needed (once, behind a lock)."""
    db = index_path(file_path)
    if not db.exists():
        with _lock:
            if not db.exists():
                corpus.CACHE_DIR.mkdir(exist_ok=True)
                build(file_path, db)
    return sqlite3.connect(f"file:{db}?mode=ro", uri=True)


def fts_query(query: str) -> str:
    """Free text -> a valid FTS5 query: quoted substrings become phrases, every other word is OR'd (recall first, BM25 ranks)."""
    phrases = [" ".join(_WORD.findall(p)) for p in re.findall(r'"([^"]+)"', query)]
    words = [w for w in _WORD.findall(re.sub(r'"[^"]+"', " ", query)) if len(w) > 1]
    return " OR ".join(f'"{p}"' for p in phrases + words if p)


def search(con: sqlite3.Connection, query: str, k: int = 10) -> list[tuple[str, float, str]]:
    """Top-k (title, bm25 score, text); lower score = better match."""
    fts = fts_query(query)
    if not fts:
        return []
    return con.execute(
        "SELECT title, bm25(pages_fts, ?, 1.0) AS score, text FROM pages_fts WHERE pages_fts MATCH ? "
        "ORDER BY score LIMIT ?",
        (TITLE_WEIGHT, fts, k),
    ).fetchall()


def get_page(con: sqlite3.Connection, title: str) -> tuple[str, str] | None:
    """(title, text) by title, trying the exact spelling, a capitalised first letter, redirects, then case-insensitive."""
    for name in dict.fromkeys([title, title[:1].upper() + title[1:]]):
        row = con.execute("SELECT title, text FROM pages WHERE title = ?", (name,)).fetchone()
        if row:
            return row
        target = con.execute("SELECT target FROM redirects WHERE title = ?", (name,)).fetchone()
        if target:
            row = con.execute("SELECT title, text FROM pages WHERE title = ?", (target[0],)).fetchone()
            if row:
                return row
    return con.execute("SELECT title, text FROM pages WHERE title = ? COLLATE NOCASE", (title,)).fetchone()


if __name__ == "__main__":
    data_file = str(Path(__file__).resolve().parent.parent / "data" / "enwiki" / "enwiki-1gb.xml")
    start = time.time()
    con = connect(data_file)
    pages, redirects = con.execute("SELECT (SELECT count(*) FROM pages), (SELECT count(*) FROM redirects)").fetchone()
    size_mb = index_path(data_file).stat().st_size / 1e6
    print(f"{pages} pages, {redirects} redirects, {size_mb:.0f} MB, ready in {time.time() - start:.1f}s")
    if len(sys.argv) > 1:
        start = time.time()
        for title, score, text in search(con, sys.argv[1]):
            print(f"{score:8.2f}  {len(text):7,d}  {title}")
        print(f"query {time.time() - start:.3f}s")
