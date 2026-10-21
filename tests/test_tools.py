import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import index  # noqa: E402
import tools  # noqa: E402

NS = "http://www.mediawiki.org/xml/export-0.11/"
PAGES = {
    "Glass Harbor": "Glass Harbor is a town on the [[Mirror Coast]]. Population 4,200. Founded in 1712 by Ada Vell.",
    "Mirror Coast": "The Mirror Coast is a shoreline known for [[Glass Harbor]] and its silver sand.",
    "Ada Vell": "Ada Vell (1680-1750) was a navigator who founded [[Glass Harbor|the harbor town]].",
}


def write_dump(path: Path) -> str:
    def page(pid, title, text):
        return (f"<page><title>{title}</title><ns>0</ns><id>{pid}</id>"
                f"<revision><id>{pid}</id><text>{text}</text></revision></page>")

    body = "".join(page(i + 1, t, x) for i, (t, x) in enumerate(PAGES.items()))
    body += '<page><title>Harbor of Glass</title><ns>0</ns><id>99</id><redirect title="Glass Harbor" /></page>'
    path.write_text(f'<mediawiki xmlns="{NS}">{body}</mediawiki>')
    return str(path)


def test_index_search_read_and_redirect(tmp_path, monkeypatch):
    monkeypatch.setattr(index.corpus, "CACHE_DIR", tmp_path)
    dump = write_dump(tmp_path / "mini.xml")
    con = index.connect(dump)
    assert [t for t, _, _ in index.search(con, "silver sand shoreline")][0] == "Mirror Coast"
    assert index.get_page(con, "Harbor of Glass")[0] == "Glass Harbor"  # redirect followed
    assert index.get_page(con, "glass harbor")[0] == "Glass Harbor"  # case-insensitive fallback
    assert index.fts_query('"Glass Harbor" founded by?') == '"Glass Harbor" OR "founded" OR "by"'


def test_tools_return_text_and_record_what_was_shown(tmp_path, monkeypatch):
    monkeypatch.setattr(index.corpus, "CACHE_DIR", tmp_path)
    dump = write_dump(tmp_path / "mini.xml")
    seen: dict[str, str] = {}
    out = tools.run_tool("search", {"query": "Who founded Glass Harbor?"}, dump, seen)
    assert out.startswith("1. Glass Harbor") and "Glass Harbor" in seen
    out = tools.run_tool("read", {"title": "Harbor of Glass", "focus": "founded"}, dump, seen)
    assert "Ada Vell" in out and "Founded in 1712" in seen["Glass Harbor"]
    assert tools.run_tool("grep", {"pattern": "4,200"}, dump, seen).startswith("1 occurrences in 1 articles")
    assert tools.run_tool("citations", {"title": "Glass Harbor"}, dump, seen).startswith("2 articles link to")
    assert tools.run_tool("read", {"title": "Nowhere", "focus": ""}, dump, seen).startswith("No article titled")
    assert tools.run_tool("bogus", {}, dump, seen).startswith("Unknown tool")
