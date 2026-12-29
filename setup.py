#!/usr/bin/env python3
"""Check that the Wikipedia XML dump is in place. The dump is not stored in git."""
import sys
from pathlib import Path

XML_PATH = Path("data") / "enwiki" / "enwiki-1gb.xml"


def main() -> None:
    if not Path("src").is_dir() or not Path("data").is_dir():
        print("ERROR: run this script from the repository root")
        print("Expected: src/ and data/")
        sys.exit(1)

    if XML_PATH.exists():
        size_mb = XML_PATH.stat().st_size / (1024 * 1024)
        print(f"Found {XML_PATH} ({size_mb:.0f} MB)")
        return

    XML_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Missing {XML_PATH}")
    print("Place a MediaWiki export XML at that path, then re-run this script.")
    print("The file is large (~1 GB) and is git-ignored.")
    sys.exit(1)


if __name__ == "__main__":
    main()
