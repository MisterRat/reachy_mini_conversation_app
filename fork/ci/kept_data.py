#!/usr/bin/env python3
"""Fork check: everything the app can keep about people must be known and explained.

This fork keeps no transcripts, and every memory belongs to a person the user can
see and delete. When Pollen adds a feature that keeps something new (a memory
file, a conversation log), this check fails and names the file and line, so a
sync from upstream can never start keeping things without someone looking first.

It scans the app's code for the names of data files ("memory.v1.json") and for
the markers below. Each must be listed in ``kept_data.txt`` with what it holds.

    python fork/ci/kept_data.py            # check (exit 1 on anything new)
    python fork/ci/kept_data.py --list     # everything found and where
"""

import re
import sys
import argparse
from pathlib import Path
from collections import defaultdict


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src"
KNOWN_FILE = Path(__file__).with_name("kept_data.txt")
DATA_FILE = re.compile(
    r"""["'/]([A-Za-z0-9_.-]*\.(?:json|jsonl|log|db|sqlite3?|txt|md|csv|wav|npz|npy|pkl|parquet))["'}]"""
)
# Names Pollen uses for keeping conversations, wherever they appear.
MARKERS = re.compile(r"\b(dreamer|session_context|save_topics|note_topic|save_scene|recall_memor(?:y|ies))\b", re.I)


def find(source: Path) -> dict[str, list[str]]:
    """Return every data file name and marker in *source*, with where it is."""
    found: dict[str, list[str]] = defaultdict(list)
    for path in sorted(source.rglob("*.py")):
        rel = path.relative_to(source)
        if path.name == "local_first.py":
            continue  # the fork's own switches: it names what it turns off
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            names = DATA_FILE.findall(line) + [m.lower() for m in MARKERS.findall(line)]
            for name in names:
                found[name].append(f"{rel}:{number}")
    for name in {m.lower() for path in source.rglob("*.py") for m in MARKERS.findall(path.stem)}:
        found[name].append("(a file's name)")
    return found


def known(path: Path) -> dict[str, str]:
    """Return the reviewed names and what they hold."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            name, _, reason = line.partition(" ")
            if not reason.strip():
                raise SystemExit(f"{path.name}: {name} has no explanation")
            out[name] = reason.strip()
    return out


def main() -> int:
    """Compare what the code can keep with the reviewed list."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--list", action="store_true", help="show everything found")
    args = parser.parse_args()
    found, reviewed = find(SOURCE), known(KNOWN_FILE)
    if args.list:
        for name, places in sorted(found.items()):
            print(f"{name}: {', '.join(places)}")
        return 0
    new = {name: places for name, places in sorted(found.items()) if name not in reviewed}
    for name, places in new.items():
        print(f"NEW: {name} ({', '.join(places[:5])})")
    if new:
        print(
            "\nThe app may keep something it didn't before. Look at what it holds and for how long, switch it off by\n"
            "default if it keeps conversations or facts outside People Reachy knows, then list it in kept_data.txt."
        )
        return 1
    print(f"{len(found)} data files, all reviewed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
