"""Count the suite by tier and directory (collection only: nothing runs, no database is opened).

    python scripts/test_inventory.py            # table
    python scripts/test_inventory.py --json     # machine-readable
    python scripts/test_inventory.py --files    # per-file counts (find the files worth parallelising)
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402


class Collector:
    def __init__(self) -> None:
        self.rows: list[tuple[str, str]] = []

    def pytest_collection_modifyitems(self, session, config, items):
        for item in items:
            tier = next((m.name for m in item.iter_markers() if m.name in ("tier1", "tier2", "tier3")), "unclassified")
            self.rows.append((str(Path(str(item.fspath)).relative_to(ROOT)), tier))
            if item.get_closest_marker("real_data"):
                self.rows.append((str(Path(str(item.fspath)).relative_to(ROOT)), "real_data"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--files", action="store_true")
    args = parser.parse_args()
    collector = Collector()
    code = pytest.main(["--collect-only", "-qq", "-p", "no:cacheprovider", "-W", "ignore", str(ROOT / "tests")], plugins=[collector])
    if code not in (0, 5):
        return int(code)
    by_dir: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    by_file: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    total = collections.Counter()
    for path, tier in collector.rows:
        parts = Path(path).parts
        by_dir["/".join(parts[:2]) if len(parts) > 2 else parts[0]][tier] += 1
        by_file[path][tier] += 1
        total[tier] += 1
    if args.json:
        print(json.dumps({"total": total, "by_directory": by_dir, "by_file": by_file if args.files else None}, indent=2))
        return 0
    tiers = ("tier1", "tier2", "tier3")
    count = lambda c: sum(c[t] for t in tiers)           # noqa: E731 - real_data is a flag on a test, not another test
    print(f"\n{'directory':34s} " + " ".join(f"{t:>7s}" for t in tiers) + "   total  real_data")
    for directory, counts in sorted(by_dir.items()):
        print(f"{directory:34s} " + " ".join(f"{counts[t]:7d}" for t in tiers) + f"   {count(counts):5d}  {counts['real_data']:7d}")
    print(f"{'ALL':34s} " + " ".join(f"{total[t]:7d}" for t in tiers) + f"   {count(total):5d}  {total['real_data']:7d}")
    if args.files:
        print("\nlargest files:")
        for path, counts in sorted(by_file.items(), key=lambda kv: -count(kv[1]))[:25]:
            print(f"  {count(counts):4d}  {path}  {dict(counts)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
