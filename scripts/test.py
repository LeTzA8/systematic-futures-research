"""Convenient, honest test commands.  Only ``full`` is a certification; the others are selections for speed.

    python scripts/test.py fast                 tier1 (pure logic) only
    python scripts/test.py integration [PATH..] tier1 + tier2 (synthetic DuckDB, Flask test client); optionally one area
    python scripts/test.py browser              tier3 (Playwright), one shared Chromium per process
    python scripts/test.py parallel [-n N]      tier1 + tier2 (not real_data) across N worker processes (default: see below)
    python scripts/test.py full                 the complete suite, serial, no deselection, nothing shared  <- the gate

    --guarded      run through scripts/guarded_pytest.py (refuses the default research database; for hosts without it)
    --profile P    resource profile for ``parallel`` (quiet | balanced | maximum); also lowers this process's priority
    ... anything after ``--`` goes to pytest unchanged

``parallel`` needs pytest-xdist (>= 3.2: it uses ``--dist worksteal`` because the heaviest tests are adjacent in one file and the default
``load`` scheduler hands the whole block to a single worker).  Its default worker count is deliberately small (quiet 2, balanced 4, maximum 8) because the
heavy tests are CPU-bound and CPU time is shared with whatever else the machine is doing; raise it only from a measurement.
Tests that need a writable database must not share one file between workers: under xdist each worker has its own process and its
own in-memory/tmp databases, and a harness that points tests at a shared on-disk database must give every worker its own copy
(``PYTEST_XDIST_WORKER`` names the worker).  ``full`` never uses xdist.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
WORKERS = {"quiet": 2, "balanced": 4, "maximum": 8}


def build(args: argparse.Namespace, rest: list[str]) -> list[str]:
    cmd = [sys.executable, str(ROOT / "scripts" / "guarded_pytest.py")] if args.guarded else [sys.executable, "-m", "pytest"]
    base = ["-p", "no:cacheprovider"]
    if args.command == "fast":
        return cmd + base + ["-m", "tier1"] + rest
    if args.command == "integration":
        return cmd + base + ["-m", "tier1 or tier2"] + (args.paths or []) + rest
    if args.command == "browser":
        return cmd + base + ["-m", "tier3", "--browser-reuse"] + rest
    if args.command == "parallel":
        workers = args.workers or WORKERS[args.profile]
        return cmd + base + ["-n", str(workers), "--dist", "worksteal", "-m", "(tier1 or tier2) and not real_data"] + rest
    if args.command == "full":
        return cmd + base + rest                      # the gate: serial, complete, nothing deselected or shared
    raise SystemExit(f"unknown command {args.command}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["fast", "integration", "browser", "parallel", "full"])
    parser.add_argument("paths", nargs="*", help="integration: restrict to these test paths")
    parser.add_argument("-n", "--workers", type=int, default=None)
    parser.add_argument("--profile", default="balanced", choices=list(WORKERS))
    parser.add_argument("--guarded", action="store_true")
    parser.add_argument("--print-only", action="store_true", help="print the command and exit")
    argv = sys.argv[1:]
    rest: list[str] = []
    if "--" in argv:
        split = argv.index("--")
        argv, rest = argv[:split], argv[split + 1:]
    args = parser.parse_args(argv)
    command = build(args, rest)
    print("+", " ".join(command), flush=True)
    if args.print_only:
        return 0
    if args.command == "parallel":
        from src.perf.priority import set_process_priority
        from src.perf.resources import get_profile
        print("  priority:", set_process_priority(get_profile(args.profile).worker_priority), flush=True)   # workers inherit it
    return subprocess.call(command, cwd=ROOT, env=os.environ.copy())


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    sys.exit(main())
