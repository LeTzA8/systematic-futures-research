"""Command-line entry points for the data and research pipeline.

Replaces the historical multi-command C++ interface with clean, focused data commands:
  - build-bars: Ingests DBN archives, derives front contracts, aggregates, reconciles, and exports Parquet bars.
  - generate-setups: Runs the example signal over canonical bars and writes the canonical setup table.
  - build-research-db: Creates DuckDB SQL views over canonical bars and setups.
  - build-setup-features: Rebuilds the derived DuckDB `setup_features` table (entry-time research features).
  - search-combinations: Searches conjunctions of setup predicates against stored fixed-R results
    (discovery/confirmation split; reads stored rows only, never replays).
  - build-reverse-execution: Replays the reversed trade geometry under each execution penalty (additive
    reverse_slipped_fixed_r_results table; Reverse Prop Evaluation reads it).
  - inspect-setup: Queries a setup and displays its market context.
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, time, timedelta
import json
from pathlib import Path
import sys

# Ensure src/ is on sys.path for internal packages
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import pandas as pd


from .market_data.ingest import (
    apply_front_schedule,
    build_front_schedule,
    build_roll_sessions,
    inspect_source,
    read_outright_bars,
)
from .market_data.bars import (
    aggregate_seconds_to_minutes,
    export_canonical_bars,
    reconcile_minute_bars,
)
from .signals import export_canonical_setups, generate_example_setups
from .research_db import get_setup_context, init_research_db

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "v3_data_sources.json"
DATA_DIR = PROJECT_ROOT / "data"


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def cmd_build_bars(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    print(f"=== Building Canonical Bars (Resolution: {args.resolution}) ===")

    start_utc = pd.Timestamp(args.start_utc or config["sources"][args.resolution]["start_utc"])
    end_utc = pd.Timestamp(args.end_utc or config["sources"][args.resolution]["end_utc_exclusive"])
    source_path = PROJECT_ROOT / config["sources"][args.resolution]["path"]

    print(f"Source: {source_path}")
    print(f"Interval: [{start_utc}, {end_utc})")

    # Step 1: Read authoritative 1m bars for front schedule
    print("Reading authoritative 1m bars for front contract scheduling...")
    source_1m = PROJECT_ROOT / config["sources"]["1m"]["path"]
    raw_1m = read_outright_bars(
        source_1m,
        expected_schema="ohlcv-1m",
        start_utc=start_utc,
        end_utc=end_utc,
    )
    schedule = build_front_schedule(raw_1m)
    print(f"Front schedule computed: {len(schedule)} contract-date selections.")

    if args.resolution == "1m":
        front_bars = apply_front_schedule(raw_1m, schedule)
        written = export_canonical_bars(front_bars, "1m", DATA_DIR / "bars")
        print(f"Exported {len(written)} canonical 1m Parquet files.")
    elif args.resolution == "1s":
        print("Reading 1s outright bars...")
        raw_1s = read_outright_bars(
            source_path,
            expected_schema="ohlcv-1s",
            start_utc=start_utc,
            end_utc=end_utc,
        )
        front_1s = apply_front_schedule(raw_1s, schedule)
        written = export_canonical_bars(front_1s, "1s", DATA_DIR / "bars")
        print(f"Exported {len(written)} canonical 1s Parquet files.")

        # Reconcile 1s against 1m
        print("Running independent 1s->1m aggregation and reconciliation...")
        derived_1m = aggregate_seconds_to_minutes(front_1s)
        front_1m = apply_front_schedule(raw_1m, schedule)
        reconcile_report = reconcile_minute_bars(front_1m, derived_1m)
        print(f"Reconciliation passed: {reconcile_report['passed']}")
        if not reconcile_report["passed"]:
            print(f"Reconciliation details: {reconcile_report}")
            return 1

    return 0


def cmd_generate_setups(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    print("=== Running example signal ===")

    start_date = date.fromisoformat(args.start_date) if args.start_date else None
    end_date = date.fromisoformat(args.end_date) if args.end_date else None

    # Load canonical 1m bars
    # If reading directly from DBN:
    source_1m = PROJECT_ROOT / config["sources"]["1m"]["path"]
    start_utc = pd.Timestamp(args.start_utc or "1970-01-01T00:00:00Z")
    end_utc = pd.Timestamp(args.end_utc or "2100-01-01T00:00:00Z")

    print(f"Loading 1m bars across [{start_utc}, {end_utc})...")
    raw_1m = read_outright_bars(
        source_1m,
        expected_schema="ohlcv-1m",
        start_utc=start_utc,
        end_utc=end_utc,
    )
    schedule = build_front_schedule(raw_1m)
    front_1m = apply_front_schedule(raw_1m, schedule)
    roll_sessions = build_roll_sessions(front_1m)

    print("Generating setups...")
    setups, report = generate_example_setups(
        front_1m,
        roll_sessions,
        start_date=start_date,
        end_date=end_date,
    )
    print(f"Setups written: {report['accepted_setups']}")

    out_path = Path(args.output or DATA_DIR / "setups" / "canonical_setups.parquet")
    saved_path = export_canonical_setups(setups, out_path)
    print(f"Wrote canonical setups dataset to {saved_path}")
    return 0


def cmd_build_research_db(args: argparse.Namespace) -> int:
    print("=== Initializing DuckDB Research Layer ===")
    con = init_research_db(args.db_path or DATA_DIR / "research.duckdb")
    tables = con.execute("SHOW TABLES").fetchall()
    print("Available tables / views:")
    for t in tables:
        count = con.execute(f"SELECT COUNT(*) FROM {t[0]}").fetchone()[0]
        print(f"  - {t[0]}: {count:,} rows")
    return 0


def cmd_build_setup_features(args: argparse.Namespace) -> int:
    from .research.setup_features import main as setup_features_main

    argv = ["--check" if args.check else "--rebuild"]
    if args.db_path:
        argv += ["--db-path", str(args.db_path)]
    if args.allow_validation_failures:
        argv.append("--allow-validation-failures")
    if args.report_json:
        argv += ["--report-json", args.report_json]
    return setup_features_main(argv)


def cmd_search_combinations(args: argparse.Namespace) -> int:
    from .research.combination_search import run_cli

    return run_cli(args)


def cmd_build_reverse_execution(args: argparse.Namespace) -> int:
    """Replay the REVERSED trade geometry under each execution penalty (additive table).

    Prop Evaluation sizes and settles every trade from fee- and penalty-adjusted dollars.  Original trades have
    stored penalty outcomes (``slipped_fixed_r_results``); Reverse trades need the same, produced by the same
    replay engine on the mirrored geometry.  Writes only ``reverse_slipped_fixed_r_results``.
    """
    import time

    from .replay.results import REVERSE_SLIPPED_TABLE, batch_run_slipped_fixed_r
    from .replay.slippage import get_slippage_profile

    profiles = [get_slippage_profile(name).name for name in args.profiles]
    if "zero" in profiles:
        print("The zero penalty is the stored reverse_fixed_r_results itself; nothing to generate for it.")
        profiles = [name for name in profiles if name != "zero"]
    if not profiles:
        return 0
    db_path = args.db_path or DATA_DIR / "research.duckdb"
    con = init_research_db(db_path)
    reverse_targets = {
        float(row[0]) for row in con.execute("SELECT DISTINCT target_r FROM reverse_fixed_r_results").fetchall()
    }
    missing = [target for target in args.target_r if not any(abs(target - known) < 1e-4 for known in reverse_targets)]
    if missing:
        print(
            f"No stored Reverse fixed-R outcomes for target(s) {missing} "
            f"(available: {sorted(reverse_targets)}); Reverse replay is not synthesised here."
        )
        return 2
    print(f"=== Reverse execution-penalty replay: targets {args.target_r}, profiles {profiles} ===")
    started = time.perf_counter()
    last = {"pct": -1}

    def progress(done: int, total: int) -> None:
        pct = int(done / total * 100) if total else 100
        if pct != last["pct"] and pct % 10 == 0:
            last["pct"] = pct
            print(f"  {pct:3d}% ({done:,} / {total:,})", flush=True)

    batch_run_slipped_fixed_r(
        con, target_rs=args.target_r, slippage_profiles=profiles, resolution=args.resolution,
        persist=not args.check, direction_mode="reverse", progress_callback=progress,
    )
    elapsed = time.perf_counter() - started
    if args.check:
        print(f"--check: replayed in {elapsed:.0f}s, nothing written.")
        return 0
    rows = con.execute(
        f"SELECT target_r, slippage_profile, count(*) FROM {REVERSE_SLIPPED_TABLE} GROUP BY 1, 2 ORDER BY 1, 2"
    ).fetchall()
    print(f"Done in {elapsed:.0f}s. {REVERSE_SLIPPED_TABLE}:")
    for target_r, profile, count in rows:
        print(f"  target {target_r:g}R · {profile}: {count:,} rows")
    return 0


def cmd_inspect_setup(args: argparse.Namespace) -> int:
    con = init_research_db(DATA_DIR / "research.duckdb")
    context = get_setup_context(
        con,
        args.setup_id,
        lookback_minutes=args.lookback,
        lookforward_minutes=args.lookforward,
        resolution=args.resolution,
    )
    setup = context["setup"]
    print(f"=== Setup {setup['setup_id']} ===")
    print(f"Date: {setup['session_date']} | Side: {setup['side']} | Instrument: {setup['instrument']}")
    print(f"Signal Time: {setup['signal_ts']} | Confirm Time: {setup['confirm_ts']}")
    print(f"Entry Price: {setup['entry_price']} | Stop Price: {setup['structural_stop_price']} | Risk: {setup['risk_points']} pts")
    print(f"NQ Bars in Window: {len(context['nq_bars'])} | ES Bars in Window: {len(context['es_bars'])}")
    return 0


def main(argv: list[str] | None = None) -> int:

    parser = argparse.ArgumentParser(description="Databento ingest and research pipeline CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # build-bars
    p_bars = subparsers.add_parser("build-bars", help="Ingest DBN and export canonical Parquet bars")
    p_bars.add_argument("--resolution", choices=["1m", "1s"], default="1m")
    p_bars.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    p_bars.add_argument("--start-utc", default=None)
    p_bars.add_argument("--end-utc", default=None)
    p_bars.set_defaults(func=cmd_build_bars)

    # generate-setups
    p_generate = subparsers.add_parser("generate-setups", help="Run the example signal and emit canonical setups")
    p_generate.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    p_generate.add_argument("--start-date", default=None)
    p_generate.add_argument("--end-date", default=None)
    p_generate.add_argument("--start-utc", default=None)
    p_generate.add_argument("--end-utc", default=None)
    p_generate.add_argument("--output", default=None)
    p_generate.set_defaults(func=cmd_generate_setups)

    # build-research-db
    p_db = subparsers.add_parser("build-research-db", help="Initialize DuckDB research layer views")
    p_db.add_argument("--db-path", default=None)
    p_db.set_defaults(func=cmd_build_research_db)

    # build-setup-features
    p_features = subparsers.add_parser(
        "build-setup-features",
        help="Rebuild the derived setup_features table from canonical setups + 1m bars",
    )
    p_features.add_argument("--check", action="store_true", help="Build and validate only; write nothing")
    p_features.add_argument("--db-path", default=None)
    p_features.add_argument("--allow-validation-failures", action="store_true")
    p_features.add_argument("--report-json", default=None)
    p_features.set_defaults(func=cmd_build_setup_features)

    # search-combinations
    from .research.combination_search import add_cli_arguments

    p_combos = subparsers.add_parser(
        "search-combinations",
        help="Search predicate combinations against stored fixed-R results (discovery / confirmation)",
    )
    add_cli_arguments(p_combos)
    p_combos.set_defaults(func=cmd_search_combinations)

    p_rev = subparsers.add_parser(
        "build-reverse-execution",
        help="Replay reversed trades under each execution penalty (Reverse Prop Evaluation needs this)",
    )
    p_rev.add_argument("--target-r", type=float, nargs="+", default=[2.0], help="Targets to replay (default: 2.0)")
    p_rev.add_argument(
        "--profiles", nargs="+", default=["light", "moderate", "heavy", "stress"],
        help="Execution-penalty profiles (default: light moderate heavy stress)",
    )
    p_rev.add_argument("--resolution", choices=["1m", "1s"], default="1m")
    p_rev.add_argument("--check", action="store_true", help="Replay and report only; write nothing")
    p_rev.add_argument("--db-path", default=None, help="Target DuckDB database path")
    p_rev.set_defaults(func=cmd_build_reverse_execution)

    # inspect-setup
    p_inspect = subparsers.add_parser("inspect-setup", help="Inspect a setup and its surrounding bars")
    p_inspect.add_argument("setup_id")
    p_inspect.add_argument("--lookback", type=int, default=30)
    p_inspect.add_argument("--lookforward", type=int, default=120)
    p_inspect.add_argument("--resolution", choices=["1m", "1s"], default="1m")
    p_inspect.set_defaults(func=cmd_inspect_setup)

    args = parser.parse_args(argv)
    return args.func(args)



if __name__ == "__main__":
    sys.exit(main())
