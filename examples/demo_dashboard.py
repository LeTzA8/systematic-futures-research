"""Serve the research dashboard over a small SYNTHETIC research population.

No market data and no private files are read.  The population comes from ``tests/combination_fixtures.py``: random
setups with randomly drawn outcomes (win probability rises slightly with risk size, so the rankings are not pure noise).
It exists to show the Research pages working end to end; the numbers mean nothing about markets.

    python -m examples.demo_dashboard              # http://127.0.0.1:5000/research
    python -m examples.demo_dashboard --port 5055

What is real: the combination search, the discovery/confirmation split, the Pareto selection and the dashboard code.
What is not: every setup, outcome and statistic.  Pages that need bars (setup charts, replay) have no data here.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import duckdb

import src.dashboard.app as dashboard_app
from src.research.combination_search import SearchConfig, run_search
from tests.combination_fixtures import build_combination_db, synthetic_combination_rows

DEMO_SEARCH = SearchConfig(
    target_r=2.0,
    discovery_end="2018-12-31",
    max_depth=2,
    min_total=60,
    min_decided=40,
    min_retained_pct=1.0,
    top_k=10,
)


def build_demo_database(path: Path) -> duckdb.DuckDBPyConnection:
    """A DuckDB file holding the synthetic population and one stored combination-search run."""
    con = duckdb.connect(str(path))
    build_combination_db(synthetic_combination_rows(), target_rs=(2.0,), con=con)
    run_search(con, DEMO_SEARCH, persist=True)
    return con


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix="backtest-demo-") as folder:
        con = build_demo_database(Path(folder) / "demo.duckdb")
        dashboard_app._db_con = con
        print(f"Synthetic demo database built in {folder} (deleted on exit).")
        print(f"Open http://127.0.0.1:{args.port}/research  (Ctrl+C to stop)")
        dashboard_app.app.run(host="127.0.0.1", port=args.port, debug=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
