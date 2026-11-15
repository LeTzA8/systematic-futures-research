"""``v_all_execution_outcomes``: concurrent requests must never replace the same view at the same time.

Every Research request that loads stored execution results used to run ``CREATE OR REPLACE VIEW
v_all_execution_outcomes`` through ``init_slipped_results_table``.  The dashboard shares one DuckDB connection between
threads (a cursor per request), so two overlapping requests altered the same catalog entry in two transactions and
DuckDB aborted one of them with ``Catalog write-write conflict on alter`` -- an HTTP 500 on the candidate page.

These tests use synthetic in-memory / temporary DuckDB databases only.  The overlap is forced, not hoped for (see
``tests/duckdb_race.py``): code that issues the DDL concurrently collides every time.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from src.replay import results as replay_results
from src.replay.results import init_slipped_results_table, load_slipped_results, save_slipped_results
from tests.duckdb_race import CollisionProbe, DDL_STATEMENT, ProbedCursor, run_concurrently

VIEW = "v_all_execution_outcomes"

# The view exactly as it was defined before the fix.  Pinned verbatim so the fix cannot change what the view returns.
ORIGINAL_VIEW_DDL = """
        CREATE OR REPLACE VIEW v_all_execution_outcomes AS
        SELECT
            setup_id, policy_name, target_r, 'zero' AS slippage_profile,
            execution_model_version, resolution, side, instrument,
            signal_entry_reference, order_creation_ts, fill_time, fill_price,
            fill_price AS raw_fill_price, structural_stop_price,
            structural_stop_price AS stop_trigger_price,
            target_price AS target_trigger_price,
            risk_points, risk_ticks, target_distance_ticks, effective_target_r, target_price,
            outcome, exit_time, exit_price, exit_reason, bars_examined,
            0 AS entry_slippage_ticks, 0 AS stop_slippage_ticks, 0 AS target_slippage_ticks,
            evaluated_at
        FROM fixed_r_results
        UNION ALL
        SELECT
            setup_id, policy_name, target_r, slippage_profile,
            execution_model_version, resolution, side, instrument,
            signal_entry_reference, order_creation_ts, fill_time, fill_price,
            raw_fill_price, structural_stop_price, stop_trigger_price, target_trigger_price,
            risk_points, risk_ticks, target_distance_ticks, effective_target_r, target_price,
            outcome, exit_time, exit_price, exit_reason, bars_examined,
            entry_slippage_ticks, stop_slippage_ticks, target_slippage_ticks,
            evaluated_at
        FROM slipped_fixed_r_results;
"""

THREADS = 6


def _view_sql(con) -> str | None:
    row = con.execute("SELECT sql FROM duckdb_views() WHERE view_name = ? AND NOT internal", [VIEW]).fetchone()
    return row[0] if row else None


def _relations(con) -> set[str]:
    return {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}


def _insert_rows(con, *, tag: str = "A") -> None:
    """Two gross rows and two penalty rows, distinguishable by ``tag`` so databases can be told apart."""
    for table, profile in (("fixed_r_results", None), ("slipped_fixed_r_results", "moderate")):
        cols = "setup_id, policy_name, target_r, execution_model_version, resolution, side, instrument, " \
               "signal_entry_reference, order_creation_ts, structural_stop_price, outcome, bars_examined"
        for i, outcome in enumerate(("WIN", "LOSS")):
            values = (f"'{tag}-{i}', 'FixedR', 2.0, 'v1', '1m', 'buy', 'NQ', 100.0, "
                      f"TIMESTAMPTZ '2020-01-0{i + 2} 14:30:00+00', 95.0, '{outcome}', 5")
            if profile is None:
                con.execute(f"INSERT INTO {table} ({cols}) VALUES ({values})")
            else:
                con.execute(f"INSERT INTO {table} (slippage_profile, {cols}) VALUES ('{profile}', {values})")


@pytest.fixture
def fresh():
    """An empty database: no results tables, no view."""
    con = duckdb.connect(":memory:")
    yield con
    con.close()


@pytest.fixture
def warm():
    """A database that has already been initialised once, holding rows."""
    con = duckdb.connect(":memory:")
    init_slipped_results_table(con)
    _insert_rows(con)
    yield con
    con.close()


def _initialise_concurrently(con, probe: CollisionProbe, *, workers: int = THREADS):
    cursors = [probe.wrap(con.cursor()) for _ in range(workers)]
    return run_concurrently([lambda c=c: init_slipped_results_table(c) for c in cursors])


def _assert_no_errors(outcomes) -> None:
    assert [error for _, error in outcomes if error is not None] == []


# ---------------------------------------------------------------------------
# The harness itself: unprotected concurrent replacement of one view really does conflict
# ---------------------------------------------------------------------------


def test_harness_forces_the_conflict_the_dashboard_hit(fresh):
    """Sanity check of the experiment, independent of the application code: two transactions replacing the same
    view collide with exactly the error the candidate page reported."""
    fresh.execute("CREATE TABLE t (a INTEGER)")
    fresh.execute("CREATE VIEW v_all_execution_outcomes AS SELECT a FROM t")
    probe = CollisionProbe(parties=2)
    cursors = [probe.wrap(fresh.cursor()) for _ in range(2)]
    ddl = "CREATE OR REPLACE VIEW v_all_execution_outcomes AS SELECT a FROM t"
    outcomes = run_concurrently([lambda c=c: c.execute(ddl) for c in cursors])
    errors = [e for _, e in outcomes if e is not None]
    assert len(errors) == 1 and "Catalog write-write conflict on alter" in str(errors[0])
    assert "v_all_execution_outcomes" in str(errors[0])


# ---------------------------------------------------------------------------
# The fix: concurrent requests, first initialisation and warm databases
# ---------------------------------------------------------------------------


def test_concurrent_first_initialisation_replaces_the_view_exactly_once(fresh):
    probe = CollisionProbe(parties=THREADS, hold_seconds=0.5)
    outcomes = _initialise_concurrently(fresh, probe)
    _assert_no_errors(outcomes)
    assert probe.conflicts == []
    assert probe.attempts == 1, "only one request may run the view DDL; the rest must find it already in place"
    assert {"fixed_r_results", "slipped_fixed_r_results", VIEW} <= _relations(fresh)


def test_warm_database_readers_issue_no_catalog_writes(warm):
    probe = CollisionProbe(parties=THREADS, hold_seconds=0.2)
    cursors = [probe.wrap(warm.cursor()) for _ in range(THREADS)]
    outcomes = run_concurrently([lambda c=c: load_slipped_results(c, slippage_profile="moderate") for c in cursors])
    _assert_no_errors(outcomes)
    assert probe.attempts == 0 and probe.conflicts == []
    assert probe.ddl_statements() == [], "an ordinary read must not write to the catalog"


def test_a_single_reader_on_a_warm_database_writes_nothing(warm):
    before = _view_sql(warm)
    probe = CollisionProbe()
    load_slipped_results(probe.wrap(warm.cursor()), slippage_profile="zero")
    load_slipped_results(probe.wrap(warm.cursor()), slippage_profile="light")
    assert probe.ddl_statements() == []
    assert _view_sql(warm) == before


def test_readers_never_see_the_view_missing_while_a_stale_one_is_being_replaced(warm):
    """Replacing a stale definition happens in one transaction: concurrent readers keep using the old definition
    until it commits, and every reader gets the same, complete answer."""
    warm.execute("CREATE OR REPLACE VIEW v_all_execution_outcomes AS SELECT setup_id FROM fixed_r_results")
    expected_rows = 2  # one gross + zero-penalty row per tag index is exposed through the stale view
    probe = CollisionProbe(parties=THREADS, hold_seconds=0.3)
    cursors = [probe.wrap(warm.cursor()) for _ in range(THREADS)]

    def read(c):
        return c.execute(f"SELECT count(*) FROM {VIEW}").fetchone()[0]

    workers = [lambda c=cursors[0]: init_slipped_results_table(c)]
    workers += [lambda c=c: [read(c) for _ in range(20)] for c in cursors[1:]]
    outcomes = run_concurrently(workers)
    _assert_no_errors(outcomes)
    seen = {n for result, _ in outcomes[1:] for n in result}
    assert seen <= {expected_rows, 2 * expected_rows}, f"readers observed an impossible row count: {seen}"
    assert probe.attempts == 1


def test_connections_opened_separately_to_one_database_file_do_not_conflict(tmp_path: Path):
    path = tmp_path / "research.duckdb"
    connections = [duckdb.connect(str(path)) for _ in range(THREADS)]
    try:
        probe = CollisionProbe(parties=THREADS, hold_seconds=0.5)
        outcomes = run_concurrently([lambda c=c: init_slipped_results_table(probe.wrap(c)) for c in connections])
        _assert_no_errors(outcomes)
        assert probe.attempts == 1 and probe.conflicts == []
        assert _view_sql(connections[0]) is not None
    finally:
        for c in connections:
            c.close()


def test_shared_connection_cursors_across_many_rounds(warm):
    """The dashboard's pattern: one connection, a fresh cursor per request, many overlapping requests."""
    probe = CollisionProbe(parties=THREADS, hold_seconds=0.05)
    for _ in range(5):
        warm.execute(f"DROP VIEW IF EXISTS {VIEW}")
        outcomes = _initialise_concurrently(warm, probe)
        _assert_no_errors(outcomes)
    assert probe.conflicts == [] and probe.attempts == 5
    assert _view_sql(warm) is not None


# ---------------------------------------------------------------------------
# Missing, stale and unchanged definitions
# ---------------------------------------------------------------------------


def test_missing_view_is_recreated_once_and_then_left_alone(warm):
    warm.execute(f"DROP VIEW {VIEW}")
    probe = CollisionProbe(hold_seconds=0.0)
    init_slipped_results_table(probe.wrap(warm.cursor()))
    assert _view_sql(warm) is not None and probe.attempts == 1
    init_slipped_results_table(probe.wrap(warm.cursor()))
    assert probe.attempts == 1


@pytest.mark.parametrize("stale", [
    "SELECT setup_id FROM fixed_r_results",                                   # an older, narrower contract
    "SELECT * FROM fixed_r_results",                                          # drops the penalty rows entirely
    "SELECT 1 AS setup_id",                                                   # unrelated definition
])
def test_stale_definition_is_replaced_with_the_current_one(warm, stale):
    warm.execute(f"CREATE OR REPLACE VIEW {VIEW} AS {stale}")
    probe = CollisionProbe(hold_seconds=0.0)
    init_slipped_results_table(probe.wrap(warm.cursor()))
    assert probe.attempts == 1
    assert _view_sql(warm) == _reference_view_sql()
    init_slipped_results_table(probe.wrap(warm.cursor()))
    assert probe.attempts == 1, "the replaced definition is current, so it must not be replaced again"


def _reference_view_sql() -> str:
    """The stored definition produced by the pre-fix DDL on an identical schema."""
    ref = duckdb.connect(":memory:")
    try:
        replay_results.init_results_table(ref)
        ref.execute(f"CREATE TABLE slipped_fixed_r_results ({replay_results._SLIPPED_COLUMNS_SQL}"
                    f"{replay_results._SLIPPED_PRIMARY_KEY_SQL})")
        ref.execute(ORIGINAL_VIEW_DDL)
        return _view_sql(ref)
    finally:
        ref.close()


def test_view_definition_is_exactly_the_pre_fix_definition(fresh):
    init_slipped_results_table(fresh)
    assert _view_sql(fresh) == _reference_view_sql()


def test_view_columns_and_rows_are_identical_to_the_pre_fix_view(warm):
    _insert_rows(warm, tag="B")
    reference = duckdb.connect(":memory:")
    try:
        replay_results.init_results_table(reference)
        reference.execute(f"CREATE TABLE slipped_fixed_r_results ({replay_results._SLIPPED_COLUMNS_SQL}"
                          f"{replay_results._SLIPPED_PRIMARY_KEY_SQL})")
        reference.execute(ORIGINAL_VIEW_DDL)
        _insert_rows(reference)
        _insert_rows(reference, tag="B")
        query = f"SELECT * FROM {VIEW} ORDER BY setup_id, slippage_profile"
        got, want = warm.execute(query).df(), reference.execute(query).df()
        assert list(got.columns) == list(want.columns)
        assert list(got.dtypes) == list(want.dtypes)
        got = got.drop(columns="evaluated_at").reset_index(drop=True)
        want = want.drop(columns="evaluated_at").reset_index(drop=True)
        pd.testing.assert_frame_equal(got, want)
        assert len(got) == 8
    finally:
        reference.close()


# ---------------------------------------------------------------------------
# Failure, recovery and transaction hygiene
# ---------------------------------------------------------------------------


class _FailOnce(ProbedCursor):
    """Fails the first view replacement the way a real DDL error would, then behaves normally."""

    failed = False

    def execute(self, query, *args, **kwargs):
        if self._probe.pattern.search(query) and not type(self).failed:
            type(self).failed = True
            raise duckdb.Error("injected initialisation failure")
        return super().execute(query, *args, **kwargs)


def test_failed_initialisation_is_reported_then_recovers_without_deadlock(fresh):
    _FailOnce.failed = False
    probe = CollisionProbe(hold_seconds=0.0)
    with pytest.raises(duckdb.Error, match="injected initialisation failure"):
        init_slipped_results_table(_FailOnce(fresh.cursor(), probe))      # never swallowed, never an empty result
    # The failure must not leave the serialising lock held or the cursor inside a transaction.
    outcomes = run_concurrently([lambda: init_slipped_results_table(probe.wrap(fresh.cursor())) for _ in range(3)], timeout=20)
    _assert_no_errors(outcomes)
    assert _view_sql(fresh) == _reference_view_sql()


def test_cursors_are_left_outside_any_transaction(fresh, warm):
    for con in (fresh, warm):
        cur = con.cursor()
        init_slipped_results_table(cur)
        cur.execute("BEGIN TRANSACTION")      # raises if the previous call left a transaction open
        cur.execute("ROLLBACK")
    probe = CollisionProbe(hold_seconds=0.0)
    cur = probe.wrap(fresh.cursor())
    fresh.execute(f"DROP VIEW {VIEW}")
    init_slipped_results_table(cur)
    cur.execute("BEGIN TRANSACTION")
    cur.execute("ROLLBACK")


def test_read_only_connection_keeps_working_when_the_view_is_current(tmp_path: Path):
    path = tmp_path / "ro.duckdb"
    writer = duckdb.connect(str(path))
    init_slipped_results_table(writer)
    _insert_rows(writer)
    writer.close()
    reader = duckdb.connect(str(path), read_only=True)
    try:
        # Previously this raised ("Cannot execute statement of type CREATE on database ... read-only").
        assert len(load_slipped_results(reader, slippage_profile="moderate")) == 2
    finally:
        reader.close()


def test_read_only_connection_with_a_missing_view_still_fails_loudly(tmp_path: Path):
    path = tmp_path / "ro_missing.duckdb"
    writer = duckdb.connect(str(path))
    init_slipped_results_table(writer)
    writer.execute(f"DROP VIEW {VIEW}")
    writer.close()
    reader = duckdb.connect(str(path), read_only=True)
    try:
        with pytest.raises(duckdb.Error):
            load_slipped_results(reader, slippage_profile="moderate")
    finally:
        reader.close()


# ---------------------------------------------------------------------------
# Stable results and database isolation
# ---------------------------------------------------------------------------


def test_results_are_identical_under_concurrency(warm):
    expected = {p: load_slipped_results(warm.cursor(), slippage_profile=p) for p in ("zero", "moderate")}
    cursors = [warm.cursor() for _ in range(THREADS * 2)]
    profiles = ["zero", "moderate"] * THREADS
    outcomes = run_concurrently([lambda c=c, p=p: load_slipped_results(c, slippage_profile=p) for c, p in zip(cursors, profiles)])
    _assert_no_errors(outcomes)
    for (frame, _), profile in zip(outcomes, profiles):
        pd.testing.assert_frame_equal(frame.drop(columns="evaluated_at"), expected[profile].drop(columns="evaluated_at"))


def test_separate_databases_never_share_view_state():
    a, b = duckdb.connect(":memory:"), duckdb.connect(":memory:")
    try:
        init_slipped_results_table(a)
        _insert_rows(a, tag="A")
        assert VIEW not in _relations(b), "initialising one database must not touch another"
        init_slipped_results_table(b)
        _insert_rows(b, tag="B")
        a.execute(f"DROP VIEW {VIEW}")
        assert VIEW in _relations(b)
        init_slipped_results_table(a)
        ids_a = {r[0] for r in a.execute(f"SELECT setup_id FROM {VIEW}").fetchall()}
        ids_b = {r[0] for r in b.execute(f"SELECT setup_id FROM {VIEW}").fetchall()}
        assert ids_a and ids_b and all(i.startswith("A-") for i in ids_a) and all(i.startswith("B-") for i in ids_b)
    finally:
        a.close()
        b.close()


def test_the_view_refers_to_no_external_files(fresh):
    """The view reads two ordinary tables of its own database; nothing in it can point at another database's files."""
    init_slipped_results_table(fresh)
    sql = _view_sql(fresh).lower()
    assert "read_parquet" not in sql and "parquet" not in sql and not re.search(r"\.duckdb|attach", sql)


def test_saving_penalty_results_still_works_and_is_visible_through_the_view(fresh):
    from src.replay.fixed_r import FixedROutcome

    ts = pd.Timestamp("2020-01-02 14:30", tz="UTC")
    outcome = FixedROutcome(
        setup_id="S-1", policy_name="FixedR", target_r=2.0, execution_model_version="v1", resolution="1m", side="buy",
        instrument="NQ", signal_entry_reference=100.0, order_creation_ts=ts, fill_time=ts, fill_price=100.0,
        structural_stop_price=95.0, risk_points=5.0, risk_ticks=20, target_distance_ticks=40, effective_target_r=2.0,
        target_price=110.0, outcome="WIN", exit_time=ts + pd.Timedelta(minutes=5), exit_price=110.0, exit_reason="WIN",
        bars_examined=5, slippage_profile_name="moderate",
    )
    save_slipped_results(fresh, [outcome])
    rows = fresh.execute(f"SELECT setup_id, slippage_profile FROM {VIEW}").fetchall()
    assert rows == [("S-1", "moderate")]
    # The statement log on a second call shows nothing but reads.
    probe = CollisionProbe()
    load_slipped_results(probe.wrap(fresh.cursor()), slippage_profile="moderate")
    assert [s for s in probe.statements if DDL_STATEMENT.match(s)] == []


def test_lock_is_released_after_every_initialisation(fresh):
    init_slipped_results_table(fresh)
    fresh.execute(f"DROP VIEW {VIEW}")
    done = threading.Event()

    def again():
        init_slipped_results_table(fresh.cursor())
        done.set()

    thread = threading.Thread(target=again, daemon=True)
    thread.start()
    assert done.wait(10), "initialisation hung: the serialising lock was not released"
