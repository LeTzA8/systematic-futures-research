from __future__ import annotations

import duckdb
import pytest

from src.research.feature_catalog import Deployability, feature_catalog, validate_catalog
from src.research.setup_definitions import (
    Predicate,
    SetupDefinition,
    canonicalize_predicates,
    current_setup_definition,
    init_setup_definition_tables,
    load_setup_definition,
    matching_opportunity_page,
    parity_report,
    save_setup_definition,
)
from src.research_db import create_setups_sequenced_view


@pytest.fixture
def con():
    connection = duckdb.connect(":memory:")
    connection.execute("""
        CREATE TABLE setups (
            setup_id VARCHAR, session_date DATE, side VARCHAR, instrument VARCHAR,
            signal_ts TIMESTAMP, confirm_ts TIMESTAMP, order_creation_ts TIMESTAMP,
            stop_ticks INTEGER, risk_ticks INTEGER
        )
    """)
    connection.execute("""
        INSERT INTO setups VALUES
        ('S2', DATE '2024-01-02', 'buy', 'NQ', TIMESTAMP '2024-01-02 14:31:00', TIMESTAMP '2024-01-02 14:31:00', TIMESTAMP '2024-01-02 14:32:00', 100, 20),
        ('S1', DATE '2024-01-02', 'sell', 'ES', TIMESTAMP '2024-01-02 14:30:00', TIMESTAMP '2024-01-02 14:30:00', TIMESTAMP '2024-01-02 14:31:00', 200, 16),
        ('S3', DATE '2024-01-03', 'buy', 'NQ', TIMESTAMP '2024-01-03 14:30:00', TIMESTAMP '2024-01-03 14:31:00', TIMESTAMP '2024-01-03 14:32:00', 300, 12)
    """)
    create_setups_sequenced_view(connection)
    yield connection
    connection.close()


def test_catalog_is_complete_and_makes_future_outcomes_unselectable():
    validate_catalog()
    catalog = feature_catalog()
    assert len(catalog) == len(set(catalog))
    assert catalog['instrument'].known_at == 'order_creation_ts'
    assert catalog['minutes_since_open'].deployability is Deployability.ASSISTED
    assert catalog['outcome.first_stop_touch_ts_1s'].point_in_time is False
    with pytest.raises(ValueError, match='not point-in-time'):
        Predicate('outcome.first_stop_touch_ts_1s', '=', '2024-01-02T14:40:00Z')


def test_definition_identity_is_order_independent_and_duplicate_safe():
    a = Predicate('risk_ticks', '>=', 8)
    b = Predicate('instrument', '=', 'ES')
    one = SetupDefinition.build(name='One', predicates=[a, b])
    two = SetupDefinition.build(name='Two', predicates=[b, a, a])
    assert one.id == two.id
    assert canonicalize_predicates([a, a]) == (a,)
    with pytest.raises(ValueError, match='multiple predicates'):
        SetupDefinition.build(name='Invalid', predicates=[a, Predicate('risk_ticks', '>=', 16)])


def test_saved_definitions_are_immutable_and_round_trip(con):
    init_setup_definition_tables(con)
    definition = SetupDefinition.build(
        name='ES buys', predicates=[Predicate('instrument', '=', 'ES'), Predicate('side', '=', 'buy')]
    )
    saved = save_setup_definition(con, definition)
    loaded = load_setup_definition(con, saved.id)
    assert loaded is not None and loaded.id == saved.id
    assert loaded.name == 'ES buys'
    assert loaded.deployability is Deployability.MANUAL
    # Same semantic definition resolves to the original immutable record rather
    # than changing its human label.
    assert save_setup_definition(con, SetupDefinition.build(name='Renamed', predicates=reversed(definition.predicates))).name == 'ES buys'


def test_current_definition_has_exact_legacy_population_and_order(con):
    definition = current_setup_definition()
    page = matching_opportunity_page(con, definition, limit=10)
    report = parity_report(con)
    assert page['total'] == 3
    assert [row['opportunity_id'] for row in page['rows']] == ['S1', 'S2', 'S3']
    assert [row['legacy_setup_sequence'] for row in page['rows']] == [1, 2, 1]
    assert report['parity'] is True
    assert all(item['equal'] for item in report['comparisons'].values())


def test_origin_gate_audit_reports_stored_row_evidence(con):
    audit = parity_report(con)['origin_gate_audit']
    assert audit['all_clear'] is True
    assert audit['checks']['positive_risk']['violations'] == 0
    assert audit['checks']['order_created_one_minute_after_confirm']['violations'] == 0
    assert audit['checks']['confirm_not_before_signal']['violations'] == 0
    con.execute("UPDATE setups SET risk_ticks = 0 WHERE setup_id = 'S1'")
    broken = parity_report(con)['origin_gate_audit']
    assert broken['all_clear'] is False and broken['checks']['positive_risk']['violations'] == 1


def test_concurrent_saves_of_the_same_definition_are_serialized(tmp_path):
    """Page loads fire several API calls at once; the first saves the current setup.  The check-then-insert must be atomic."""
    import threading

    from src.research.setup_definitions import list_setup_definitions

    db = duckdb.connect(str(tmp_path / "defs.duckdb"))
    init_setup_definition_tables(db)
    errors: list[Exception] = []
    barrier = threading.Barrier(8)

    def worker() -> None:
        cursor = db.cursor()
        try:
            barrier.wait()
            save_setup_definition(cursor, current_setup_definition())
        except Exception as exc:                      # noqa: BLE001 - the assertion below reports it
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert db.execute("SELECT count(*) FROM setup_definitions_v2").fetchone()[0] == 1
    assert [d["id"] for d in list_setup_definitions(db)] == [current_setup_definition().id]
    db.close()
