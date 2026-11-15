"""The authoritative setup match resolver: deterministic, chronological, never renumbered, read-only."""

from __future__ import annotations

from datetime import date

import duckdb
import pytest

from src.research.setup_definitions import (
    OPPORTUNITY_UNIVERSE_ID,
    Predicate,
    SetupDefinition,
    current_setup_definition,
    matching_opportunity_page,
    save_setup_definition,
)
from src.research.setup_matches import (
    MatchedOpportunity,
    PeriodBounds,
    SetupNotFoundError,
    resolve_setup_matches,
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
    # Inserted out of chronological order on purpose; S5/S6 share an order timestamp so setup_id breaks the tie.
    connection.execute("""
        INSERT INTO setups VALUES
        ('S4', DATE '2024-01-04', 'buy',  'NQ', TIMESTAMP '2024-01-04 14:30:00', TIMESTAMP '2024-01-04 14:30:00', TIMESTAMP '2024-01-04 14:31:00', 90, 22),
        ('S2', DATE '2024-01-02', 'buy',  'NQ', TIMESTAMP '2024-01-02 14:31:00', TIMESTAMP '2024-01-02 14:31:00', TIMESTAMP '2024-01-02 14:32:00', 100, 20),
        ('S1', DATE '2024-01-02', 'sell', 'ES', TIMESTAMP '2024-01-02 14:30:00', TIMESTAMP '2024-01-02 14:30:00', TIMESTAMP '2024-01-02 14:31:00', 200, 16),
        ('S3', DATE '2024-01-03', 'buy',  'NQ', TIMESTAMP '2024-01-03 14:30:00', TIMESTAMP '2024-01-03 14:31:00', TIMESTAMP '2024-01-03 14:32:00', 300, 12),
        ('S6', DATE '2024-01-05', 'sell', 'ES', TIMESTAMP '2024-01-05 14:30:00', TIMESTAMP '2024-01-05 14:30:00', TIMESTAMP '2024-01-05 14:31:00', 80, 24),
        ('S5', DATE '2024-01-05', 'buy',  'NQ', TIMESTAMP '2024-01-05 14:30:00', TIMESTAMP '2024-01-05 14:30:00', TIMESTAMP '2024-01-05 14:31:00', 70, 26)
    """)
    create_setups_sequenced_view(connection)
    yield connection
    connection.close()


def risk_at_least_22() -> SetupDefinition:
    return SetupDefinition.build(name="Risk 22+", predicates=[Predicate("risk_ticks", ">=", 22)])


def test_matches_are_chronological_with_a_stable_setup_id_tiebreak(con):
    matches = resolve_setup_matches(con, SetupDefinition.build(
        name="Everything", predicates=[Predicate("origin.positive_structural_risk", "=", True)]))
    assert matches.opportunity_ids == ["S1", "S2", "S3", "S4", "S5", "S6"]
    assert [m.session_date for m in matches.opportunities] == sorted(m.session_date for m in matches.opportunities)
    assert resolve_setup_matches(con, risk_at_least_22()).opportunity_ids == resolve_setup_matches(con, risk_at_least_22()).opportunity_ids


def test_filtering_never_renumbers_the_legacy_sequence(con):
    matches = resolve_setup_matches(con, risk_at_least_22())
    assert matches.opportunity_ids == ["S4", "S5", "S6"]
    # S2 is the 2nd event of 2024-01-02 and S5/S6 the 1st/2nd of 2024-01-05 in the *unfiltered* master stream.
    assert [(m.opportunity_id, m.legacy_setup_sequence) for m in matches.opportunities] == [("S4", 1), ("S5", 1), ("S6", 2)]
    only_s2 = resolve_setup_matches(con, SetupDefinition.build(
        name="S2 only", predicates=[Predicate("risk_ticks", "=", 20)]))
    assert [(m.opportunity_id, m.legacy_setup_sequence) for m in only_s2.opportunities] == [("S2", 2)]


def test_match_rows_carry_the_canonical_fields_downstream_needs(con):
    first = resolve_setup_matches(con, risk_at_least_22()).opportunities[0]
    assert isinstance(first, MatchedOpportunity)
    assert (first.opportunity_id, first.session_date, first.direction, first.instrument) == ("S4", date(2024, 1, 4), "buy", "NQ")
    assert first.legacy_setup_id == first.replay_key == "S4"
    assert first.stop_ticks == 90 and first.entry_ticks is None            # the compact test schema has no entry_ticks
    assert first.to_dict()["session_date"] == "2024-01-04"


def test_period_bounds_are_inclusive_session_dates(con):
    definition = risk_at_least_22()
    assert resolve_setup_matches(con, definition, period=(date(2024, 1, 5), None)).opportunity_ids == ["S5", "S6"]
    assert resolve_setup_matches(con, definition, period=(None, date(2024, 1, 4))).opportunity_ids == ["S4"]
    assert resolve_setup_matches(con, definition, period=PeriodBounds(date(2024, 1, 4), date(2024, 1, 5))).opportunity_ids == ["S4", "S5", "S6"]
    assert resolve_setup_matches(con, definition, period=("2024-01-05", "2024-01-05")).opportunity_ids == ["S5", "S6"]
    assert len(resolve_setup_matches(con, definition, period=(date(2025, 1, 1), None))) == 0
    with pytest.raises(ValueError, match="after period end"):
        resolve_setup_matches(con, definition, period=(date(2024, 2, 1), date(2024, 1, 1)))
    with pytest.raises(ValueError, match="ISO date"):
        resolve_setup_matches(con, definition, period=("soon", None))


def test_one_authoritative_path_serves_match_pages_and_resolution(con):
    definition = risk_at_least_22()
    page = matching_opportunity_page(con, definition, limit=500)
    assert [row["opportunity_id"] for row in page["rows"]] == resolve_setup_matches(con, definition).opportunity_ids
    assert page["total"] == len(resolve_setup_matches(con, definition))


def test_setup_match_count_is_the_raw_population_before_any_trading_policy(con):
    # S5 and S6 share a session: a one-trade-per-session policy would leave 2 trades from these 3 matches,
    # but the match count stays 3 because stateful rules are applied by the simulation, not by the setup.
    assert len(resolve_setup_matches(con, risk_at_least_22())) == 3


def test_current_setup_resolves_by_id_without_being_saved_and_matches_the_legacy_stream(con):
    current = current_setup_definition()
    matches = resolve_setup_matches(con, current.id)
    assert len(matches) == con.execute("SELECT count(*) FROM setups_sequenced").fetchone()[0] == 6
    assert matches.setup_definition_id == current.id and matches.opportunity_universe == OPPORTUNITY_UNIVERSE_ID


def test_saved_definitions_resolve_by_exact_id_and_unknown_ids_are_not_found(con):
    saved = save_setup_definition(con, risk_at_least_22())
    assert resolve_setup_matches(con, saved.id).opportunity_ids == ["S4", "S5", "S6"]
    with pytest.raises(SetupNotFoundError, match="not found"):
        resolve_setup_matches(con, "SD-0000000000000000")
    with pytest.raises(SetupNotFoundError):
        resolve_setup_matches(con, saved.id[:6])                 # a prefix is not an ID


def test_only_the_legacy_universe_is_resolvable(con):
    foreign = SetupDefinition(
        id="SD-x", name="Broader", description="", opportunity_universe="other_source_v2",
        predicates=risk_at_least_22().predicates, provenance={},
    )
    with pytest.raises(ValueError, match="only within 'canonical_setups_v1'"):
        resolve_setup_matches(con, foreign)


def test_resolution_is_read_only_against_the_legacy_tables(con):
    before = {t: con.execute(f"SELECT count(*), sum(hash(setup_id)) FROM {t}").fetchone() for t in ("setups", "setups_sequenced")}
    resolve_setup_matches(con, risk_at_least_22())
    resolve_setup_matches(con, current_setup_definition(), period=(date(2024, 1, 3), None))
    assert {t: con.execute(f"SELECT count(*), sum(hash(setup_id)) FROM {t}").fetchone() for t in before} == before
