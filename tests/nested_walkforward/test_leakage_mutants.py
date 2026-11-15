"""The anti-leakage battery must be able to FAIL: deliberately leaky copies of the engine are rejected by the intended check.

Each mutant (``mutation.py``) is the real engine source with one defect built in: inner validation reading the outer year, training
reading the inner year, windows straddling a segment, the exit chosen by the outer year, the outer year replayed before the freeze, a
fallback for a fold with no deployment, digests or identities that leave out the data they claim to cover, a cache that ignores the
direction, an inverted ranking, ... The unmutated engine passes every check (``test_leakage_abc.py``); a mutant is accepted as
detected only when its primary check raises ``AssertionError``.
"""

from __future__ import annotations

import pytest

from tests.nested_walkforward import leakage_checks as lc
from tests.nested_walkforward.mutation import MUTANTS, mutant_engine


@pytest.fixture(scope="module", autouse=True)
def _release_worlds():
    yield
    lc.close_worlds()


@pytest.mark.parametrize("mutant", MUTANTS, ids=[m.name for m in MUTANTS])
def test_the_leaky_variant_is_detected(mutant):
    caught = []
    with mutant_engine(mutant) as run:
        for name in mutant.detected_by:
            try:
                lc.CHECKS[name](run)
            except AssertionError:
                caught.append(name)
    assert mutant.detected_by[0] in caught, (
        f"mutant '{mutant.name}' ({mutant.why}) was NOT detected by its primary check '{mutant.detected_by[0]}'; caught by: {caught}")


def test_every_check_is_the_primary_detector_of_some_mutant_or_guards_a_property_no_mutant_breaks():
    primary = {m.detected_by[0] for m in MUTANTS}
    secondary = {name for m in MUTANTS for name in m.detected_by}
    unreferenced = set(lc.CHECKS) - secondary
    assert unreferenced == set(), f"checks never shown to fail: {sorted(unreferenced)}"
    assert len(primary) >= 8
    assert {m.name for m in MUTANTS} and len({m.name for m in MUTANTS}) == len(MUTANTS)


def test_a_mutation_that_matches_nothing_is_an_error_not_a_silent_copy():
    from tests.nested_walkforward.mutation import Mutant
    broken = Mutant("broken", "x", ("outer_outcomes_never_reach_selection",), engine_edits=(("this text is not in the engine", "x"),))
    with pytest.raises(AssertionError, match="exactly once"):
        with mutant_engine(broken):
            pass
