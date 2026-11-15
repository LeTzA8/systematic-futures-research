"""A battery of anti-leakage checks that run against ANY implementation of ``run_walkforward``.

Each check takes ``run`` (``run(con, years, manifest, **kwargs) -> result``) and raises ``AssertionError`` when the implementation
violates a Level A property.  ``test_leakage_abc.py`` runs them against the production engine; ``test_leakage_mutants.py`` runs them
against deliberately leaky copies of it and requires the intended check to fail, so the battery is shown to be capable of detecting
the defects it guards against.

Expected values are hand-derived from the scripted world (see ``audit_world``): a window is 30 calendar days, every weekly event
nets a fixed dollar amount per contract (``tests.nested_walkforward.world``), the account has a static $2,000 floor, a $3,000 target
and three minimum trading days, so

* three Fixed-3R wins pass (3 x $1,570.50 = $4,711.50), three Fixed-2R wins pass (3 x $1,045.50 = $3,136.50);
* four stop-outs fail the account (4 x $554.50 = $2,218.00 > $2,000).
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from typing import Any, Callable, Optional
from unittest import mock

from src.nested_walkforward.books import TradeCache
from src.nested_walkforward.manifest import Manifest, SelectionRules
from src.research import research_v2_predicates as registry
from tests.nested_walkforward import audit_reference as ref
from tests.nested_walkforward.audit_world import abc_manifest, abc_world, baseline_entry, entries
from tests.nested_walkforward.world import oracle_arm

Run = Callable[..., dict]

YEAR = 2015


def definition_id(level: str) -> str:
    return registry.build_setup_definition((f"weekday.{level.lower()}",)).id


A, B, C = definition_id("Tue"), definition_id("Wed"), definition_id("Thu")

# ---------------------------------------------------------------------------------------------------------------------
# Worlds: built once per process (a few seconds each) and shared by every check and every mutant
# ---------------------------------------------------------------------------------------------------------------------

_WORLDS: dict[str, Any] = {}
W3L_WORLD_KINDS = {"Wed": lambda n: "W3L"}


def _register_late_kinds() -> None:
    """Kinds with the SAME outcomes and P&L as W3 / D3 but different trades (each resolves one minute later): digests must still move."""
    from tests.nested_walkforward import world as w
    w.PATHS.setdefault("W3L", [(5000.0, 5006.0, 5001.0, 5004.0), (5004.0, 5033.0, 5005.0, 5032.0)])
    w.PNL.setdefault("W3L", w.PNL["W3"])
    w.PATHS.setdefault("D3L", [(5000.0, 5004.0, 4997.0, 5001.0), (5001.0, 5002.0, 4988.0, 4989.0), (4989.0, 4990.0, 4967.0, 4968.0)])
    w.PNL.setdefault("D3L", w.PNL["D3"])


WORLD_SPECS: dict[str, dict] = {
    "base": {},
    "outer_flip": {"outer": {"Tue": lambda n: "W3", "Wed": lambda n: "W3", "Thu": lambda n: "CHOP"}},       # B wins the outer year; C collapses
    "outer_all_wins": {"outer": {"Tue": lambda n: "W3", "Wed": lambda n: "W3", "Thu": lambda n: "W3"}},
    "later_flip": {"later": {"Tue": lambda n: "W3", "Wed": lambda n: "D3", "Thu": lambda n: "W3"}},          # 2016-2017 only
    "inner_flip": {"inner": {"Tue": lambda n: "W3", "Wed": lambda n: "D3", "Thu": lambda n: "D3"}},         # A recovers, B collapses
    "train_c": {"training": {"Thu": lambda n: "W3"}},                                                          # C becomes training-strong
    "inner_w3l": {"inner": W3L_WORLD_KINDS},
    "outer_d3l": {"outer": {"Wed": lambda n: "D3L"}},
}


def world(name: str):
    if name not in _WORLDS:
        _register_late_kinds()
        _WORLDS[name] = abc_world(**WORLD_SPECS[name])
    return _WORLDS[name][0]


def close_worlds() -> None:
    for con, _events in _WORLDS.values():
        con.close()
    _WORLDS.clear()


def view(record: dict) -> str:
    """Everything of a fold record that selection could have influenced (all but the outer evaluation), as stable JSON."""
    return json.dumps({k: v for k, v in record.items() if k != "outer"}, sort_keys=True, default=str)


def whole(record: dict) -> str:
    return json.dumps(record, sort_keys=True, default=str)


def fold_of(result: dict, year: int = YEAR) -> dict:
    return next(f for f in result["folds"] if f["test_year"] == year)


def arm_ids(fold: dict) -> list[tuple[str, str]]:
    """(SetupDefinition id, direction) of the training shortlist, in shortlist order."""
    by_key = {r["candidate_key"]: (r["setup_definition_id"], r["direction"]) for r in fold["training"]["arms"]}
    return [by_key[k] for k in fold["training"]["shortlist"]]


def study(run: Run, name: str, years=(YEAR,), manifest: Optional[Manifest] = None, **kw) -> dict:
    return run(world(name), years, manifest or abc_manifest(), **kw)


# ---------------------------------------------------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------------------------------------------------


def check_the_frozen_choice_is_the_legitimate_inner_winner(run: Run) -> None:
    """Training favours A, inner validation favours B, the outer year favours C: the frozen choice is B (Fixed 3R)."""
    fold = fold_of(study(run, "base"))
    assert arm_ids(fold) == [(A, "original"), (B, "original")], arm_ids(fold)            # training: A first, B second, C excluded
    rows = {(r["setup_definition_id"], r["direction"], r["exit_policy"]): r for r in fold["inner"]["deployments"]}
    assert {k[0] for k in rows} == {A, B}, "inner validation may rank only the training shortlist"
    starts = fold["starts"]["inner"]["count"]
    b3 = rows[(B, "original", "fixed_3r")]
    assert (b3["passed"], b3["failed"], b3["mean_ending_pnl"]) == (starts, 0, 4711.5)       # three Fixed-3R wins in every window
    assert rows[(B, "original", "fixed_2r")]["mean_ending_pnl"] == 3136.5
    a3 = rows[(A, "original", "fixed_3r")]
    assert (a3["passed"], a3["failed"], a3["mean_ending_pnl"]) == (0, starts, -2218.0)       # four stop-outs in every window
    frozen = fold["frozen"]
    assert (frozen["setup_definition_id"], frozen["direction"], frozen["exit_policy"]) == (B, "original", "fixed_3r")
    # the outer year says the opposite (B collapses) and that must change nothing about the choice
    test = fold["outer"]["test"]
    assert (test["counts"]["PASSED"], test["counts"]["FAILED"]) == (0, fold["starts"]["outer"]["count"])


def check_outer_outcomes_never_reach_selection(run: Run) -> None:
    """Rewriting every outer-year outcome leaves the whole selection view, its digest, its inputs and the frozen choice identical."""
    base = fold_of(study(run, "base"))
    for name in ("outer_flip", "outer_all_wins"):
        other = fold_of(study(run, name))
        assert view(base) == view(other), f"selection changed when the outer year changed ({name})"
        assert base["selection_digest"] == other["selection_digest"], name
        assert base["selection_inputs"] == other["selection_inputs"], name
        assert base["frozen"] == other["frozen"], name
        assert base["outer"]["test"]["counts"] != other["outer"]["test"]["counts"], f"{name}: the outer result itself must have moved"


def check_future_years_never_alter_earlier_folds(run: Run) -> None:
    """Mutating only the years AFTER the outer year changes nothing in the 2015 fold, record for record."""
    base = study(run, "base", years=(2015, 2016))
    other = study(run, "later_flip", years=(2015, 2016))
    assert whole(fold_of(base, 2015)) == whole(fold_of(other, 2015))
    assert whole(fold_of(base, 2016)) != whole(fold_of(other, 2016)), "the later fold must see the changed year"


def check_a_fold_does_not_depend_on_which_other_folds_ran(run: Run) -> None:
    alone = fold_of(study(run, "base", years=(2016,)), 2016)
    together = fold_of(study(run, "base", years=(2015, 2016, 2017)), 2016)
    assert whole(alone) == whole(together)


def check_inner_validation_moves_the_choice_but_not_the_shortlist(run: Run) -> None:
    base = fold_of(study(run, "base"))
    other = fold_of(study(run, "inner_flip"))
    assert whole(base["training"]) == whole(other["training"]), "inner-year data reached the training stage"
    assert arm_ids(base) == arm_ids(other) == [(A, "original"), (B, "original")]
    assert base["frozen"]["setup_definition_id"] == B and other["frozen"]["setup_definition_id"] == A     # the inner winner moved
    assert base["selection_digest"] != other["selection_digest"]


def check_training_moves_the_shortlist(run: Run) -> None:
    base = fold_of(study(run, "base"))
    other = fold_of(study(run, "train_c"))
    assert (C, "original") in arm_ids(other) and (C, "original") not in arm_ids(base)
    assert base["selection_digest"] != other["selection_digest"]


def check_the_best_inner_candidate_outside_the_shortlist_is_never_chosen(run: Run) -> None:
    """C is the best strategy of the inner year (and of the outer year) by construction, and was not shortlisted."""
    fold = fold_of(study(run, "base"))
    assert fold["frozen"]["setup_definition_id"] != C
    assert all(r["setup_definition_id"] != C for r in fold["inner"]["deployments"])
    c_rows = [r for r in fold["training"]["arms"] if r["setup_definition_id"] == C]
    assert c_rows and all(r["rank"] is not None and r["rank"] > 2 for r in c_rows)


def check_the_selection_digest_covers_the_inner_trade_books(run: Run) -> None:
    """Same table (same passes, failures, mean P&L), different trades (each exits a minute later): the digest must move."""
    base = fold_of(study(run, "base"))
    other = fold_of(study(run, "inner_w3l"))
    cut = lambda f: [(r["setup_definition_id"], r["direction"], r["exit_policy"], r["passed"], r["failed"], r["expired"], r["mean_ending_pnl"])
                     for r in f["inner"]["deployments"]]
    assert cut(base) == cut(other), "the world was meant to leave the inner table unchanged"
    assert base["selection_digest"] != other["selection_digest"]
    assert base["selection_inputs"]["inner_books"] != other["selection_inputs"]["inner_books"]


def check_the_study_identity_covers_the_outer_trade_book(run: Run) -> None:
    base = study(run, "base")
    other = study(run, "outer_d3l")
    assert fold_of(base)["selection_digest"] == fold_of(other)["selection_digest"]
    assert fold_of(base)["outer"]["test"]["counts"] == fold_of(other)["outer"]["test"]["counts"]      # D3 kinds untouched: same table
    # the frozen candidate (B) is exactly the one whose outer events changed
    assert base["study_id"] != other["study_id"], "the study id ignores the outer trade book it reports"


def check_account_windows_lie_inside_their_segments(run: Run) -> None:
    """Every segment's start list equals the independently derived list (all and only the sessions whose 30-day path fits)."""
    con = world("base")
    result = study(run, "base")
    fold = fold_of(result)
    cov_start = ref.coverage_from_bars(con)[0]
    for name in ("training", "inner", "outer"):
        seg = fold[name]["segment"] if name != "outer" else fold["outer"]["segment"]
        lo, hi = date.fromisoformat(seg["start"]), date.fromisoformat(seg["end"])
        expected = ref.starts(lo, hi, cov_start, ref.coverage_from_bars(con, upto=hi)[1])
        assert fold["starts"][name]["count"] == len(expected), name
        assert fold["starts"][name]["sha256"] == ref.starts_hash(expected), name
        assert max(expected) + timedelta(days=29) <= hi                                           # the last start's path ends inside the segment


def check_every_reported_number_matches_the_independent_oracle(run: Run) -> None:
    con, events = world("base"), _WORLDS["base"][1]
    fold = fold_of(study(run, "base"))
    cov_start = ref.coverage_from_bars(con)[0]
    member = {A: lambda e: e.level == "Tue", B: lambda e: e.level == "Wed", C: lambda e: e.level == "Thu"}

    def starts_for(name):
        seg = fold[name]["segment"]
        lo, hi = date.fromisoformat(seg["start"]), date.fromisoformat(seg["end"])
        return ref.starts(lo, hi, cov_start, ref.coverage_from_bars(con, upto=hi)[1]), lo, hi

    t_starts, t_lo, t_hi = starts_for("training")
    for row in fold["training"]["arms"]:
        evs = [e for e in events if member[row["setup_definition_id"]](e) and t_lo <= e.session <= t_hi]
        want = oracle_arm(evs, t_starts, direction=row["direction"], exit_policy="fixed_2r", policy="fixed500")
        assert (row["passed"], row["failed"], row["expired"], row["support"]) == (want["passed"], want["failed"], want["expired"], len(evs)), row
        assert abs(row["mean_ending_pnl"] - want["mean_pnl"]) < 1e-6, row
    i_starts, i_lo, i_hi = starts_for("inner")
    for row in fold["inner"]["deployments"]:
        evs = [e for e in events if member[row["setup_definition_id"]](e) and i_lo <= e.session <= i_hi]
        want = oracle_arm(evs, i_starts, direction=row["direction"], exit_policy=row["exit_policy"], policy="fixed500")
        assert (row["passed"], row["failed"], row["expired"]) == (want["passed"], want["failed"], want["expired"]), row
        assert abs(row["mean_ending_pnl"] - want["mean_pnl"]) < 1e-6, row
    o_starts, o_lo, o_hi = starts_for("outer")
    frozen = fold["frozen"]
    evs = [e for e in events if member[frozen["setup_definition_id"]](e) and o_lo <= e.session <= o_hi]
    want = oracle_arm(evs, o_starts, direction=frozen["direction"], exit_policy=frozen["exit_policy"], policy="fixed500")
    test = fold["outer"]["test"]
    assert (test["counts"]["PASSED"], test["counts"]["FAILED"], test["counts"]["EXPIRED"]) == (want["passed"], want["failed"], want["expired"])
    assert abs(test["mean_ending_pnl"] - want["mean_pnl"]) < 1e-6


def check_the_outer_year_is_not_replayed_or_simulated_before_the_freeze(run: Run) -> None:
    """Spy every replay request: before the outer-test progress message no requested event is dated in the test year or later."""
    con = world("base")
    sessions = {e.setup_id: e.session for e in _WORLDS["base"][1]}
    state = {"phase": "selection"}
    leaked: list[tuple[str, str]] = []
    real = TradeCache.book

    def progress(message: str, pct: float) -> None:
        if message.startswith("Fold "):
            state["phase"] = "outer" if ": outer test" in message else "selection"

    def spy(self, con_, ids, direction, exit_name, **kw):
        ids = list(ids)
        if state["phase"] == "selection" and any(sessions[i].year >= YEAR for i in ids):
            leaked.append((direction, exit_name))
        return real(self, con_, ids, direction, exit_name, **kw)

    with mock.patch.object(TradeCache, "book", spy):
        run(con, (YEAR,), abc_manifest(), progress=progress)
    assert leaked == [], f"outer-year events were replayed before the choice was frozen: {leaked}"


def check_no_selection_follows_the_contract_and_borrows_nothing(run: Run) -> None:
    """A fold whose inner validation cannot meet its floor is NO_SELECTION: no frozen choice, no outer test of one, no fallback."""
    tight = abc_manifest(selection=SelectionRules(shortlist_size=2, min_training_support=40, min_inner_support=60, min_starts=20, min_training_years=1))
    fold = fold_of(study(run, "base", manifest=tight))
    assert fold["state"] == "NO_SELECTION"
    assert fold["no_selection_reason"] == "no inner-validation deployment met the support floors"
    assert fold["frozen"] is None and "test" not in fold["outer"]
    assert arm_ids(fold) == [(A, "original"), (B, "original")]                  # the training stage did select; there is simply no deployment
    empty = abc_manifest(selection=SelectionRules(shortlist_size=2, min_training_support=400, min_inner_support=20, min_starts=20, min_training_years=1))
    fold = fold_of(study(run, "base", manifest=empty))
    assert fold["state"] == "NO_SELECTION" and fold["no_selection_reason"] == "no training arm met the support floors"
    assert fold["frozen"] is None and fold["inner"]["selected"] is None and fold["inner"]["deployments"] == []


def check_aliased_arms_are_one_hypothesis(run: Run) -> None:
    """The baseline alone and the ES market trade the same events in an all-ES world: only the smaller candidate key may be shortlisted."""
    from src.nested_walkforward.manifest import CandidateEntry, PROVENANCE_RETROSPECTIVE
    es = CandidateEntry("market_es", "identical to the baseline in an all-ES world", PROVENANCE_RETROSPECTIVE, predicate_ids=("market.es",))
    manifest = abc_manifest(candidates=[baseline_entry(), es, entries()[0]], directions=("original",))
    fold = fold_of(study(run, "base", manifest=manifest))
    rows = {r["candidate_key"]: r for r in fold["training"]["arms"]}
    aliased = [r for r in rows.values() if r["alias_of"]]
    assert len(aliased) == 1, "exactly one of the two identical arms is an alias"
    keeper = rows[aliased[0]["alias_of"]]
    assert keeper["candidate_key"] < aliased[0]["candidate_key"], "the smallest candidate key survives"
    assert aliased[0]["rank"] is None and aliased[0]["candidate_key"] not in fold["training"]["shortlist"]
    assert (keeper["passed"], keeper["failed"], keeper["support"]) == (aliased[0]["passed"], aliased[0]["failed"], aliased[0]["support"])


# the order checks are listed in; also the registry the mutation tests refer to by name
CHECKS: dict[str, Callable[[Run], None]] = {
    f.__name__.removeprefix("check_"): f for f in (
        check_the_frozen_choice_is_the_legitimate_inner_winner,
        check_outer_outcomes_never_reach_selection,
        check_future_years_never_alter_earlier_folds,
        check_a_fold_does_not_depend_on_which_other_folds_ran,
        check_inner_validation_moves_the_choice_but_not_the_shortlist,
        check_training_moves_the_shortlist,
        check_the_best_inner_candidate_outside_the_shortlist_is_never_chosen,
        check_the_selection_digest_covers_the_inner_trade_books,
        check_the_study_identity_covers_the_outer_trade_book,
        check_account_windows_lie_inside_their_segments,
        check_every_reported_number_matches_the_independent_oracle,
        check_the_outer_year_is_not_replayed_or_simulated_before_the_freeze,
        check_no_selection_follows_the_contract_and_borrows_nothing,
        check_aliased_arms_are_one_hypothesis,
    )
}
