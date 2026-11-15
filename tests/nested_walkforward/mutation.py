"""Source-level mutation harness for the nested walk-forward: build deliberately LEAKY (or otherwise wrong) copies of the engine.

A mutant is the unmodified source of ``src/nested_walkforward/engine.py`` (optionally ``books.py``) with a few exact text edits
applied and executed as a fresh module.  Every edit must match exactly once, so a refactor that moves the code fails loudly instead
of silently turning a mutant into a copy of the original.  Behavioural mutants that live in another module (the ranking rule, the
alias rule) are expressed as ``patches`` that are applied only while the mutant runs.

Nothing here is imported by production code.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
import sys
import types
from typing import Callable, Iterator, Optional, Sequence
from unittest import mock

from src.nested_walkforward import books as books_module
from src.nested_walkforward import engine as engine_module
from src.nested_walkforward import selection as selection_module

Edit = tuple[str, str]


@dataclass(frozen=True)
class Mutant:
    name: str
    why: str                                       # the defect, in one sentence
    detected_by: tuple[str, ...]                   # names in ``leakage_checks.CHECKS`` of which at least one must fail
    engine_edits: tuple[Edit, ...] = ()
    books_edits: tuple[Edit, ...] = ()
    extra_code: str = ""                           # appended to the engine source (helpers an edit refers to)
    patches: tuple[Callable[[], "mock._patch"], ...] = field(default_factory=tuple)


def _apply(source: str, edits: Sequence[Edit], where: str) -> str:
    for old, new in edits:
        found = source.count(old)
        if found != 1:
            raise AssertionError(f"mutation target must match exactly once in {where}, matched {found}x: {old!r}")
        source = source.replace(old, new)
    return source


def _load(name: str, path: str, source: str) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__file__ = path
    sys.modules[name] = module                      # dataclasses resolve string annotations through sys.modules
    try:
        exec(compile(source, f"<mutant {name}>", "exec"), module.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


@contextmanager
def mutant_engine(mutant: Mutant) -> Iterator[Callable[..., dict]]:
    """Yield ``run(con, years, manifest, **kw)`` for the mutant, with its patches applied for the duration."""
    unique = f"_nested_wf_mutant_{mutant.name}"
    loaded: list[str] = []
    with ExitStack() as stack:
        module = engine_module
        if mutant.engine_edits or mutant.books_edits or mutant.extra_code:
            source = _apply(Path(engine_module.__file__).read_text(), mutant.engine_edits, "engine.py") + "\n" + mutant.extra_code
            module = _load(unique, engine_module.__file__, source)
            loaded.append(unique)
            if mutant.books_edits:
                books_name = unique + "_books"
                mutated_books = _load(books_name, books_module.__file__,
                                      _apply(Path(books_module.__file__).read_text(), mutant.books_edits, "books.py"))
                loaded.append(books_name)
                module.TradeCache = mutated_books.TradeCache
        for patch in mutant.patches:
            stack.enter_context(patch())

        def run(con, years, manifest, **kw):
            return module.run_walkforward(con, module.WalkForwardRequest(manifest, tuple(years)), **kw)

        try:
            yield run
        finally:
            for name in loaded:
                sys.modules.pop(name, None)


# ---------------------------------------------------------------------------------------------------------------------
# The mutants
# ---------------------------------------------------------------------------------------------------------------------

_INNER_IDS = "ids = matched(arm.definition.id, fold.inner, cutoff)"
_TAIL = "\n        record: dict[str, Any]"                  # anchors the edit to run_walkforward (plan_walkforward has the same line)
_STARTS = "starts = {s.name: segment_starts(s, cov_start, cuts[s.name]) for s in fold.segments()}" + _TAIL
_TRAIN_IDS = "train_ids = {d: matched(d, fold.training, cutoff) for d in defs_in_use}"
_NO_BOUND = ("if not segment.contains(item.session_date) or item.session_date > cutoff:", "if False:")

LEAKY_STARTS = '''

def leaky_starts(segment, coverage_start, coverage_end):
    """Account starts whose window may run 29 days PAST the segment (a path that settles in the next segment)."""
    from datetime import timedelta as _td
    from src.research.path_simulator import get_eligible_start_dates as _eligible
    return _eligible(segment.start, segment.end + _td(days=29), window_days=EVALUATION_WINDOW_DAYS,
                     coverage_start=coverage_start, coverage_end=segment.end + _td(days=29))
'''

MUTANTS: tuple[Mutant, ...] = (
    Mutant("inner_trade_book_includes_the_outer_year",
           "inner validation requests the outer year's events as well: no choice moves yet, but selection already receives outer outcomes",
           ("outer_outcomes_never_reach_selection",),
           engine_edits=((_INNER_IDS, 'ids = matched(arm.definition.id, Segment("inner", fold.inner.start, fold.outer.end), fold.outer.end)'),
                         _NO_BOUND)),
    Mutant("inner_accounts_run_into_the_outer_year",
           "inner-validation account windows may end in the outer year and its events are in the book: the outer year decides the choice",
           ("outer_outcomes_never_reach_selection", "the_frozen_choice_is_the_legitimate_inner_winner",
            "every_reported_number_matches_the_independent_oracle"),
           engine_edits=((_INNER_IDS, 'ids = matched(arm.definition.id, Segment("inner", fold.inner.start, fold.outer.end), fold.outer.end)'),
                         (_STARTS, 'starts = {s.name: (segment_starts(Segment(s.name, s.start, fold.outer.end), cov_start, cuts["outer"]) '
                                   'if s.name == "inner" else segment_starts(s, cov_start, cuts[s.name])) for s in fold.segments()}' + _TAIL),
                         _NO_BOUND)),
    Mutant("training_sees_the_inner_year",
           "the training stage ranks arms using the inner-validation year as well",
           ("inner_validation_moves_the_choice_but_not_the_shortlist", "every_reported_number_matches_the_independent_oracle"),
           engine_edits=((_TRAIN_IDS, 'train_ids = {d: matched(d, Segment("training", fold.training.start, fold.inner.end), cutoff) for d in defs_in_use}'),
                         (_STARTS, 'starts = {s.name: (segment_starts(Segment(s.name, s.start, fold.inner.end), cov_start, cuts["inner"]) '
                                   'if s.name == "training" else segment_starts(s, cov_start, cuts[s.name])) for s in fold.segments()}' + _TAIL),
                         _NO_BOUND)),
    Mutant("training_reads_every_later_event",
           "training membership is not bounded by the segment: events of every later year reach the training tables and digests",
           ("future_years_never_alter_earlier_folds", "outer_outcomes_never_reach_selection"),
           engine_edits=((_TRAIN_IDS, 'train_ids = {d: matched(d, Segment("training", fold.training.start, date(2100, 1, 1)), cutoff) for d in defs_in_use}'),
                         _NO_BOUND)),
    Mutant("account_windows_straddle_the_segment_end",
           "a start is allowed whenever it begins inside the segment, so the last windows settle 29 days into the next segment",
           ("account_windows_lie_inside_their_segments", "every_reported_number_matches_the_independent_oracle"),
           engine_edits=((_STARTS, "starts = {s.name: leaky_starts(s, cov_start, cuts[s.name]) for s in fold.segments()}" + _TAIL),),
           extra_code=LEAKY_STARTS),
    Mutant("exit_policy_is_chosen_by_the_outer_year",
           "after the inner winner is known, its exit policy is replaced by whichever exit passed most accounts in the OUTER year",
           ("the_frozen_choice_is_the_legitimate_inner_winner", "outer_outcomes_never_reach_selection"),
           engine_edits=(('selected = stage2["selected"]\n', '''selected = stage2["selected"]
        if selected is not None:
            _arm = arm_by_key[selected["candidate_key"]]
            _ids = matched(_arm.definition.id, fold.outer, fold.outer.end)
            _best = None
            for _exit in EXIT_ORDER:
                _res = run_accounts(cache.book(con, _ids, _arm.direction, _exit, check=check), starts["outer"], rulebook,
                                    risk_runtime[_arm.risk_id], fee, one_trade, check)
                if _best is None or tally(_res)[0] > _best[0]:
                    _best = (tally(_res)[0], _exit)
            selected = {"candidate_key": selected["candidate_key"], "exit_policy": _best[1]}
'''),)),
    Mutant("outer_year_is_replayed_before_the_freeze",
           "the outer year's events are replayed while selection is still open (the choice is not yet frozen)",
           ("the_outer_year_is_not_replayed_or_simulated_before_the_freeze",),
           engine_edits=(('selected = stage2["selected"]\n', '''selected = stage2["selected"]
        if stage1["shortlist"]:
            cache.book(con, matched(arm_by_key[stage1["shortlist"][0]].definition.id, fold.outer, fold.outer.end), "original", "fixed_2r", check=check)
'''),)),
    Mutant("a_fold_without_a_deployment_borrows_a_fallback",
           "when inner validation finds no eligible deployment the first shortlisted candidate is deployed at Fixed 2R instead of NO_SELECTION",
           ("no_selection_follows_the_contract_and_borrows_nothing",),
           engine_edits=(('selected = stage2["selected"]\n', '''selected = stage2["selected"]
        if selected is None and stage1["shortlist"]:
            selected = {"candidate_key": stage1["shortlist"][0], "exit_policy": "fixed_2r"}
'''),)),
    Mutant("selection_digest_ignores_the_inner_trade_books",
           "the digest that claims to hash everything selection saw leaves out the inner trade books",
           ("the_selection_digest_covers_the_inner_trade_books",),
           engine_edits=(('"inner_books": inner_inputs,', '"inner_books": {},'),)),
    Mutant("study_identity_ignores_the_outer_trade_book",
           "the study id no longer changes when the outer trade book it reports changes",
           ("the_study_identity_covers_the_outer_trade_book",),
           engine_edits=(('"test_fingerprint": fold["outer"].get("test_fingerprint"),', '"test_fingerprint": None,'),)),
    Mutant("a_fold_reuses_another_folds_membership_cache",
           "the matched-opportunity cache ignores the segment, so a later fold inherits the membership of an earlier one",
           ("a_fold_does_not_depend_on_which_other_folds_ran",),
           engine_edits=(("key = (definition_id, segment.start.isoformat() + segment.end.isoformat())", 'key = (definition_id, "x")'),)),
    Mutant("training_ignores_account_outcomes",
           "training ranks arms as if every account expired with no P&L (selection no longer depends on training results)",
           ("training_moves_the_shortlist", "the_frozen_choice_is_the_legitimate_inner_winner"),
           engine_edits=(('''results = run_accounts(book, starts["training"], rulebook, risk_runtime[arm.risk_id], fee, one_trade, check)
                passed, failed, expired, mean = tally(results)''',
                           '''results = run_accounts(book, starts["training"], rulebook, risk_runtime[arm.risk_id], fee, one_trade, check)
                passed, failed, expired, mean = 0, 0, len(results), 0.0'''),)),
    Mutant("inner_validation_ranks_every_arm_not_the_shortlist",
           "deployment selection considers all arms, so a candidate training rejected can win on the inner year alone",
           ("the_best_inner_candidate_outside_the_shortlist_is_never_chosen", "the_frozen_choice_is_the_legitimate_inner_winner"),
           engine_edits=(('for rank, key in enumerate(stage1["shortlist"], 1):', 'for rank, key in enumerate([a.key for a in arms], 1):'),)),
    Mutant("the_cache_ignores_the_direction",
           "a replayed trade is cached by event and exit only, so the Reverse book returns the Original trades",
           ("every_reported_number_matches_the_independent_oracle", "the_frozen_choice_is_the_legitimate_inner_winner"),
           books_edits=(("(i, direction, exit_name) not in self._trades", '(i, "x", exit_name) not in self._trades'),
                        ("self._trades[(event, direction, exit_name)] = traded.get(event)", 'self._trades[(event, "x", exit_name)] = traded.get(event)'),
                        ("if (t := self._trades[(event, direction, exit_name)]) is not None", 'if (t := self._trades[(event, "x", exit_name)]) is not None')),
           ),
    Mutant("ranking_prefers_fewer_passes",
           "the lexicographic rule ranks the LOWEST pass count first",
           ("the_frozen_choice_is_the_legitimate_inner_winner",),
           patches=(lambda: mock.patch.object(selection_module.ArmMetrics, "rank_key",
                                              lambda self: (self.passed, self.failed, -self.mean_pnl_cents, -self.support, self.candidate_key)),)),
    Mutant("aliases_are_not_removed",
           "arms that trade identical opportunities all stay eligible and can fill the shortlist",
           ("aliased_arms_are_one_hypothesis",),
           patches=(lambda: mock.patch.object(selection_module, "dedupe_aliases", lambda arms: {}),)),
    Mutant("the_alias_survivor_is_the_largest_key",
           "among identical arms the survivor depends on key order the wrong way round (not the smallest candidate key)",
           ("aliased_arms_are_one_hypothesis",),
           patches=(lambda: mock.patch.object(
               selection_module, "dedupe_aliases",
               lambda arms: _dedupe_largest(arms)),)),
)


def _dedupe_largest(arms) -> dict[str, str]:
    groups: dict[tuple, list[str]] = {}
    for m in arms:
        groups.setdefault((m.membership_digest, m.risk_id, m.direction), []).append(m.candidate_key)
    return {key: max(keys) for keys in groups.values() if len(keys) > 1 for key in keys if key != max(keys)}
