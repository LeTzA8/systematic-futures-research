"""Market books for the walk-forward: shared replay, cached per EVENT, never per fold.

A single event's replay depends only on that event's own bars (its order time to the 16:00 CT boundary of the same day), so its
outcome is the same whichever fold asks for it.  The cache therefore holds ``PropTrade`` records keyed by ``(event, direction,
exit policy)`` and fills itself, through the one shared replay adapter, only for events it has not yet seen.  An earlier fold's test
year is a later fold's training year and costs nothing the second time.

What is cached is exact and time-consistent: the replay outcome of one event, none of an account's state, sizing, P&L or rank.  A
fold's selection only ever REQUESTS events dated on or before its cutoff (the caller asserts it); the cache never decides what a
fold may see.  A cached outcome is identical to a freshly replayed one (a test compares them).

Coverage fails loudly.  An event without a bar after its order time is not silently dropped: the study stops and names the count.
Events the replay itself declines to trade (invalid at entry) are absent from the book exactly as in every other study.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Iterable, Optional, Sequence

from src.nested_walkforward.manifest import EXIT_POLICIES, ExecutionSpec, ManifestError, digest
from src.replay.managed_trades import ManagedReplaySource
from src.research.prop_simulator import PropTrade, PropTradeBook, load_replayed_prop_trades


class WalkForwardCoverageError(ManifestError):
    """Canonical bars are missing for events the study needs (validate real coverage on Windows; nothing is built here)."""


def trade_signature(trade: PropTrade) -> list[Any]:
    """Every field of a trade the account simulator can read, JSON-safe (NaN prices become the string 'nan')."""
    def num(value: float) -> Any:
        return "nan" if value != value else value
    return [trade.setup_id, str(trade.session_date), str(trade.order_ts), None if trade.exit_ts is None else str(trade.exit_ts),
            str(trade.exit_session), trade.instrument, trade.side, trade.signal_entry_reference, trade.structural_stop_price,
            trade.outcome_gross, trade.gross_r, trade.outcome_slipped, num(trade.fill_price), num(trade.exit_price)]


def book_digest(book: PropTradeBook) -> str:
    return digest([trade_signature(t) for t in book.trades])


class TradeCache:
    """Event-level ``PropTrade`` cache over the shared managed-replay adapter."""

    def __init__(self, execution: ExecutionSpec) -> None:
        self.execution = execution
        self._trades: dict[tuple[str, str, str], Optional[PropTrade]] = {}
        self.replayed: Counter[str] = Counter()       # events replayed, by "direction/exit"
        self.requested: Counter[str] = Counter()      # events asked for, by "direction/exit" (replayed + served from cache)
        self.not_traded: Counter[str] = Counter()     # events the replay declined to trade (invalid at entry, ...)

    def book(self, con: Any, ids: Iterable[str], direction: str, exit_name: str, *,
             check: Optional[Callable[[], None]] = None) -> PropTradeBook:
        target, management = EXIT_POLICIES[exit_name]
        ordered = list(dict.fromkeys(str(i) for i in ids))
        label = f"{direction}/{exit_name}"
        self.requested[label] += len(ordered)
        missing = [i for i in ordered if (i, direction, exit_name) not in self._trades]
        if missing:
            source = ManagedReplaySource(con, missing, resolution=self.execution.resolution, check_callback=check)
            if source.unknown_ids or source.without_bars:
                raise WalkForwardCoverageError(
                    f"Required canonical bars are missing for {len(source.unknown_ids)} unknown and {len(source.without_bars)} "
                    f"unreplayable event(s) ({direction}/{exit_name}): {source.coverage()}. Validate coverage on Windows; no replay "
                    "build is launched and nothing is substituted.")
            book = load_replayed_prop_trades(
                con, setup_ids=missing, target_r=target, exit_management=management, penalty_profile=self.execution.penalty_profile,
                direction_mode=direction, execution_model_version=self.execution.execution_model_version,
                resolution=self.execution.resolution, source=source)
            traded = {t.setup_id: t for t in book.trades}
            for event in missing:
                self._trades[(event, direction, exit_name)] = traded.get(event)
            self.replayed[label] += len(missing)
            self.not_traded[label] += len(missing) - len(traded)
        return PropTradeBook([t for event in ordered if (t := self._trades[(event, direction, exit_name)]) is not None])

    def stats(self) -> dict[str, Any]:
        return {"events_replayed": dict(sorted(self.replayed.items())), "events_requested": dict(sorted(self.requested.items())),
                "events_not_traded": dict(sorted(self.not_traded.items())),
                "cached_outcomes": sum(1 for _ in self._trades),
                "scope": "study-local; one event's replay outcome only; no account state, sizing or P&L"}


def subset(book: PropTradeBook, ids: Sequence[str] | set[str]) -> PropTradeBook:
    """The trades of ``book`` belonging to ``ids`` (a subset of a sorted master list stays sorted)."""
    wanted = ids if isinstance(ids, set) else set(ids)
    return PropTradeBook.from_sorted([t for t in book.trades if t.setup_id in wanted])
