"""Opt-in documented next-bar BE experiment; never part of simulator-sensitivity-v1."""
from collections import Counter
from dataclasses import dataclass

from src.baseline.config import BaselineRequest, digest
from src.replay.managed_exit import (
    AmbiguityResolution, KIND_STOP, KIND_TARGET, RESOLVE_CONTINUE,
    TRIGGER_ARM_AND_ENTRY, TRIGGER_ARM_AND_STOP,
)
from src.research.prop_simulator import PropTradeBook

VERSION = "next-bar-be-v1"
QUALIFICATION = (
    "S3 is a documented execution policy: +2.25R touched within a completed candle installs BE for the next candle. "
    "Conventional live-stop/target ambiguity remains S0. Results are conditional on one-minute OHLC, fills, account rules "
    "and historical data; this is not a full BE-versus-no-BE ablation and does not separate BE from trailing."
)
NOTICES = [QUALIFICATION,
    "Only Managed 3R BE arming-bar precedence changes. Fixed 2R and Fixed 3R are shared S0 controls, evaluated once.",
    "Changed managed outcomes are replayed once per direction and execution layer; accounts are recomputed chronologically.",
    "NO_EXIT, missing-data treatment, gaps, fees, slippage, +2.25R threshold and previous-bar trailing remain unchanged.",
    "A confirmation period that has been examined before is not untouched out-of-sample evidence; overlapping starts share history. No live intrabar sequence is established.",
    "One result per process; export JSON before restart or replacement."]


class NextBarBEResolver:
    """Resolve only legacy arming-rule ambiguity, using levels live at bar open.

    CONTINUE uses the existing completed-bar update in the shared walker, including BE/trail precedence and ratchet.
    STOP_AND_TARGET is deliberately declined, even if a gap open could order it.
    """
    def __init__(self):
        self.counts = Counter()

    def __call__(self, bar):
        self.counts["bars"] += 1
        self.counts[f"trigger:{bar.trigger}"] += 1
        if bar.trigger == TRIGGER_ARM_AND_STOP:
            answer = AmbiguityResolution(KIND_STOP, stop_u=bar.stop_u, stop_source=bar.stop_source)
        elif bar.trigger == TRIGGER_ARM_AND_ENTRY:
            answer = AmbiguityResolution(KIND_TARGET if bar.favourable_u >= bar.target_u else RESOLVE_CONTINUE)
        else:
            self.counts["unresolved_stop_target"] += 1
            return None
        self.counts["explicit_be_timing"] += 1
        self.counts[f"booked:{answer.kind}"] += 1
        return answer


@dataclass(frozen=True)
class NextBarBEScenario:
    id: str = "S3"
    label: str = "Documented next-bar BE"
    mode: str = VERSION

    def resolver(self):
        return NextBarBEResolver()

    def definition(self):
        return {"id": self.id, "label": self.label, "mode": VERSION, "summary": QUALIFICATION,
                "sequences_version": None, "be_timing_version": VERSION}


S3 = NextBarBEScenario()


@dataclass(frozen=True)
class NextBarBERequest(BaselineRequest):
    def to_dict(self):
        return {**super().to_dict(), "next_bar_be_version": VERSION}

    @property
    def request_id(self):
        return "NBBE-" + digest(self.to_dict())[:20]


def planned_evaluations(starts, trials):
    # Fixed 2R, Fixed 3R, S0 Managed 3R, S3 Managed 3R; controls shared across scenario views.
    return sum(len(dates) for dates in starts.values()) * 4 * (2 + trials)


def run_next_bar_be(con, request, *, progress=None, cancel=None):
    from src.sensitivity.engine import _run_study
    if type(request) is not NextBarBERequest:
        raise ValueError("S3 requires an explicit NextBarBERequest")
    return _run_study(con, request, progress=progress, cancel=cancel, next_bar_be=True)


@dataclass(frozen=True)
class ImmutableOutcomeBook(PropTradeBook):
    """Study-local chronological outcomes: tuple storage and frozen PropTrade values, no account state."""
    trades: tuple
    _dates: tuple
    replay_quality: object

    @classmethod
    def freeze(cls, book):
        from types import MappingProxyType
        from copy import deepcopy
        return cls(tuple(book.trades), tuple(t.session_date for t in book.trades),
                   MappingProxyType(deepcopy(getattr(book, "replay_quality", {}))))

    def window(self, start, last_day):
        from bisect import bisect_left, bisect_right
        return self.trades[bisect_left(self._dates, start):bisect_right(self._dates, last_day)]

    def __len__(self):
        return len(self.trades)
