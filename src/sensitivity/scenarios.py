"""The sensitivity scenarios of ``simulator-sensitivity-v1``: S0 (authoritative), S1 (adverse) and S2 (favourable).

A scenario is a way of reading the SAME market data under an explicit assumption about how an unknowable intrabar order
resolved.  It is a description of uncertainty, never a strategy: nothing here is searched, ranked or selected, and no scenario
is allowed to choose another's inputs.  S0 is the simulator exactly as it is (the parity anchor); S1 and S2 differ from it only
on the bars the authoritative walker books ``AMBIGUOUS``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.sensitivity.intrabar import MODE_ADVERSE, MODE_FAVOURABLE, SEQUENCES_VERSION, SequenceResolver

SENSITIVITY_VERSION = "simulator-sensitivity-v1"
ID_PREFIX = "SENS-"


@dataclass(frozen=True)
class Scenario:
    id: str
    label: str
    mode: Optional[str]            # None: the authoritative replay, untouched
    summary: str

    def resolver(self) -> Optional[SequenceResolver]:
        """A fresh resolver (fresh tallies) for one replay call; ``None`` for S0 so the authoritative walker is unchanged."""
        return None if self.mode is None else SequenceResolver(self.mode)

    def definition(self) -> dict:
        return {"id": self.id, "label": self.label, "mode": self.mode, "summary": self.summary,
                "sequences_version": None if self.mode is None else SEQUENCES_VERSION}


S0 = Scenario("S0", "Current authoritative behaviour", None,
              "The shared replay exactly as it is: a bar whose intrabar order matters is AMBIGUOUS and is booked flat, minus "
              "round-trip fees. The parity anchor; nothing about it changes.")
S1 = Scenario("S1", "Adverse plausible resolution", MODE_ADVERSE,
              "Each ambiguous bar is replayed under both feasible intrabar orders (adverse extreme first, favourable extreme "
              "first) with the stops, target and break-even level that were active, and the worse feasible outcome for the "
              "trade is booked. A bar whose open or range settles the order is booked as it must be.")
S2 = Scenario("S2", "Favourable plausible resolution", MODE_FAVOURABLE,
              "The same two feasible orders; the better feasible outcome for the trade is booked. No target is filled that "
              "the bar did not reach, no management is activated retroactively, no gap is ignored.")

SCENARIOS = (S0, S1, S2)
SCENARIO_IDS = tuple(s.id for s in SCENARIOS)
SCENARIO_BY_ID = {s.id: s for s in SCENARIOS}
ALTERNATIVES = tuple(s.id for s in SCENARIOS if s.mode is not None)

QUALIFICATION = (
    "Scenario sensitivity, not confidence intervals and not bounds: pass rates are stateful (sizing, survival and settlement "
    "order change with every booked trade), so a better or worse single-trade outcome does not guarantee a better or worse "
    "account. S0 books ambiguity flat, which is not between S1 and S2 for every trade; the scenario ordering is shown as "
    "measured, never assumed."
)
