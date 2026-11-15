"""The Research -> Automation pipeline as an explicit, pure state machine.

A pipeline ORCHESTRATES two engines that stay separate: Research (``what should I trade?``) and Automation (``how should I deploy
it?``).  It decides nothing about either: it starts them in order, freezes the Research candidates between them, makes sure the
replay Automation needs exists, and remembers where it is.  This module is only the vocabulary and the legal moves: no database,
no threads, no manager.  Every transition is named, so a state change is never hidden.

    CREATED -> RESEARCH_RUNNING -> CANDIDATES_FROZEN -> COVERAGE_CHECKING -> AUTOMATION_READY -> AUTOMATION_RUNNING -> COMPLETED
                  |   ^                                   |     ^                                      |   ^
                  v   |                                   v     |                                      v   |
            RESEARCH_FAILED                      COVERAGE_REQUIRED -> COVERAGE_BUILDING        AUTOMATION_FAILED
                  (retry)                        (user, or the explicit auto-build option)          (retry)

``NO_CANDIDATES`` (Research finished but handed over nothing) and ``CANCELLED`` end a pipeline; a cancelled one can be restarted
and resumes from what already exists, because earlier stages are never repeated when their result is already stored.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Optional, Sequence

CREATED = "CREATED"
RESEARCH_RUNNING = "RESEARCH_RUNNING"
RESEARCH_FAILED = "RESEARCH_FAILED"
CANDIDATES_FROZEN = "CANDIDATES_FROZEN"
NO_CANDIDATES = "NO_CANDIDATES"
COVERAGE_CHECKING = "COVERAGE_CHECKING"
COVERAGE_REQUIRED = "COVERAGE_REQUIRED"
COVERAGE_BUILDING = "COVERAGE_BUILDING"
AUTOMATION_READY = "AUTOMATION_READY"
AUTOMATION_RUNNING = "AUTOMATION_RUNNING"
AUTOMATION_FAILED = "AUTOMATION_FAILED"
COMPLETED = "COMPLETED"
CANCELLED = "CANCELLED"

STATES = (
    CREATED, RESEARCH_RUNNING, RESEARCH_FAILED, CANDIDATES_FROZEN, NO_CANDIDATES, COVERAGE_CHECKING, COVERAGE_REQUIRED,
    COVERAGE_BUILDING, AUTOMATION_READY, AUTOMATION_RUNNING, AUTOMATION_FAILED, COMPLETED, CANCELLED,
)

# A child job (Research, a coverage build, Automation) is running: the pipeline is waiting for it.
JOB_STATES = frozenset({RESEARCH_RUNNING, COVERAGE_BUILDING, AUTOMATION_RUNNING})
# Nothing is running and nothing needs the user: the driver moves the pipeline on by itself.
AUTO_STATES = frozenset({CREATED, CANDIDATES_FROZEN, COVERAGE_CHECKING, AUTOMATION_READY})
# Stopped, needs the user (retry / build / cancel).
WAITING_STATES = frozenset({RESEARCH_FAILED, COVERAGE_REQUIRED, AUTOMATION_FAILED})
TERMINAL_STATES = frozenset({COMPLETED, CANCELLED, NO_CANDIDATES})
# The driver has work to do in these.
DRIVEN_STATES = JOB_STATES | AUTO_STATES

EV_START = "start"
EV_RESEARCH_COMPLETE = "research_complete"
EV_NO_CANDIDATES = "no_candidates"
EV_RESEARCH_FAILED = "research_failed"
EV_RETRY_RESEARCH = "retry_research"
EV_CHECK_COVERAGE = "check_coverage"
EV_COVERAGE_COMPLETE = "coverage_complete"
EV_COVERAGE_MISSING = "coverage_missing"
EV_BUILD_COVERAGE = "build_coverage"
EV_BUILD_COMPLETE = "build_complete"
EV_BUILD_FAILED = "build_failed"
EV_START_AUTOMATION = "start_automation"
EV_AUTOMATION_COMPLETE = "automation_complete"
EV_AUTOMATION_FAILED = "automation_failed"
EV_RETRY_AUTOMATION = "retry_automation"
EV_RECHECK_COVERAGE = "recheck_coverage"
EV_CANCEL = "cancel"
EV_RESTART = "restart"

_CANCELLABLE = (CREATED, RESEARCH_RUNNING, RESEARCH_FAILED, CANDIDATES_FROZEN, COVERAGE_CHECKING, COVERAGE_REQUIRED, COVERAGE_BUILDING,
                AUTOMATION_READY, AUTOMATION_RUNNING, AUTOMATION_FAILED)

TRANSITIONS: Mapping[tuple[str, str], str] = {
    (CREATED, EV_START): RESEARCH_RUNNING,
    (RESEARCH_RUNNING, EV_RESEARCH_COMPLETE): CANDIDATES_FROZEN,
    (RESEARCH_RUNNING, EV_NO_CANDIDATES): NO_CANDIDATES,
    (RESEARCH_RUNNING, EV_RESEARCH_FAILED): RESEARCH_FAILED,
    (RESEARCH_FAILED, EV_RETRY_RESEARCH): RESEARCH_RUNNING,
    (CANDIDATES_FROZEN, EV_CHECK_COVERAGE): COVERAGE_CHECKING,
    (COVERAGE_CHECKING, EV_COVERAGE_COMPLETE): AUTOMATION_READY,
    (COVERAGE_CHECKING, EV_COVERAGE_MISSING): COVERAGE_REQUIRED,
    (COVERAGE_REQUIRED, EV_BUILD_COVERAGE): COVERAGE_BUILDING,          # the user's button, or the explicit auto-build option
    (COVERAGE_BUILDING, EV_BUILD_COMPLETE): COVERAGE_CHECKING,          # a build is never trusted: the same preflight is run again
    (COVERAGE_BUILDING, EV_BUILD_FAILED): COVERAGE_REQUIRED,            # the pipeline stays at the coverage stage
    (AUTOMATION_READY, EV_START_AUTOMATION): AUTOMATION_RUNNING,
    (AUTOMATION_RUNNING, EV_AUTOMATION_COMPLETE): COMPLETED,
    (AUTOMATION_RUNNING, EV_AUTOMATION_FAILED): AUTOMATION_FAILED,
    (AUTOMATION_FAILED, EV_RETRY_AUTOMATION): AUTOMATION_READY,         # only Automation is retried; earlier stages are not repeated
    (AUTOMATION_FAILED, EV_RECHECK_COVERAGE): COVERAGE_CHECKING,        # unless Automation failed because replay is missing
    (CANCELLED, EV_RESTART): CREATED,
    **{(state, EV_CANCEL): CANCELLED for state in _CANCELLABLE},
}

# What the user may do from a state (the buttons the pipeline page offers).
ACTIONS: Mapping[str, tuple[str, ...]] = {
    CREATED: (EV_CANCEL,),
    RESEARCH_RUNNING: (EV_CANCEL,),
    RESEARCH_FAILED: (EV_RETRY_RESEARCH, EV_CANCEL),
    CANDIDATES_FROZEN: (EV_CANCEL,),
    NO_CANDIDATES: (),
    COVERAGE_CHECKING: (EV_CANCEL,),
    COVERAGE_REQUIRED: (EV_BUILD_COVERAGE, EV_CANCEL),
    COVERAGE_BUILDING: (EV_CANCEL,),
    AUTOMATION_READY: (EV_CANCEL,),
    AUTOMATION_RUNNING: (EV_CANCEL,),
    AUTOMATION_FAILED: (EV_RETRY_AUTOMATION, EV_CANCEL),
    COMPLETED: (),
    CANCELLED: (EV_RESTART,),
}

# The jobs indicator speaks the shared vocabulary: idle | running | complete | failed | cancelled (and a pipeline that waits for you).
STATUS_IDLE, STATUS_RUNNING, STATUS_WAITING, STATUS_COMPLETE, STATUS_FAILED, STATUS_CANCELLED = (
    "IDLE", "RUNNING", "WAITING", "COMPLETE", "FAILED", "CANCELLED")


class InvalidTransition(ValueError):
    """The event is not legal in the pipeline's current state."""

    def __init__(self, state: str, event: str) -> None:
        super().__init__(f"A pipeline in {state} cannot {event.replace('_', ' ')}")
        self.state, self.event = state, event


def transition(state: str, event: str) -> str:
    """The state ``event`` leads to from ``state``; anything not listed in :data:`TRANSITIONS` is refused."""
    try:
        return TRANSITIONS[(state, event)]
    except KeyError:
        raise InvalidTransition(state, event) from None


def can(state: str, event: str) -> bool:
    return (state, event) in TRANSITIONS


def job_status(state: str) -> str:
    """The shared job-vocabulary status of a pipeline in ``state``."""
    if state in (COMPLETED,):
        return STATUS_COMPLETE
    if state == CANCELLED:
        return STATUS_CANCELLED
    if state in (RESEARCH_FAILED, AUTOMATION_FAILED, NO_CANDIDATES):
        return STATUS_FAILED
    if state == COVERAGE_REQUIRED:
        return STATUS_WAITING
    return STATUS_RUNNING


# ---------------------------------------------------------------------------------------------------------------------------
# Stages (the timeline the pipeline page shows)
# ---------------------------------------------------------------------------------------------------------------------------

STAGE_RESEARCH, STAGE_CANDIDATES, STAGE_COVERAGE, STAGE_AUTOMATION, STAGE_FINAL = (
    "research", "candidates", "coverage", "automation", "final")
STAGE_LABELS: Mapping[str, str] = {
    STAGE_RESEARCH: "Research", STAGE_CANDIDATES: "Candidate Selection", STAGE_COVERAGE: "Replay Coverage",
    STAGE_AUTOMATION: "Automation", STAGE_FINAL: "Final",
}
PENDING, RUNNING, WAITING, COMPLETE, FAILED, CANCELLED_STAGE, SKIPPED = (
    "pending", "running", "waiting", "complete", "failed", "cancelled", "skipped")

# The stage a state belongs to, and how that stage looks while the pipeline is in it.
_ACTIVE: Mapping[str, tuple[str, str]] = {
    CREATED: (STAGE_RESEARCH, PENDING),
    RESEARCH_RUNNING: (STAGE_RESEARCH, RUNNING), RESEARCH_FAILED: (STAGE_RESEARCH, FAILED),
    CANDIDATES_FROZEN: (STAGE_CANDIDATES, RUNNING), NO_CANDIDATES: (STAGE_CANDIDATES, FAILED),
    COVERAGE_CHECKING: (STAGE_COVERAGE, RUNNING), COVERAGE_REQUIRED: (STAGE_COVERAGE, WAITING),
    COVERAGE_BUILDING: (STAGE_COVERAGE, RUNNING),
    AUTOMATION_READY: (STAGE_AUTOMATION, PENDING), AUTOMATION_RUNNING: (STAGE_AUTOMATION, RUNNING),
    AUTOMATION_FAILED: (STAGE_AUTOMATION, FAILED), COMPLETED: (STAGE_FINAL, COMPLETE),
}
STAGE_ORDER = (STAGE_RESEARCH, STAGE_CANDIDATES, STAGE_COVERAGE, STAGE_AUTOMATION, STAGE_FINAL)


def stage_timeline(state: str, *, reached: Optional[Sequence[str]] = None, cancelled_at: Optional[str] = None) -> list[dict[str, Any]]:
    """Each stage's status for a pipeline in ``state``: earlier stages complete, the current one as its state says, later ones pending.

    A cancelled pipeline shows the stage it was cancelled in (``cancelled_at``, a stage key) as cancelled; stages it had already
    finished (``reached``, the stages completed before) stay complete.
    """
    if state == CANCELLED:
        done = set(reached or ())
        return [{"key": key, "label": STAGE_LABELS[key],
                 "status": COMPLETE if key in done else (CANCELLED_STAGE if key == cancelled_at else PENDING)} for key in STAGE_ORDER]
    stage, status = _ACTIVE[state]
    index = STAGE_ORDER.index(stage)
    out = []
    for position, key in enumerate(STAGE_ORDER):
        if position < index:
            out.append({"key": key, "label": STAGE_LABELS[key], "status": COMPLETE})
        elif position == index:
            out.append({"key": key, "label": STAGE_LABELS[key], "status": status})
        else:
            out.append({"key": key, "label": STAGE_LABELS[key], "status": PENDING})
    return out


def stage_of(state: str) -> str:
    return _ACTIVE[state][0] if state in _ACTIVE else STAGE_FINAL


def completed_stages(state: str) -> list[str]:
    """The stages finished before a pipeline in ``state`` (used to keep them complete when it is cancelled)."""
    if state not in _ACTIVE:
        return []
    stage, status = _ACTIVE[state]
    index = STAGE_ORDER.index(stage)
    return list(STAGE_ORDER[:index]) + ([stage] if status == COMPLETE and stage != STAGE_FINAL else [])


# ---------------------------------------------------------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------------------------------------------------------


def _stable_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def pipeline_identity(
    research_config: Mapping[str, Any], selection: str, automation_template: Mapping[str, Any], auto_build_coverage: bool,
) -> str:
    """``PIPE-`` + hash of everything the pipeline will do: the Research configuration, how candidates are handed over, the
    deployment search and whether missing coverage is built automatically.  Status, timestamps and results are not identity."""
    payload = {"research": research_config, "selection": selection, "automation": automation_template,
               "auto_build_coverage": bool(auto_build_coverage)}
    return "PIPE-" + hashlib.sha256(_stable_json(payload).encode("utf-8")).hexdigest()[:12]
