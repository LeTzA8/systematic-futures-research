"""The Research -> Automation pipeline state machine and request identity (pure: no database, no engine)."""

from __future__ import annotations

import pytest

from src.workflow import machine as m
from src.workflow.request import PipelineRequestError, parse_pipeline_request

REQUEST = {"research": {}, "handoff": {"selection": "pareto"},
           "automation": {"exit_space": {"target_rs": [2.0], "strategies": {"fixed_target": {}}}}}


def test_the_states_are_exactly_the_documented_ones():
    assert set(m.STATES) == {
        "CREATED", "RESEARCH_RUNNING", "RESEARCH_FAILED", "CANDIDATES_FROZEN", "NO_CANDIDATES", "COVERAGE_CHECKING", "COVERAGE_REQUIRED",
        "COVERAGE_BUILDING", "AUTOMATION_READY", "AUTOMATION_RUNNING", "AUTOMATION_FAILED", "COMPLETED", "CANCELLED"}
    assert all(state in m.ACTIONS for state in m.STATES)


def test_the_happy_path_visits_every_stage_in_order_and_each_move_is_named():
    state, trail = m.CREATED, []
    for event in (m.EV_START, m.EV_RESEARCH_COMPLETE, m.EV_CHECK_COVERAGE, m.EV_COVERAGE_COMPLETE, m.EV_START_AUTOMATION,
                  m.EV_AUTOMATION_COMPLETE):
        state = m.transition(state, event)
        trail.append(state)
    assert trail == [m.RESEARCH_RUNNING, m.CANDIDATES_FROZEN, m.COVERAGE_CHECKING, m.AUTOMATION_READY, m.AUTOMATION_RUNNING, m.COMPLETED]


def test_missing_coverage_pauses_and_a_build_always_returns_to_the_same_preflight():
    assert m.transition(m.COVERAGE_CHECKING, m.EV_COVERAGE_MISSING) == m.COVERAGE_REQUIRED
    assert m.transition(m.COVERAGE_REQUIRED, m.EV_BUILD_COVERAGE) == m.COVERAGE_BUILDING
    assert m.transition(m.COVERAGE_BUILDING, m.EV_BUILD_COMPLETE) == m.COVERAGE_CHECKING          # never straight to Automation
    assert m.transition(m.COVERAGE_BUILDING, m.EV_BUILD_FAILED) == m.COVERAGE_REQUIRED            # stays at the coverage stage
    assert m.COVERAGE_REQUIRED not in m.DRIVEN_STATES and m.COVERAGE_REQUIRED in m.WAITING_STATES


def test_a_failed_stage_can_be_retried_without_repeating_earlier_ones():
    assert m.transition(m.RESEARCH_FAILED, m.EV_RETRY_RESEARCH) == m.RESEARCH_RUNNING
    assert m.transition(m.AUTOMATION_FAILED, m.EV_RETRY_AUTOMATION) == m.AUTOMATION_READY          # not CREATED, not Research
    assert m.transition(m.AUTOMATION_FAILED, m.EV_RECHECK_COVERAGE) == m.COVERAGE_CHECKING


def test_illegal_moves_are_refused():
    for state, event in ((m.COMPLETED, m.EV_CANCEL), (m.CANCELLED, m.EV_START_AUTOMATION), (m.CREATED, m.EV_START_AUTOMATION),
                         (m.RESEARCH_RUNNING, m.EV_BUILD_COVERAGE), (m.COVERAGE_REQUIRED, m.EV_START_AUTOMATION),
                         (m.NO_CANDIDATES, m.EV_RETRY_RESEARCH), (m.AUTOMATION_RUNNING, m.EV_RETRY_AUTOMATION)):
        with pytest.raises(m.InvalidTransition):
            m.transition(state, event)
        assert not m.can(state, event)


def test_every_unfinished_state_can_be_cancelled_and_a_cancelled_pipeline_can_restart():
    for state in (m.CREATED, m.RESEARCH_RUNNING, m.RESEARCH_FAILED, m.CANDIDATES_FROZEN, m.COVERAGE_CHECKING, m.COVERAGE_REQUIRED,
                  m.COVERAGE_BUILDING, m.AUTOMATION_READY, m.AUTOMATION_RUNNING, m.AUTOMATION_FAILED):
        assert m.transition(state, m.EV_CANCEL) == m.CANCELLED
    assert m.transition(m.CANCELLED, m.EV_RESTART) == m.CREATED
    assert m.EV_CANCEL not in m.ACTIONS[m.COMPLETED] and m.ACTIONS[m.CANCELLED] == (m.EV_RESTART,)


def test_status_vocabulary_for_the_jobs_indicator():
    assert m.job_status(m.RESEARCH_RUNNING) == m.job_status(m.COVERAGE_BUILDING) == m.STATUS_RUNNING
    assert m.job_status(m.COVERAGE_REQUIRED) == m.STATUS_WAITING
    assert {m.job_status(s) for s in (m.RESEARCH_FAILED, m.AUTOMATION_FAILED, m.NO_CANDIDATES)} == {m.STATUS_FAILED}
    assert (m.job_status(m.COMPLETED), m.job_status(m.CANCELLED)) == (m.STATUS_COMPLETE, m.STATUS_CANCELLED)


def test_the_stage_timeline_marks_finished_current_and_pending_stages():
    def statuses(state, **kw):
        return {s["key"]: s["status"] for s in m.stage_timeline(state, **kw)}
    assert statuses(m.RESEARCH_RUNNING) == {"research": "running", "candidates": "pending", "coverage": "pending", "automation": "pending", "final": "pending"}
    assert statuses(m.COVERAGE_REQUIRED) == {"research": "complete", "candidates": "complete", "coverage": "waiting", "automation": "pending", "final": "pending"}
    assert statuses(m.AUTOMATION_RUNNING)["coverage"] == "complete" and statuses(m.AUTOMATION_RUNNING)["automation"] == "running"
    assert statuses(m.COMPLETED) == {"research": "complete", "candidates": "complete", "coverage": "complete", "automation": "complete", "final": "complete"}
    assert statuses(m.AUTOMATION_FAILED)["research"] == "complete" and statuses(m.AUTOMATION_FAILED)["automation"] == "failed"
    cancelled = statuses(m.CANCELLED, reached=m.completed_stages(m.COVERAGE_REQUIRED), cancelled_at=m.stage_of(m.COVERAGE_REQUIRED))
    assert cancelled["research"] == "complete" and cancelled["coverage"] == "cancelled" and cancelled["automation"] == "pending"


# --- request + identity ---------------------------------------------------------------------------------------------------------


def test_the_pipeline_request_reuses_the_engines_parsers_and_has_a_deterministic_identity():
    first = parse_pipeline_request(REQUEST)
    again = parse_pipeline_request({**REQUEST, "research": {"workers": 4}})          # parallelism is never identity
    assert first.pipeline_id == again.pipeline_id and first.pipeline_id.startswith("PIPE-")
    assert parse_pipeline_request(REQUEST).stored_config() == first.stored_config()


def test_identity_changes_with_research_selection_deployment_and_the_coverage_option_but_not_with_status():
    base = parse_pipeline_request(REQUEST).pipeline_id
    assert parse_pipeline_request({**REQUEST, "research": {"max_depth": 1}}).pipeline_id != base
    assert parse_pipeline_request({**REQUEST, "handoff": {"selection": "all_retained"}}).pipeline_id != base
    assert parse_pipeline_request({**REQUEST, "automation": {"exit_space": {"target_rs": [1.0, 2.0], "strategies": {"fixed_target": {}}}}}).pipeline_id != base
    assert parse_pipeline_request({**REQUEST, "automation": {**REQUEST["automation"], "account_space": {"dlls_usd": [None, 1000.0]}}}).pipeline_id != base
    assert parse_pipeline_request({**REQUEST, "coverage": {"auto_build": True}}).pipeline_id != base


def test_the_default_is_pareto_and_no_automatic_replay_build():
    request = parse_pipeline_request({"research": {}, "automation": {}})
    assert request.selection == "pareto" and request.auto_build_coverage is False


@pytest.mark.parametrize("bad, message", [
    ("nope", "JSON object"), ({"candidates": []}, "Unknown field"), ({"research": {"force": True}}, "never forces"),
    ({"research": {"target_r": -1}}, "Research:"), ({"handoff": {"selection": "selected"}}, "handoff.selection"),
    ({"handoff": {"selection": "pareto", "x": 1}}, "handoff must be"), ({"coverage": {"auto_build": "yes"}}, "true or false"),
    ({"coverage": {"build": True}}, "coverage must be"), ({"automation": {"candidates": []}}, "Unknown automation field"),
    ({"automation": {"exit_space": {"target_rs": [2.0], "strategies": {}}}}, "Automation:"),
])
def test_invalid_pipeline_requests_are_refused_by_the_engines_own_rules(bad, message):
    with pytest.raises(PipelineRequestError, match=message):
        parse_pipeline_request(bad)
