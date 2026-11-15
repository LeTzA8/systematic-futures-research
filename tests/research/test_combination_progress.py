"""Deterministic progress and ETA tests for Combination Research jobs."""

from datetime import datetime, timedelta, timezone

import pytest

from src.research.combination_runner import (
    RunState,
    STATUS_CANCELLED,
    STATUS_COMPLETE,
    STATUS_SEARCHING_DEPTH_2,
    calculate_progress_metrics,
)


def metrics(completed, total, elapsed, status=STATUS_SEARCHING_DEPTH_2):
    return calculate_progress_metrics(
        completed_work=completed,
        total_work=total,
        elapsed_seconds=elapsed,
        status=status,
    )


def test_no_eta_before_enough_progress() -> None:
    result = metrics(50, 1000, 1.0)
    assert result["progress_pct"] == 5.0
    assert result["estimated_remaining_seconds"] is None


def test_eta_uses_observed_combination_throughput() -> None:
    result = metrics(250, 1000, 10.0)
    assert result["progress_pct"] == 25.0
    assert result["estimated_remaining_seconds"] == pytest.approx(30.0)


def test_progress_is_completed_over_total() -> None:
    assert metrics(612_840, 970_000, 222.0)["progress_pct"] == pytest.approx(63.17938)


@pytest.mark.parametrize(
    ("completed", "total", "elapsed"),
    ((0, 1000, 10.0), (100, 0, 10.0), (100, 1000, 0.0), (-10, 1000, -3.0)),
)
def test_zero_or_invalid_throughput_has_no_eta(completed, total, elapsed) -> None:
    assert metrics(completed, total, elapsed)["estimated_remaining_seconds"] is None


def test_completed_job_reports_100_percent() -> None:
    result = metrics(900, 1000, 12.0, STATUS_COMPLETE)
    assert result == {"progress_pct": 100.0, "estimated_remaining_seconds": 0.0}


def test_cancelled_job_has_no_misleading_eta() -> None:
    result = metrics(500, 1000, 10.0, STATUS_CANCELLED)
    assert result["progress_pct"] == 50.0
    assert result["estimated_remaining_seconds"] is None


def test_status_reload_reconstructs_same_progress_state() -> None:
    started = datetime(2026, 1, 1, tzinfo=timezone.utc)
    now = started + timedelta(seconds=20)
    state = RunState(
        status=STATUS_SEARCHING_DEPTH_2,
        started_at=started.isoformat(),
        completed_work=400,
        total_work=1000,
        evaluated_combinations=400,
        current_depth=2,
    )

    first_poll = state.to_dict(now=now)
    reloaded_poll = state.to_dict(now=now)

    assert first_poll == reloaded_poll
    assert first_poll["progress_pct"] == 40.0
    assert first_poll["elapsed_seconds"] == 20.0
    assert first_poll["estimated_remaining_seconds"] == pytest.approx(30.0)
    assert first_poll["stage"] == "searching_depth_2"
