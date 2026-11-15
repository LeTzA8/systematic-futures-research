"""Worker lifecycle: requests stay exclusive until database cleanup has finished."""
import threading

import pytest

import src.research.signal_validation.runner as runner
from src.research.signal_validation.config import StudyRequest


@pytest.mark.parametrize("outcome", ["COMPLETE", "FAILED", "CANCELLED"])
def test_cleanup_retains_active_request_and_delays_terminal_result(monkeypatch, outcome):
    closing, release = threading.Event(), threading.Event()

    class Connection:
        def execute(self, query):
            pass

        def close(self):
            closing.set()
            assert release.wait(5)

    def study(*args, **kwargs):
        if outcome == "FAILED":
            raise RuntimeError("study error")
        if outcome == "CANCELLED":
            raise runner.StudyCancelled("cancelled")
        return {"study_id": "finished"}

    monkeypatch.setattr(runner, "run_study", study)
    manager = runner.StudyManager()
    request = StudyRequest()
    first = manager.start_run(request, Connection)
    try:
        assert closing.wait(5)
        assert manager.is_running()
        assert manager.get_status()["status"] not in runner.TERMINAL
        assert manager.get_result() is None
        assert manager.start_run(request, Connection)["request_id"] == first["request_id"]
        with pytest.raises(runner.StudyBusy):
            manager.start_run(StudyRequest(seed=99), Connection)
    finally:
        release.set()
        manager._thread.join(5)
    assert not manager._thread.is_alive()
    assert manager.get_status()["status"] == outcome
    assert not manager.is_running()
    assert (manager.get_result() is not None) == (outcome == "COMPLETE")


def test_cleanup_failure_terminates_job_without_publishing_result(monkeypatch):
    class Connection:
        def execute(self, query):
            pass

        def close(self):
            raise RuntimeError("cleanup error")

    monkeypatch.setattr(runner, "run_study", lambda *args, **kwargs: {"study_id": "finished"})
    manager = runner.StudyManager()
    manager.start_run(StudyRequest(), Connection)
    manager._thread.join(5)
    assert manager.get_status()["status"] == "FAILED"
    assert manager.get_status()["error"] == "cleanup error"
    assert not manager.is_running()
    assert manager.get_result() is None
