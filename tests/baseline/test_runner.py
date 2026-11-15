"""Shared job manager retains exclusivity through cleanup and honors cancellation."""
import threading
import pytest
from src.baseline.config import BaselineRequest
from src.baseline.engine import BaselineCancelled
from src.research.signal_validation.runner import StudyManager, StudyBusy
from src.replay.store_guard import replay_store_guard, ReplayStoreBusyError


@pytest.mark.parametrize("terminal", ["COMPLETE","FAILED","CANCELLED"])
def test_duplicate_cleanup_resource_guard_and_cancellation(terminal):
    closing, release=threading.Event(), threading.Event()
    class Connection:
        def execute(self,q): pass
        def close(self): closing.set(); assert release.wait(5)
    def execute(*args,**kwargs):
        if terminal=="FAILED": raise ValueError("bad coverage")
        if terminal=="CANCELLED": raise BaselineCancelled()
        return {"study_id":"s"}
    manager=StudyManager(engine=execute,cancelled=BaselineCancelled,label="Test baseline",guard_owner="test_baseline")
    req=BaselineRequest("r","s","a"*64,trials=10)
    first=manager.start_run(req,Connection)
    try:
        assert closing.wait(5)
        assert manager.is_running() and manager.get_result() is None
        assert manager.start_run(req,Connection)["request_id"] == first["request_id"]
        with pytest.raises(StudyBusy): manager.start_run(BaselineRequest("r","s","a"*64,seed=99),Connection)
        with pytest.raises(ReplayStoreBusyError): replay_store_guard.acquire_exclusive("test_writer")
    finally:
        release.set(); manager._thread.join(5)
    assert manager.get_status()["status"] == terminal
    assert "test_baseline" not in replay_store_guard.holders()["shared"]
    assert (manager.get_result() is not None) == (terminal=="COMPLETE")


def test_cancel_during_cleanup_never_publishes_success():
    closing, release=threading.Event(),threading.Event()
    class Connection:
        def execute(self,q): pass
        def close(self): closing.set(); assert release.wait(5)
    manager=StudyManager(engine=lambda *a,**kw:{"study_id":"s"},cancelled=BaselineCancelled)
    manager.start_run(BaselineRequest("r","s","a"*64),Connection)
    try:
        assert closing.wait(5); assert manager.cancel_run()["success"]
    finally: release.set(); manager._thread.join(5)
    assert manager.get_status()["status"] == "CANCELLED" and manager.get_result() is None
