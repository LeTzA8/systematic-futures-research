"""Bounded in-memory worker following the dashboard manager status/cancel conventions."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import logging
import threading
import time
from typing import Callable, Any

from .config import StudyRequest
from .engine import run_study
from .inference import StudyCancelled

logger = logging.getLogger(__name__)
TERMINAL = {"IDLE", "COMPLETE", "FAILED", "CANCELLED"}


class StudyBusy(RuntimeError):
    pass


class StudyManager:
    def __init__(self, *, engine=None, cancelled=StudyCancelled, label="Signal Validation", guard_owner=None) -> None:
        self._engine = engine
        self._cancelled = cancelled
        self._label = label
        self._guard_owner = guard_owner
        self._lock = threading.RLock()
        self._cancel_flag = threading.Event()
        self._thread: threading.Thread | None = None
        self._state: dict[str,Any] = {"status":"IDLE", "message":"Ready", "progress_pct":0}
        self._result: dict[str,Any] | None = None

    def get_status(self) -> dict[str,Any]:
        with self._lock:
            state = deepcopy(self._state)
            if self.is_running() and state.get("started_at"):
                started = datetime.fromisoformat(state["started_at"])
                state["elapsed_seconds"] = max(0.0, (datetime.now(timezone.utc)-started).total_seconds())
            return state

    def is_running(self) -> bool:
        with self._lock:
            return self._state["status"] not in TERMINAL

    def get_result(self) -> dict[str,Any] | None:
        with self._lock:
            return deepcopy(self._result)

    def cancel_run(self) -> dict[str,Any]:
        with self._lock:
            active = self.is_running()
            if active:
                self._cancel_flag.set()
                self._state["message"] = "Cancellation requested"
            return {"success":active,"message":"Cancellation requested" if active else "No active study"}

    def start_run(self, config: StudyRequest, connection_factory: Callable) -> dict[str,Any]:
        with self._lock:
            if self.is_running():
                if self._state["request_id"] == config.request_id:
                    return self.get_status()
                raise StudyBusy(f"Another {self._label} study is running")
            if self._guard_owner:
                from src.replay.store_guard import replay_store_guard, ReplayStoreBusyError
                try:
                    replay_store_guard.acquire_shared(self._guard_owner)
                except ReplayStoreBusyError as exc:
                    raise StudyBusy(str(exc)) from exc
            self._cancel_flag.clear()
            self._result = None
            self._started = time.monotonic()
            self._state = {"status":"PREPARING", "message":"Preparing read-only study", "progress_pct":0,
                           "started_at":datetime.now(timezone.utc).isoformat(), "request_id":config.request_id,
                           "config":config.to_dict(), "error":None}
            self._thread = threading.Thread(target=self._worker,args=(config,connection_factory),
                                            name=f"{self._label.replace(' ', '')}Worker",daemon=True)
            try:
                self._thread.start()
            except BaseException:
                if self._guard_owner:
                    from src.replay.store_guard import replay_store_guard
                    replay_store_guard.release(self._guard_owner)
                self._state.update(status="FAILED", error="Worker could not start")
                raise
            return self.get_status()

    def _progress(self, message: str, percent: float) -> None:
        with self._lock:
            self._state.update(status="ANALYZING",message=message,progress_pct=percent)

    def _worker(self, config: StudyRequest, factory: Callable) -> None:
        con = None
        result = None
        terminal = {"status": "FAILED", "message": "Study failed"}
        try:
            con = factory()
            con.execute("BEGIN TRANSACTION")
            result = (self._engine or run_study)(con, config, progress=self._progress, cancel=self._cancel_flag.is_set)
            con.execute("ROLLBACK")  # SELECT-only snapshot; nothing to commit
            terminal = {"status": "COMPLETE", "message": "Study complete", "progress_pct": 100,
                        "study_id": result["study_id"]}
        except self._cancelled:
            terminal = {"status": "CANCELLED", "message": "Study cancelled; no results saved"}
        except Exception as exc:
            logger.exception("%s failed", self._label)
            terminal = {"status": "FAILED", "message": "Study failed", "error": str(exc)}
        finally:
            # Remain active until cleanup finishes. Otherwise a new request can replace
            # _state/_started while this worker still owns its cursor and final metadata.
            try:
                if con is not None:
                    con.close()
            except Exception as exc:
                logger.exception("%s connection cleanup failed", self._label)
                terminal = {"status": "FAILED", "message": "Study failed", "error": str(exc)}
            if self._guard_owner:
                from src.replay.store_guard import replay_store_guard
                replay_store_guard.release(self._guard_owner)
            with self._lock:
                if terminal["status"] == "COMPLETE" and self._cancel_flag.is_set():
                    terminal = {"status": "CANCELLED", "message": "Study cancelled; no results saved"}
                self._result = result if terminal["status"] == "COMPLETE" else None
                self._state.update(**terminal, runtime_seconds=time.monotonic()-self._started,
                                   completed_at=datetime.now(timezone.utc).isoformat())


study_manager = StudyManager()
