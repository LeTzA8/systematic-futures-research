"""Thread-safe background execution manager for Combination Research runs.

Guarantees run isolation (at most one run active at any time), non-blocking
asynchronous background execution, fine-grained progress reporting, and clean cancellation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import logging
import math
from pathlib import Path
import threading
import time
from typing import Any

from src.research.combination_config import DEFAULT_DISCOVERY_END, DEFAULT_MAX_DEPTH, DEFAULT_MIN_DECIDED, DEFAULT_MIN_RETAINED_PCT
from src.research.combination_matrix import CombinationSearchError
from src.research.combination_search import SearchConfig, plan_search, run_search
from src.research_db import DEFAULT_DB_PATH, init_research_db

logger = logging.getLogger("combination_runner")

# Lifecycle status states
STATUS_IDLE = "IDLE"
STATUS_PREPARING = "PREPARING"
STATUS_BUILDING_MATRIX = "BUILDING RULE MATRIX"
STATUS_SEARCHING_DEPTH_1 = "SEARCHING DEPTH 1"
STATUS_SEARCHING_DEPTH_2 = "SEARCHING DEPTH 2"
STATUS_SEARCHING_DEPTH_3 = "SEARCHING DEPTH 3"
STATUS_RANKING = "RANKING"
STATUS_CONFIRMATION = "CONFIRMATION"
STATUS_PERSISTING = "PERSISTING"
STATUS_COMPLETE = "COMPLETE"
STATUS_FAILED = "FAILED"
STATUS_CANCELLED = "CANCELLED"

RUNNING_STATUSES = frozenset({
    STATUS_PREPARING,
    STATUS_BUILDING_MATRIX,
    STATUS_SEARCHING_DEPTH_1,
    STATUS_SEARCHING_DEPTH_2,
    STATUS_SEARCHING_DEPTH_3,
    STATUS_RANKING,
    STATUS_CONFIRMATION,
    STATUS_PERSISTING,
})

STAGE_LABELS = {
    STATUS_IDLE: "Ready",
    STATUS_PREPARING: "Preparing",
    STATUS_BUILDING_MATRIX: "Building predicate matrix",
    STATUS_SEARCHING_DEPTH_1: "Depth-1 combinations",
    STATUS_SEARCHING_DEPTH_2: "Depth-2 combinations",
    STATUS_SEARCHING_DEPTH_3: "Depth-3 combinations",
    STATUS_RANKING: "Ranking and Pareto construction",
    STATUS_CONFIRMATION: "Confirmation evaluation",
    STATUS_PERSISTING: "Persistence",
    STATUS_COMPLETE: "Complete",
    STATUS_FAILED: "Failed",
    STATUS_CANCELLED: "Cancelled",
}


def calculate_progress_metrics(
    *,
    completed_work: int,
    total_work: int,
    elapsed_seconds: float,
    status: str,
) -> dict[str, float | None]:
    """Derive deterministic enumeration progress and a conservative ETA."""
    completed = max(0, int(completed_work or 0))
    total = max(0, int(total_work or 0))
    elapsed = max(0.0, float(elapsed_seconds or 0.0))
    normalized_status = str(status).upper()

    if normalized_status == STATUS_COMPLETE:
        return {"progress_pct": 100.0, "estimated_remaining_seconds": 0.0}

    progress_pct = min(100.0, completed / total * 100.0) if total > 0 else 0.0
    eta = None
    if (
        normalized_status in RUNNING_STATUSES
        and total > completed > 0
        and completed >= 100
        and elapsed >= 2.0
    ):
        throughput = completed / elapsed
        if math.isfinite(throughput) and throughput > 0:
            remaining = (total - completed) / throughput
            if math.isfinite(remaining) and remaining >= 0:
                eta = remaining
    return {"progress_pct": progress_pct, "estimated_remaining_seconds": eta}


@dataclass
class RunState:
    status: str = STATUS_IDLE
    message: str = "Ready"
    run_id: str | None = None
    started_at: str | None = None
    completed_at: str | None = None
    runtime_seconds: float = 0.0
    progress_pct: float = 0.0
    error: str | None = None
    result: dict[str, Any] | None = None
    config: dict[str, Any] = field(default_factory=dict)
    stage: str = "idle"
    stage_label: str = "Ready"
    completed_work: int = 0
    total_work: int = 0
    evaluated_combinations: int = 0
    eligible_candidates: int = 0
    current_depth: int | None = None
    elapsed_seconds: float = 0.0
    estimated_remaining_seconds: float | None = None

    def to_dict(self, *, now: datetime | None = None) -> dict[str, Any]:
        d = asdict(self)
        if self.status in RUNNING_STATUSES and self.started_at:
            started = datetime.fromisoformat(self.started_at)
            elapsed = ((now or datetime.now(timezone.utc)) - started).total_seconds()
        else:
            elapsed = self.runtime_seconds
        elapsed = max(0.0, float(elapsed or 0.0))
        metrics = calculate_progress_metrics(
            completed_work=self.completed_work,
            total_work=self.total_work,
            elapsed_seconds=elapsed,
            status=self.status,
        )
        d.update(metrics)
        d["elapsed_seconds"] = elapsed
        d["stage"] = self.status.lower().replace(" ", "_")
        d["stage_label"] = STAGE_LABELS.get(self.status, self.status.title())
        if self.result:
            # Avoid sending gigantic raw results in status poll
            summary_result = {k: v for k, v in self.result.items() if k not in ("results", "discovery")}
            d["result"] = summary_result
        return d


class CombinationRunManager:
    """Singleton process-level manager for manual combination research execution."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cancel_flag = threading.Event()
        self._thread: threading.Thread | None = None
        self._state = RunState()

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return self._state.to_dict()

    def is_running(self) -> bool:
        with self._lock:
            return self._state.status in RUNNING_STATUSES

    def cancel_run(self) -> dict[str, Any]:
        with self._lock:
            if not self.is_running():
                return {"success": False, "message": "No combination search is currently running"}
            self._cancel_flag.set()
            self._state.message = "Cancellation requested..."
            return {"success": True, "message": "Cancellation requested"}

    def start_run(
        self,
        config: SearchConfig,
        db_path: Path | str = DEFAULT_DB_PATH,
        force: bool = False,
    ) -> dict[str, Any]:
        """Initiate an isolated background combination search.

        Raises:
            CombinationSearchError: If a run is already active.
        """
        with self._lock:
            if self.is_running():
                raise CombinationSearchError(
                    f"A combination research run is already active (run_id: {self._state.run_id}, status: {self._state.status})"
                )

            self._cancel_flag.clear()
            now_iso = datetime.now(timezone.utc).isoformat()
            self._state = RunState(
                status=STATUS_PREPARING,
                message="Preparing search environment...",
                started_at=now_iso,
                config=config.to_record(),
                stage="preparing",
                stage_label=STAGE_LABELS[STATUS_PREPARING],
            )

            # Start worker thread
            self._thread = threading.Thread(
                target=self._worker,
                args=(config, Path(db_path), force),
                name="CombinationSearchWorker",
                daemon=True,
            )
            self._thread.start()

            return self._state.to_dict()

    def _update_state(self, status: str, message: str, progress_pct: float | None = None, **kwargs: Any) -> None:
        with self._lock:
            self._state.status = status
            self._state.message = message
            if progress_pct is not None:
                self._state.progress_pct = progress_pct
            for k, v in kwargs.items():
                setattr(self._state, k, v)

    def _worker(self, config: SearchConfig, db_path: Path, force: bool) -> None:
        t0 = time.perf_counter()
        con = None
        try:
            self._update_state(STATUS_PREPARING, "Connecting to research database...", progress_pct=5.0)
            con = init_research_db(db_path)

            def cancel_check() -> bool:
                return self._cancel_flag.is_set()

            if cancel_check():
                raise CombinationSearchError("Search cancelled before start")

            self._update_state(STATUS_BUILDING_MATRIX, "Loading population and building predicate matrix...", progress_pct=10.0)
            plan = plan_search(con, config)

            depth_totals = {int(row["depth"]): int(row["after_pruning"]) for row in plan.search_space}
            depth_offsets: dict[int, int] = {}
            offset = 0
            for depth in sorted(depth_totals):
                depth_offsets[depth] = offset
                offset += depth_totals[depth]
            self._update_state(
                STATUS_SEARCHING_DEPTH_1,
                "Evaluating discovery combinations...",
                completed_work=0,
                total_work=plan.total_candidates,
                evaluated_combinations=0,
                current_depth=1,
            )

            if cancel_check():
                raise CombinationSearchError("Search cancelled after planning")

            def progress_callback(msg: str) -> None:
                logger.info("[CombinationRun] %s", msg)
                lower = msg.lower()
                if "depth 1:" in lower:
                    self._update_state(STATUS_SEARCHING_DEPTH_1, msg.strip())
                elif "depth 2:" in lower:
                    self._update_state(STATUS_SEARCHING_DEPTH_2, msg.strip())
                elif "depth 3:" in lower:
                    self._update_state(STATUS_SEARCHING_DEPTH_3, msg.strip())
                elif "ranking eligible" in lower:
                    self._update_state(STATUS_RANKING, msg.strip())
                elif "evaluating confirmation" in lower or "confirmation candidates:" in lower:
                    self._update_state(STATUS_CONFIRMATION, msg.strip())
                elif "preparing persisted" in lower or "persisting research" in lower:
                    self._update_state(STATUS_PERSISTING, msg.strip())
                elif "eligible candidates:" in lower:
                    value = int(msg.split(":", 1)[1].strip().replace(",", ""))
                    self._update_state(STATUS_RANKING, msg.strip(), eligible_candidates=value)
                elif "searching discovery" in lower:
                    self._update_state(STATUS_SEARCHING_DEPTH_1, "Evaluating discovery combinations...")

            def work_callback(depth: int, completed: int, _depth_total: int) -> None:
                status = {
                    1: STATUS_SEARCHING_DEPTH_1,
                    2: STATUS_SEARCHING_DEPTH_2,
                    3: STATUS_SEARCHING_DEPTH_3,
                }.get(depth, f"SEARCHING DEPTH {depth}")
                evaluated = depth_offsets.get(depth, 0) + completed
                self._update_state(
                    status,
                    f"Depth {depth}: {completed:,} / {depth_totals.get(depth, _depth_total):,} combinations",
                    completed_work=evaluated,
                    total_work=plan.total_candidates,
                    evaluated_combinations=evaluated,
                    current_depth=depth,
                )

            setattr(progress_callback, "work_callback", work_callback)

            result = run_search(
                con,
                config,
                persist=True,
                force=force,
                progress=progress_callback,
                plan=plan,
                cancel_check=cancel_check,
            )

            runtime = time.perf_counter() - t0
            now_iso = datetime.now(timezone.utc).isoformat()
            self._update_state(
                STATUS_COMPLETE,
                f"Run {result.get('run_id')} complete in {runtime:.1f}s ({result['candidates_evaluated']:,} evaluated, {result['eligible_candidates']:,} eligible)",
                progress_pct=100.0,
                run_id=result.get("run_id"),
                completed_at=now_iso,
                runtime_seconds=runtime,
                result=result,
                completed_work=plan.total_candidates,
                total_work=plan.total_candidates,
                evaluated_combinations=result["candidates_evaluated"],
                eligible_candidates=result["eligible_candidates"],
            )

        except CombinationSearchError as exc:
            runtime = time.perf_counter() - t0
            now_iso = datetime.now(timezone.utc).isoformat()
            if "cancelled" in str(exc).lower():
                logger.info("Combination search cancelled: %s", exc)
                self._update_state(STATUS_CANCELLED, "Search was cancelled by user.", completed_at=now_iso, runtime_seconds=runtime, error=str(exc))
            else:
                logger.error("Combination search failed: %s", exc)
                self._update_state(STATUS_FAILED, str(exc), completed_at=now_iso, runtime_seconds=runtime, error=str(exc))
        except Exception as exc:
            runtime = time.perf_counter() - t0
            now_iso = datetime.now(timezone.utc).isoformat()
            logger.exception("Unexpected error in combination search worker")
            self._update_state(STATUS_FAILED, f"Unexpected error: {exc}", completed_at=now_iso, runtime_seconds=runtime, error=str(exc))
        finally:
            if con is not None:
                try:
                    con.close()
                except Exception:
                    pass


# Global singleton instance
run_manager = CombinationRunManager()
