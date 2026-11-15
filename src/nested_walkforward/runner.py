"""One background job for the nested walk-forward, on the shared study lifecycle (deduplication, 409, cancel, cleanup)."""
from src.nested_walkforward.engine import WalkForwardCancelled, run_walkforward
from src.research.signal_validation.runner import StudyBusy, StudyManager

walkforward_validation_manager = StudyManager(engine=run_walkforward, cancelled=WalkForwardCancelled,
                                              label="Nested Walk-Forward", guard_owner="nested_walkforward")

__all__ = ["StudyBusy", "walkforward_validation_manager"]
