"""One background job for the sensitivity study, on the shared study lifecycle (deduplication, 409, cancel, cleanup)."""
from src.baseline.engine import BaselineCancelled
from src.research.signal_validation.runner import StudyBusy, StudyManager
from src.sensitivity.engine import run_sensitivity

sensitivity_manager = StudyManager(engine=run_sensitivity, cancelled=BaselineCancelled,
                                   label="Simulator Sensitivity", guard_owner="simulator_sensitivity")

__all__ = ["StudyBusy", "sensitivity_manager"]

# Independent result slot, identity family, cancellation flag and shared store guard.
from src.sensitivity.next_bar_be import run_next_bar_be
next_bar_be_manager = StudyManager(engine=run_next_bar_be, cancelled=BaselineCancelled,
                                  label="S3 Next-Bar BE", guard_owner="next_bar_be")
