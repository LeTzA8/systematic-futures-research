"""Reuse dashboard study lifecycle, deduplication, cancellation and cleanup ordering."""
from src.research.signal_validation.runner import StudyManager, StudyBusy
from src.baseline.engine import run_baseline, BaselineCancelled
from src.baseline.exit_diagnostic import run_exit_diagnostic

baseline_manager = StudyManager(engine=run_baseline, cancelled=BaselineCancelled,
                                label="Baseline Comparison", guard_owner="baseline_comparison")

exit_diagnostic_manager = StudyManager(engine=run_exit_diagnostic, cancelled=BaselineCancelled,
    label="Exit Policy Diagnostic", guard_owner="exit_policy_diagnostic")
