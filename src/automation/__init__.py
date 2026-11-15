"""Automation workflow domain package.

Research finds promising strategies: a candidate is SetupDefinition + RiskPolicy + Direction.  Automation takes those
fixed candidates and exhaustively tests how to deploy them (target R, exit management, break-even, trailing stops, arming
thresholds, DLL, one trade per session, minimum trading days).  It never re-searches the candidate itself.

A Candidate Pool combines frozen Research outputs from one or several Research runs (``candidate_pool``); the Research ->
Automation pipeline that runs both engines in order lives in ``src.workflow``.
"""

from src.automation.candidate_pool import FrozenCandidatePool, build_pool, describe_pool, resolve_research_runs
from src.automation.candidates import (
    CandidateSource,
    ResearchCandidate,
    normalize_candidates,
    resolve_candidate_source,
)
from src.automation.config import (
    AUTOMATION_ENGINE_VERSION,
    AUTOMATION_SCHEMA_VERSION,
    AccountSearchSpace,
    AutomationConfig,
    AutomationConfigError,
    BaseRuleBookConfig,
    ExecutionConfig,
    PeriodsConfig,
    parse_automation_config,
)
from src.automation.exit_space import ExitConfig, ExitSearchSpace
from src.automation.grid import (
    AccountConfig,
    DeploymentConfig,
    count_configurations,
    iter_deployments,
)

__all__ = [
    "AUTOMATION_ENGINE_VERSION",
    "AUTOMATION_SCHEMA_VERSION",
    "AccountConfig",
    "AccountSearchSpace",
    "AutomationConfig",
    "AutomationConfigError",
    "BaseRuleBookConfig",
    "CandidateSource",
    "DeploymentConfig",
    "ExecutionConfig",
    "ExitConfig",
    "ExitSearchSpace",
    "FrozenCandidatePool",
    "PeriodsConfig",
    "ResearchCandidate",
    "build_pool",
    "count_configurations",
    "describe_pool",
    "iter_deployments",
    "normalize_candidates",
    "parse_automation_config",
    "resolve_candidate_source",
    "resolve_research_runs",
]
