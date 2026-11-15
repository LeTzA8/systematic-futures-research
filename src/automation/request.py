"""From an Automation request to a frozen :class:`AutomationConfig`, and back to a payload that rebuilds the very same run.

Nothing here is Flask: the dashboard routes and the Research -> Automation pipeline both turn a request into a configuration
through this module, so there is ONE place where a candidate source is resolved, a period policy is applied and a configuration
is validated.  Everything is read-only.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping, Optional

from src.automation.candidate_pool import resolve_automation_periods
from src.automation.candidates import resolve_candidate_source
from src.automation.config import (
    AccountSearchSpace,
    AutomationConfig,
    AutomationConfigError,
    BaseRuleBookConfig,
    ExecutionConfig,
    ExitSearchSpace,
    parse_automation_config,
    parse_base_rulebook,
    parse_execution_config,
    parse_periods_config,
)

_TEMPLATE_KEYS = ("exit_space", "account_space", "base_rulebook", "execution", "periods")


def build_automation_config(con: Any, data: Mapping[str, Any]) -> AutomationConfig:
    """Resolve the candidate source (freezing the exact candidates and their provenance), apply the period policy, validate.

    ``candidate_source`` is resolved on the server; the client never supplies a candidate list to trust.  A Candidate Pool taken
    from several Research runs also needs ONE Discovery / Confirmation period: ``period_policy`` is ``common`` (every source run
    used the same one) or ``explicit`` (the ``periods`` of this request).  It is never chosen silently when the runs differ.
    """
    payload = {key: value for key, value in data.items() if key not in ("candidate_source", "period_policy")}
    spec = data.get("candidate_source")
    policy = data.get("period_policy")
    if spec is None:
        if policy not in (None, ""):
            raise AutomationConfigError("period_policy needs a candidate_source")
        return parse_automation_config(payload)
    resolved = resolve_candidate_source(con, spec)
    if policy in (None, "") and isinstance(spec, Mapping):
        policy = spec.get("period_policy")
    periods, used = resolve_automation_periods(resolved.source, payload.get("periods"), policy)
    source = replace(resolved.source, period_policy=used) if resolved.source.is_pool else resolved.source
    payload["candidates"] = [candidate.to_dict() for candidate in resolved.candidates]
    payload["source"] = source.canonical()
    if periods is not None:
        payload["periods"] = periods
    return parse_automation_config(payload)


def config_to_payload(config: AutomationConfig) -> dict[str, Any]:
    """A request body that :func:`parse_automation_config` turns back into this very configuration (same ``run_id``)."""
    return {
        "candidates": [candidate.to_dict() for candidate in config.candidates],
        "source": config.source.canonical(),
        "exit_space": config.exit_space.to_dict(),
        "account_space": config.account_space.to_dict(),
        "base_rulebook": config.base_rulebook.to_dict(),
        "execution": config.execution.to_dict(),
        "periods": config.periods.to_dict(),
    }


# ---------------------------------------------------------------------------------------------------------------------------
# The deployment template: everything about an Automation run except which candidates it deploys
# ---------------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DeploymentTemplate:
    """The deployment search a pipeline will run once its Research stage has produced the candidates."""

    exit_space: ExitSearchSpace
    account_space: AccountSearchSpace
    base_rulebook: BaseRuleBookConfig
    execution: ExecutionConfig
    periods: Optional[Mapping[str, Any]] = None       # None: the Research run's own periods (pipeline default)

    def canonical(self) -> dict[str, Any]:
        return {
            "exit_space": self.exit_space.to_dict(), "account_space": self.account_space.to_dict(),
            "base_rulebook": self.base_rulebook.to_dict(), "execution": self.execution.to_dict(),
            "periods": None if self.periods is None else dict(self.periods),
        }

    def size_per_candidate(self) -> dict[str, Any]:
        """The deployment configurations ONE candidate will get (known before any candidate exists)."""
        exits = self.exit_space.expand()
        dlls, resolution = self.account_space.resolve_dlls(self.base_rulebook.max_loss_usd)
        accounts = len(dlls) * len(self.account_space.one_trade_per_session) * len(self.account_space.min_trading_days)
        return {
            "exit_configurations_per_candidate": len(exits), "account_configurations": accounts,
            "configurations_per_candidate": len(exits) * accounts, "exit_breakdown": self.exit_space.breakdown(),
            "managed_exit_configurations_per_candidate": sum(1 for e in exits if e.exit_management.is_managed),
            "dll_resolution": [dict(r) for r in resolution],
        }


def parse_deployment_template(data: Any) -> DeploymentTemplate:
    """Validate the deployment part of a request with the SAME parsers a full Automation request uses."""
    if data in (None, ""):
        data = {}
    if not isinstance(data, Mapping):
        raise AutomationConfigError("automation must be an object")
    unknown = sorted(set(data) - set(_TEMPLATE_KEYS) - {"rulebook", "execution_policy"})
    if unknown:
        raise AutomationConfigError(
            f"Unknown automation field(s): {', '.join(unknown)}. Candidates come from the Research stage, not from this request.")
    exit_space = ExitSearchSpace.from_payload(data.get("exit_space"))
    execution = parse_execution_config(data.get("execution", data.get("execution_policy")))
    if exit_space.has_managed_strategy and execution.resolution != "1m":
        raise AutomationConfigError("Managed exits (break-even, trailing stops, profit lock) are replayed on one-minute bars only")
    periods = data.get("periods")
    if periods in (None, ""):
        periods = None
    else:
        periods = parse_periods_config(periods).to_dict()          # validated now; applied to the pool when it is frozen
    return DeploymentTemplate(
        exit_space=exit_space, account_space=AccountSearchSpace.from_payload(data.get("account_space")),
        base_rulebook=parse_base_rulebook(data.get("base_rulebook", data.get("rulebook"))), execution=execution, periods=periods,
    )
