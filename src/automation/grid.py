"""Deterministic expansion of an Automation run into its deployment configurations.

A run is ``fixed candidates x exit configurations x account configurations``.  The exit configurations are a conditional grid
(:mod:`src.automation.exit_space`); the account configurations are the DLL / one-trade / minimum-days product.  The expansion
is a STREAM, not a list: an overnight run can hold tens of thousands of configurations and only the one being evaluated needs
to exist.

Order (the single source of truth, used by the engine and by every test)::

    for each (setup, direction) group of candidates            # candidates sharing a replay are adjacent
        for each exit configuration                            # target, strategy, parameters ascending
            for each candidate of the group                    # the trade book is built ONCE and shared
                for each account configuration                 # DLL, one trade/session, minimum days

A configuration's identity (``result_id``) hashes everything that can change its result: the fixed candidate and its
provenance, the target and exit management, the account rules, the full frozen PropRuleBook, fee / penalty profile,
resolution, the simulator / replay / managed-exit versions and the Discovery / Confirmation periods.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import itertools
import json
from typing import Any, Iterator, Optional

from src.automation.candidates import ResearchCandidate
from src.automation.compat import PropRuleBook
from src.automation.config import AUTOMATION_ENGINE_VERSION, PROP_SIMULATOR_VERSION, AutomationConfig
from src.automation.exit_space import ExitConfig


def _stable_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


@dataclass(frozen=True)
class AccountConfig:
    """The account rules of one configuration (they change the account simulation, never a trade's market outcome)."""

    dll_usd: Optional[float]
    one_trade_per_session: bool
    minimum_trading_days: int


@dataclass(frozen=True)
class CandidateGroup:
    """Candidates that share a setup and a direction: they replay the same trades, only their risk policy differs."""

    setup_definition_id: str
    direction: str
    candidates: tuple[tuple[int, ResearchCandidate], ...]     # (index in the run's candidate list, candidate)


def candidate_groups(config: AutomationConfig) -> list[CandidateGroup]:
    groups: list[CandidateGroup] = []
    for index, candidate in enumerate(config.candidates):
        key = (candidate.setup_definition_id, candidate.direction)
        if groups and (groups[-1].setup_definition_id, groups[-1].direction) == key:
            last = groups[-1]
            groups[-1] = CandidateGroup(last.setup_definition_id, last.direction, last.candidates + ((index, candidate),))
        else:
            groups.append(CandidateGroup(key[0], key[1], ((index, candidate),)))
    return groups


def expand_account_configs(config: AutomationConfig) -> list[AccountConfig]:
    """DLL (Off first, then ascending dollars) x one trade per session (Off, On) x minimum days ascending."""
    return [
        AccountConfig(dll, one_trade, days)
        for dll, one_trade, days in itertools.product(
            config.dll_values, config.account_space.one_trade_per_session, config.account_space.min_trading_days)
    ]


def expand_exit_configs(config: AutomationConfig) -> list[ExitConfig]:
    return config.exit_space.expand()


def count_configurations(config: AutomationConfig) -> int:
    return int(config.size()["total_configurations"])


@dataclass(frozen=True)
class DeploymentConfig:
    """One exact, frozen deployment: a fixed Research candidate + one exit configuration + one account configuration."""

    config_index: int
    candidate_index: int
    candidate: ResearchCandidate
    exit: ExitConfig
    account: AccountConfig
    rulebook: PropRuleBook

    # -- identity --------------------------------------------------------------------------------------------------------

    def canonical(self, config: AutomationConfig) -> dict[str, Any]:
        """Name-free semantic representation for result identity hashing."""
        rulebook = self.rulebook.to_dict()
        for key in ("display_name", "notes", "rulebook_id", "is_official"):
            rulebook.pop(key, None)
        return {
            "run_id": config.run_id(),
            "candidate": self.candidate.canonical(),
            "target_r": self.exit.target_r,
            "exit": self.exit.exit_management.canonical(),
            "managed_exit_version": config.execution.managed_exit_version,
            "dll_usd": self.account.dll_usd,
            "one_trade_per_session": self.account.one_trade_per_session,
            "minimum_trading_days": self.account.minimum_trading_days,
            "rulebook": rulebook,
            "execution": config.execution.to_dict(),
            "periods": config.periods.to_dict(),
            "simulator_version": PROP_SIMULATOR_VERSION,
            "engine_version": AUTOMATION_ENGINE_VERSION,
        }

    def result_id(self, config: AutomationConfig) -> str:
        """Deterministic result identity: 'AR-' + sha256 of the canonical deployment."""
        digest = hashlib.sha256(_stable_json(self.canonical(config)).encode("utf-8")).hexdigest()[:16]
        return f"AR-{digest}"

    def to_dict(self, config: AutomationConfig) -> dict[str, Any]:
        em = self.exit.exit_management
        return {
            "config_index": self.config_index,
            "result_id": self.result_id(config),
            "candidate_index": self.candidate_index,
            "candidate": self.candidate.to_dict(),
            "target_r": self.exit.target_r,
            "exit": em.to_dict(),
            "dll_usd": self.account.dll_usd,
            "one_trade_per_session": self.account.one_trade_per_session,
            "minimum_trading_days": self.account.minimum_trading_days,
            "rulebook": self.rulebook.to_dict(),
        }


def iter_deployments(config: AutomationConfig) -> Iterator[tuple[int, int, DeploymentConfig]]:
    """Every deployment in the documented order, as ``(group_index, exit_index, deployment)``."""
    exits = expand_exit_configs(config)
    accounts = expand_account_configs(config)
    index = 0
    for group_index, group in enumerate(candidate_groups(config)):
        for exit_index, exit_config in enumerate(exits):
            for candidate_index, candidate in group.candidates:
                for account in accounts:
                    rulebook = config.base_rulebook.build_rulebook(
                        dll_usd=account.dll_usd,
                        minimum_trading_days=account.minimum_trading_days,
                        rulebook_id=f"auto_rb_{index}",
                        display_name=f"Automation RB #{index}",
                    )
                    yield group_index, exit_index, DeploymentConfig(
                        config_index=index, candidate_index=candidate_index, candidate=candidate,
                        exit=exit_config, account=account, rulebook=rulebook,
                    )
                    index += 1
