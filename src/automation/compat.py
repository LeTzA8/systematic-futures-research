"""Dependencies Automation shares with the Prop simulator, with a pure fallback.

Automation's domain objects (candidates, rulebooks) need ``RiskPolicyDefinition`` and ``PropRuleBook``.  In an environment
without pandas / DuckDB (a logic-only checkout) the real classes cannot be imported, so equivalent minimal ones are defined
here: they hold the same fields and produce the same ``semantic()`` / ``to_dict()`` forms, which is all the pure
configuration, grid and identity tests need.  Where the real modules import, the real classes are used.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Mapping

# Standard simulator & rulebook constants
PROP_SIMULATOR_VERSION = "2"
TRAILING_STATIC = "static"
TRAILING_EOD = "eod"
TRAILING_REALIZED = "realized"
TRAILING_MODES: Mapping[str, str] = {
    TRAILING_STATIC: "Static max loss (threshold never moves)",
    TRAILING_EOD: "Trailing on end-of-session realised balance",
    TRAILING_REALIZED: "Trailing on realised balance after every closed trade",
}
UNSUPPORTED_TRAILING_MODES: Mapping[str, str] = {
    "intraday": "Intraday trailing needs unrealised intratrade equity.",
    "intraday_trailing": "Intraday trailing needs unrealised intratrade equity.",
    "unrealized": "Unrealised-equity trailing cannot be reconstructed.",
}

TYPE_FIXED = "fixed"
TYPE_BUFFER = "buffer_divisor"
SUPPORTED_FEE_PROFILES = ("prop_firm_standard", "retail_standard", "zero_fee")
SUPPORTED_PENALTY_PROFILES = ("zero", "light", "moderate", "heavy", "stress")

try:
    from src.research.risk_policies import (
        TYPE_BUFFER as _RP_TYPE_BUFFER,
        TYPE_FIXED as _RP_TYPE_FIXED,
        RiskPolicyDefinition,
        RiskPolicyError,
    )
    from src.research.prop_simulator import (
        PROP_SIMULATOR_VERSION as _PROP_SIM_VER,
        PropConfigError,
        PropRuleBook,
    )
except ImportError:
    # Pure Python implementation for logic-only environments without C extensions / pandas / duckdb
    class RiskPolicyError(ValueError):
        pass

    class PropConfigError(ValueError):
        pass

    @dataclass(frozen=True)
    class RiskPolicyDefinition:
        id: str
        name: str
        type: str
        parameters: dict[str, float]
        provenance: dict[str, Any]

        def describe(self) -> str:
            if self.type == TYPE_FIXED:
                return f"Fixed ${self.parameters['risk_usd']:g}"
            return f"Buffer / {self.parameters['divisor']:g} · ${self.parameters['floor_usd']:g} floor"

        def semantic(self) -> dict[str, Any]:
            return {"type": self.type, "parameters": dict(sorted(self.parameters.items()))}

        def to_dict(self) -> dict[str, Any]:
            return {
                "id": self.id,
                "name": self.name,
                "type": self.type,
                "parameters": dict(self.parameters),
                "provenance": dict(self.provenance),
                "label": self.describe(),
            }

        @classmethod
        def build(
            cls,
            name: str,
            type: str,
            parameters: Mapping[str, Any],
            provenance: Mapping[str, Any] | None = None,
        ) -> "RiskPolicyDefinition":
            if type == TYPE_FIXED:
                if "risk_usd" not in parameters:
                    raise RiskPolicyError("Missing risk_usd")
                r = float(parameters["risk_usd"])
                if not math.isfinite(r) or r <= 0:
                    raise RiskPolicyError("risk_usd must be positive finite number")
                params = {"risk_usd": r}
            elif type == TYPE_BUFFER:
                if "divisor" not in parameters or "floor_usd" not in parameters:
                    raise RiskPolicyError("Missing divisor or floor_usd")
                div = float(parameters["divisor"])
                flr = float(parameters["floor_usd"])
                if not math.isfinite(div) or div <= 0:
                    raise RiskPolicyError("divisor must be positive finite number")
                if not math.isfinite(flr) or flr < 0:
                    raise RiskPolicyError("floor_usd must be non-negative finite number")
                params = {"divisor": div, "floor_usd": flr}
            else:
                raise RiskPolicyError(f"Unsupported risk type '{type}'")

            payload = {"type": type, "parameters": dict(sorted(params.items()))}
            stable = json.dumps(payload, sort_keys=True, separators=(",", ":"))
            pid = "RP-" + hashlib.sha256(stable.encode("utf-8")).hexdigest()[:16]
            return cls(
                id=pid,
                name=name,
                type=type,
                parameters=params,
                provenance=dict(provenance or {}),
            )

    @dataclass(frozen=True)
    class PropRuleBook:
        rulebook_id: str
        display_name: str
        starting_balance_usd: float
        profit_target_usd: float
        max_loss_usd: float
        trailing_mode: str = TRAILING_STATIC
        trailing_lock_threshold_usd: float | None = None
        daily_loss_limit_usd: float | None = None
        minimum_trading_days: int = 0
        notes: str = ""
        is_official: bool = False

        def to_dict(self) -> dict[str, Any]:
            return {
                "rulebook_id": self.rulebook_id,
                "display_name": self.display_name,
                "starting_balance_usd": self.starting_balance_usd,
                "profit_target_usd": self.profit_target_usd,
                "max_loss_usd": self.max_loss_usd,
                "trailing_mode": self.trailing_mode,
                "trailing_lock_threshold_usd": self.trailing_lock_threshold_usd,
                "daily_loss_limit_usd": self.daily_loss_limit_usd,
                "minimum_trading_days": self.minimum_trading_days,
                "notes": self.notes,
                "is_official": self.is_official,
            }
else:
    # Run and result identity must follow the real simulator's version, not a copy of it.
    PROP_SIMULATOR_VERSION = _PROP_SIM_VER
