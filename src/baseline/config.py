"""Only seed and replication count are user-controlled; source semantics remain frozen."""
from dataclasses import dataclass
import hashlib
import json

BASELINE_VERSION = "same-opportunity-v1"
DEFAULT_SEED = 20261009
MAX_TRIALS = 2000
MAX_ACCOUNT_EVALUATIONS = 10_000_000


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str,
                                     allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class BaselineRequest:
    run_id: str
    result_id: str
    source_digest: str
    seed: int = DEFAULT_SEED
    trials: int = 1000

    def __post_init__(self):
        if isinstance(self.trials, bool) or not isinstance(self.trials, int) or not 1 <= self.trials <= MAX_TRIALS:
            raise ValueError(f"Trials must be an integer from 1 to {MAX_TRIALS}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or not 0 <= self.seed < 2**63:
            raise ValueError("Seed must be an integer from 0 to 2^63-1")
        if not self.run_id or not self.result_id or len(self.source_digest) != 64:
            raise ValueError("Exact Automation source identity is required")

    def to_dict(self):
        return {"run_id": self.run_id, "result_id": self.result_id, "source_digest": self.source_digest,
                "seed": self.seed, "trials": self.trials, "baseline_version": BASELINE_VERSION}

    @property
    def request_id(self):
        return "BASE-" + digest(self.to_dict())[:20]


def random_side(seed: int, trial: int, opportunity_id: str) -> str:
    """Fair keyed coin, independent of fills, account state, exits, periods and scheduling."""
    payload = json.dumps([BASELINE_VERSION, seed, trial, str(opportunity_id)], separators=(",", ":"))
    return "sell" if hashlib.sha256(payload.encode()).digest()[0] & 1 else "buy"
