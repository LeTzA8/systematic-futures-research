"""Manual synthetic experiment (NOT collected by pytest): how much does selection flatter a deployment when no arm has an edge?

    python -m tests.nested_walkforward.null_experiment 60 /tmp/null_rows.json

Every event of every candidate is, independently and with a deterministic hash-seeded draw, one of
    W3   (20 %)  the Original direction wins at Fixed 2R and 3R, the Reverse stops out
    D3   (20 %)  the Original stops out, the Reverse wins
    WHIP (60 %)  the first bar stops BOTH directions out
so no arm (candidate, direction or exit) has an edge: each direction's Fixed-3R expectancy is the same and negative (costs).
For each COMPLETE fold of years 2015-2017 it records the pass rate of the frozen deployment (a) in the training table, (b) in the inner year
it was chosen on, (c) in the following outer year, and (d) the same candidate's Fixed-2R pass rate in the inner year.
It estimates nothing about real data: it shows a mechanism (winner's curse of choosing among deployments on one year of overlapping windows).
"""

from __future__ import annotations

import hashlib
import json
import statistics
import sys
import warnings

from src.nested_walkforward.engine import WalkForwardRequest, run_walkforward
from src.nested_walkforward.manifest import ReferenceArm
from tests.nested_walkforward import world as w
from tests.nested_walkforward.audit_world import abc_manifest

P_ORIGINAL_WINS, P_REVERSE_WINS = 0.2, 0.2


def _register() -> None:
    w.PATHS.setdefault("WHIP", [(5000.0, 5011.0, 4988.0, 4995.0)])
    w.PNL.setdefault("WHIP", {d: dict.fromkeys(("fixed_2r", "fixed_3r", "managed_3r"), -554.5) for d in ("original", "reverse")})


def kind_fn(seed: int):
    def kind_for(year: int, level: str, n: int) -> str:
        u = int.from_bytes(hashlib.sha256(f"{seed}|{year}|{level}|{n}".encode()).digest()[:4], "big") / 2 ** 32
        return "W3" if u < P_ORIGINAL_WINS else "D3" if u < P_ORIGINAL_WINS + P_REVERSE_WINS else "WHIP"
    return kind_for


def run(worlds: int) -> list[dict]:
    _register()
    rows: list[dict] = []
    for seed in range(worlds):
        con, _events = w.build_world(kind_fn(seed))
        try:
            manifest = abc_manifest(reference=ReferenceArm("A_tue", 0, "original", "fixed_2r"))
            result = run_walkforward(con, WalkForwardRequest(manifest, (2015, 2016, 2017)))
        finally:
            con.close()
        for fold in result["folds"]:
            if fold["state"] != "COMPLETE":
                rows.append({"seed": seed, "year": fold["test_year"], "state": fold["state"]})
                continue
            frozen = fold["frozen"]
            key = frozen["candidate_key"]
            train = next(a for a in fold["training"]["arms"] if a["candidate_key"] == key)
            inner = {d["exit_policy"]: d for d in fold["inner"]["deployments"] if d["candidate_key"] == key}
            rows.append({"seed": seed, "year": fold["test_year"], "state": "COMPLETE", "exit": frozen["exit_policy"], "direction": frozen["direction"],
                         "train_selected": train["pass_pct"], "inner_same_candidate_fixed2r": inner["fixed_2r"]["pass_pct"],
                         "inner_selected": inner[frozen["exit_policy"]]["pass_pct"], "outer_selected": fold["outer"]["test"]["pass_pct"]})
    return rows


def summarize(rows: list[dict]) -> str:
    done = [r for r in rows if r["state"] == "COMPLETE"]
    mean = lambda k: statistics.mean(r[k] for r in done)
    by_world: dict[int, list[dict]] = {}
    for r in done:
        by_world.setdefault(r["seed"], []).append(r)
    inner = [statistics.mean(x["inner_selected"] - x["outer_selected"] for x in v) for v in by_world.values()]
    train = [statistics.mean(x["train_selected"] - x["inner_same_candidate_fixed2r"] for x in v) for v in by_world.values()]
    return "\n".join([
        f"worlds={len(by_world)} folds={len(rows)} complete={len(done)}",
        f"mean pass %: training winner {mean('train_selected'):.2f} | same candidate Fixed 2R next year {mean('inner_same_candidate_fixed2r'):.2f} | "
        f"deployment in the inner year it was chosen on {mean('inner_selected'):.2f} | same deployment in the outer year {mean('outer_selected'):.2f}",
        f"inner optimism (inner - outer, same deployment): mean {statistics.mean(inner):+.2f} pp, median {statistics.median(inner):+.2f}, positive in {sum(d > 0 for d in inner)}/{len(inner)} worlds",
        f"training optimism (training - next-year Fixed 2R, same candidate): mean {statistics.mean(train):+.2f} pp, positive in {sum(d > 0 for d in train)}/{len(train)} worlds"])


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    collected = run(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
    if len(sys.argv) > 2:
        with open(sys.argv[2], "w", encoding="utf-8") as handle:
            json.dump(collected, handle)
    print(summarize(collected))
