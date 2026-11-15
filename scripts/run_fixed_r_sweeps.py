"""Run Fixed-R descriptive sweeps across all canonical setups.

Evaluates targets:
  +1.0R
  +1.5R
  +2.0R
  +3.0R

Outputs:
  - Runtime
  - Total setups evaluated
  - Wins, Losses, Ambiguous, No Exit, Invalid At Entry, No Data
  - Decided trades (Wins + Losses)
  - Win Rate: Wins / Decided
  - Ambiguous Rate: Ambiguous / Total
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.research_db import init_research_db
from src.replay.results import run_fixed_r_all_setups

TARGETS = [1.0, 1.5, 2.0, 3.0]


def main():
    print("=" * 80)
    print("FIXED-R DESCRIPTIVE REPLAY SWEEPS (ALL CANONICAL SETUPS)")
    print("=" * 80)

    con = init_research_db()
    total_setups = con.execute("SELECT count(*) FROM setups").fetchone()[0]
    print(f"Total Canonical Setups in Database: {total_setups}")
    print(f"Execution Model: v1 (Fill at order_creation_ts open, Globex close 16:00 CT boundary)")
    print(f"Tick Arithmetic: 0.25 tick size, math.ceil tradable-tick rounding")
    print("=" * 80)

    summary_records = []

    for target_r in TARGETS:
        print(f"\n>>> Running Target: +{target_r}R ...")
        t0 = time.time()
        summary, outcomes = run_fixed_r_all_setups(
            target_r=target_r,
            resolution="1m",
            con=con,
            persist=True,
        )
        elapsed = time.time() - t0

        # Compute total bars examined
        total_bars_examined = sum(o.bars_examined for o in outcomes)

        summary_records.append({
            "target_r": target_r,
            "runtime_s": elapsed,
            "total_bars": total_bars_examined,
            "total": summary.total_evaluated,
            "wins": summary.wins,
            "losses": summary.losses,
            "ambiguous": summary.ambiguous,
            "no_exit": summary.no_exit,
            "invalid": summary.invalid_at_entry,
            "no_data": summary.no_data,
            "decided": summary.decided_trades,
            "win_rate": summary.win_rate,
            "ambiguous_rate": summary.ambiguous_rate,
        })

        print(f"    Completed in {elapsed:.2f}s ({elapsed/len(outcomes)*1000:.2f} ms/setup)")
        print(f"    Total Bars Examined: {total_bars_examined:,}")
        print(f"    Wins:       {summary.wins:>6,}")
        print(f"    Losses:     {summary.losses:>6,}")
        print(f"    Ambiguous:  {summary.ambiguous:>6,}  ({(summary.ambiguous_rate or 0)*100:.2f}%)")
        print(f"    No Exit:    {summary.no_exit:>6,}")
        print(f"    Invalid:    {summary.invalid_at_entry:>6,}")
        print(f"    No Data:    {summary.no_data:>6,}")
        print(f"    Decided:    {summary.decided_trades:>6,}")
        if summary.win_rate is not None:
            print(f"    Win Rate:   {summary.win_rate*100:>6.2f}%")
        else:
            print(f"    Win Rate:      N/A")

    print("\n" + "=" * 80)
    print("SUMMARY COMPARISON TABLE")
    print("=" * 80)
    header = f"{'Target':<8} | {'Runtime':<9} | {'Bars Exam':<12} | {'Wins':<7} | {'Losses':<7} | {'Ambiguous':<10} | {'No Exit':<8} | {'Invalid':<7} | {'Decided':<8} | {'Win Rate':<9}"
    print(header)
    print("-" * len(header))
    for r in summary_records:
        wr_str = f"{r['win_rate']*100:.2f}%" if r['win_rate'] is not None else "N/A"
        amb_str = f"{r['ambiguous']} ({(r['ambiguous_rate'] or 0)*100:.1f}%)"
        print(f"+{r['target_r']}R{'':<4} | {r['runtime_s']:>6.2f}s   | {r['total_bars']:>12,} | {r['wins']:>7,} | {r['losses']:>7,} | {amb_str:>10} | {r['no_exit']:>8,} | {r['invalid']:>7,} | {r['decided']:>8,} | {wr_str:>9}")
    print("=" * 80)


if __name__ == "__main__":
    main()
