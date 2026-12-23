# Intrabar Execution Bounds & CSR Scanning

`src/bounds/` addresses a recurring backtesting failure mode: evaluating a continuous
trailing stop on OHLC bars using only the two canonical orderings (`HF`: open -> high ->
low -> close, `LF`: open -> low -> high -> close).

## Why Canonical Bounds Fail

For a fixed stop and target, `stop-first` is always pessimistic. Once a **continuous**
trailing stop activates, hitting the high *first* ratchets the stop upward so a later drop
stops the trade out; hitting the low first may leave the trade alive. Worse, micro-paths
inside an OHLC bar can visit the high partially (e.g., `0 -> +3 -> +1 -> -2 -> 0` inside
`O=0, H=5, L=-2, C=0`), triggering an intermediate stop level that neither `HF` nor `LF`
ever produces.

`bounds_admissible` computes the exact minimum and maximum outcome over **all** unit-tick
micro-paths consistent with each bar's OHLC tuple.

## Modules

- **`trailing.py`**: Numba `@njit(cache=True)` kernels for canonical bounds
  (`bounds_continuous`), exact admissible-path bounds (`bounds_admissible`), single-ordering
  scenarios (`scenario_continuous`), exact ordered tick-print replay (`walk_prices`),
  executable completed-bar trailing (`bounds_completed_bar`), and fixed-exit controls
  (`bounds_fixed`), alongside brute-force Python reference oracles (`ref_bounds`,
  `ref_expectation`, `ref_admissible_bounds`).
- **`csr.py`**: Contiguous Compressed Sparse Row storage (`CSRPathStore`), parallel Numba
  grid scanning (`scan_csr_grid`), and a zero-edge synthetic tick-to-OHLC generator
  (`generate_synthetic_tick_bars`).

## Demonstration

Run:

```bash
python -m examples.trailing_stop_artifact
python scripts/benchmark_csr_scan.py --events 2000 --configs 500 --bars 30
```

`tests/bounds/test_bounds.py` verifies exact equality against brute-force enumeration of
all canonical orderings and micro-paths, includes a constructive single-bar counterexample
where canonical bounds miss the true tick-path exit while admissible bounds contain it, and
checks exact parity between parallel CSR grid scans and serial kernel calls.
