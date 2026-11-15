"""Safe "most common value" statistics for categorical and exactly-repeating numeric data.

Two helpers, deliberately separate:

* ``categorical_mode`` is the primary statistic for labelled outcomes (profitable / breakeven /
  losing, or PASSED / FAILED / EXPIRED). Ties are reported, never broken arbitrarily.
* ``quantized_value_mode`` answers "what exact value repeats most?" for numbers that are sums of
  discrete trade results. Values are rounded to a stated number of decimals first so floating-point
  representation noise is not mistaken for a distinct value, and nothing is reported unless a
  value genuinely repeats. It is not meant for effectively continuous data.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Sequence


def categorical_mode(
    values: Iterable[Any],
    *,
    order: Sequence[Any] | None = None,
) -> dict[str, Any] | None:
    """Most common category.

    Returns ``None`` for empty input, else::

        {"values": [...], "count": int, "pct": float, "tied": bool, "total": int}

    ``values`` lists every category sharing the top count (``tied`` when more than one), sorted by
    ``order`` when given, otherwise by first appearance.
    """
    seq = list(values)
    total = len(seq)
    if total == 0:
        return None
    counts = Counter(seq)
    top = max(counts.values())
    winners = [value for value, count in counts.items() if count == top]
    if order is not None:
        rank = {value: index for index, value in enumerate(order)}
        winners.sort(key=lambda value: rank.get(value, len(rank)))
    return {
        "values": winners,
        "count": int(top),
        "pct": round(top / total * 100.0, 1),
        "tied": len(winners) > 1,
        "total": total,
    }


def quantized_value_mode(
    values: Iterable[float],
    *,
    decimals: int = 3,
    min_count: int = 2,
) -> dict[str, Any] | None:
    """Most common numeric value after rounding to ``decimals`` places.

    Returns ``None`` when the input is empty or no rounded value occurs at least ``min_count``
    times (an "all distinct" distribution has no meaningful mode). Otherwise::

        {"values": [...], "count": int, "pct": float, "tied": bool, "total": int, "decimals": int}
    """
    seq = [round(float(value) + 0.0, decimals) for value in values]
    total = len(seq)
    if total == 0:
        return None
    counts = Counter(seq)
    top = max(counts.values())
    if top < max(1, int(min_count)):
        return None
    winners = sorted(value for value, count in counts.items() if count == top)
    return {
        "values": winners,
        "count": int(top),
        "pct": round(top / total * 100.0, 1),
        "tied": len(winners) > 1,
        "total": total,
        "decimals": int(decimals),
    }
