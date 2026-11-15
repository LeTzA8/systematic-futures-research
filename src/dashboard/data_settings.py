"""Read-only Data / Signal facts for the Settings page.

The signal source is NOT an ordinary preference: the product supports exactly one opportunity universe
(``canonical_setups_v1``), and changing a signal parameter would redefine that universe and require rebuilding every
upstream table (setups, features, replay).  So Settings shows what the universe is and what it was built from,
and offers no control.  Everything here is a read; the heavy lifting reuses the System status snapshot instead of repeating it.
"""

from __future__ import annotations

from typing import Any

import duckdb

from src.dashboard.system_status import StatusSnapshot

IMMUTABLE_NOTICE = (
    "Signal settings are not editable. Changing a signal parameter would redefine the opportunity universe and require "
    "rebuilding the setups, setup features and every stored replay result."
)


def build_data_settings(con: duckdb.DuckDBPyConnection, *, database_file: str = "") -> dict[str, Any]:
    from src.research.feature_catalog import CATALOG_VERSION
    from src.research.feature_schema import FEATURE_VERSION
    from src.research.setup_definitions import (
        OPPORTUNITY_UNIVERSE_DISPLAY,
        OPPORTUNITY_UNIVERSE_ID,
        OPPORTUNITY_UNIVERSE_LABEL,
        OPPORTUNITY_UNIVERSE_VERSION,
        ORIGIN_GATE_FEATURE_IDS,
    )

    snapshot = StatusSnapshot(con, database_file=database_file)
    setups = snapshot.section("setups")
    bars_1m = snapshot.section("bars_1m")
    bars_1s = snapshot.section("bars_1s")
    features = snapshot.section("features")

    def resolution(name: str, section: dict[str, Any]) -> dict[str, Any]:
        available = bool(section.get("available", True)) and not section.get("error")
        return {
            "resolution": name, "available": available, "rows": section.get("rows") if available else None,
            "first_ts": section.get("first_ts") if available else None, "last_ts": section.get("last_ts") if available else None,
            "instruments": [item["instrument"] for item in section.get("instruments", [])] if available else [],
        }

    available = bool(setups.get("available", True)) and not setups.get("error")
    return {
        "editable": False,
        "notice": IMMUTABLE_NOTICE,
        "opportunity_universe": {
            "id": OPPORTUNITY_UNIVERSE_ID, "label": OPPORTUNITY_UNIVERSE_LABEL, "display_name": OPPORTUNITY_UNIVERSE_DISPLAY,
            "version": OPPORTUNITY_UNIVERSE_VERSION,
            "scope_note": "The canonical setup table. It does not contain events from other sources.",
            "origin_gates": list(ORIGIN_GATE_FEATURE_IDS),
        },
        "setups": {
            "available": available, "count": setups.get("rows") if available else None,
            "first_session": setups.get("first_session") if available else None,
            "last_session": setups.get("last_session") if available else None,
            "by_instrument": setups.get("by_instrument", []) if available else [],
            "signal_versions": setups.get("signal_versions", []) if available else [],
            "dataset_versions": setups.get("dataset_versions", []) if available else [],
            "error": None if available else setups.get("error"),
        },
        "resolutions": [resolution("1m", bars_1m), resolution("1s", bars_1s)],
        "builds": {
            "feature_catalog_version": CATALOG_VERSION,
            "setup_features": {
                "expected_version": FEATURE_VERSION, "present": features.get("present", False),
                "rows": features.get("rows"), "current_rows": features.get("current_rows"),
                "coverage_pct": features.get("coverage_pct"), "build": features.get("build"),
            },
        },
        "system_href": "/settings#system",
    }
