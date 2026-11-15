"""HTTP API for the Settings workspace: reusable Prop rulebooks and the read-only Data / Signal facts.

Registered onto the dashboard app by ``register`` (the app owns the database connection, so it is passed in rather than
imported, which also keeps ``python src/dashboard/app.py`` and ``import src.dashboard.app`` on one module instance).

Every GET here is a pure read: it never creates a table or inserts a row.  Only the explicit POST that saves a rulebook
creates its table (``prop_rulebook_definitions_v1``, additive).
"""

from __future__ import annotations

import logging
from typing import Any, Callable

from flask import Flask, jsonify, request, url_for

logger = logging.getLogger("backtest_dashboard.settings")

RULEBOOK_NOTICE = (
    "Local research rulebooks, not official provider rules. Built-in templates are never edited; saved rulebooks are immutable "
    "and identified by their values. A simulation or a Research run always keeps the full values it used."
)


def register(app: Flask, get_db: Callable[[], Any], database_file: Callable[[Any], str]) -> None:
    from src.research.prop_rulebooks import (
        PropRulebookDefinition,
        PropRulebookError,
        clone_prop_rulebook,
        list_prop_rulebooks,
        load_prop_rulebook,
        save_prop_rulebook,
    )
    from src.research.prop_simulator import TRAILING_MODES, UNSUPPORTED_TRAILING_MODES

    @app.route("/api/prop-rulebooks", methods=["GET", "POST"])
    def api_prop_rulebooks():
        """Built-in templates and user-saved rulebooks.  Saved rulebooks are immutable and keyed by their values."""
        con = get_db()
        if request.method == "GET":
            return jsonify({
                "rulebooks": [definition.to_dict() for definition in list_prop_rulebooks(con)],
                "trailing_modes": [{"id": key, "label": label} for key, label in TRAILING_MODES.items()],
                "unsupported_trailing_modes": dict(UNSUPPORTED_TRAILING_MODES),
                "notice": RULEBOOK_NOTICE,
            })
        data = request.get_json(silent=True) or {}
        try:
            provenance = data.get("provenance")
            definition = PropRulebookDefinition.build(
                name=str(data.get("name", "")), notes=str(data.get("notes") or ""),
                values={key: data[key] for key in _VALUE_FIELDS if key in data},
                provenance=provenance if isinstance(provenance, dict) and provenance.get("kind") == "clone" else {"kind": "manual"},
            )
            existed = load_prop_rulebook(con, definition.id) is not None
            saved = save_prop_rulebook(con, definition)
        except (PropRulebookError, TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({**saved.to_dict(), "already_saved": existed}), (200 if existed else 201)

    @app.route("/api/prop-rulebooks/<rulebook_id>")
    def api_prop_rulebook_detail(rulebook_id: str):
        definition = load_prop_rulebook(get_db(), rulebook_id)
        if definition is None:
            return jsonify({"error": f"Prop rulebook '{rulebook_id}' not found"}), 404
        return jsonify(definition.to_dict())

    @app.route("/api/prop-rulebooks/<rulebook_id>/clone", methods=["POST"])
    def api_prop_rulebook_clone(rulebook_id: str):
        """An editable draft derived from a template or a saved rulebook.  Saving is a separate, explicit POST."""
        source = load_prop_rulebook(get_db(), rulebook_id)
        if source is None:
            return jsonify({"error": f"Prop rulebook '{rulebook_id}' not found"}), 404
        data = request.get_json(silent=True) or {}
        try:
            draft = clone_prop_rulebook(
                source, name=str(data.get("name") or f"Copy of {source.name}"),
                values={key: data[key] for key in _VALUE_FIELDS if key in data} or None,
                notes=data.get("notes") if isinstance(data.get("notes"), str) else None,
            )
        except (PropRulebookError, TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({"draft": draft.to_dict(), "source_id": source.id, "save_url": url_for("api_prop_rulebooks")})

    @app.route("/api/settings/data")
    def api_settings_data():
        """The opportunity universe and what it was built from.  Read-only: the signal source is not a preference."""
        from src.dashboard.data_settings import build_data_settings

        try:
            con = get_db()
        except Exception as exc:
            logger.exception("Settings could not open the research database")
            return jsonify({"error": f"Research database unavailable: {exc}"}), 503
        return jsonify(build_data_settings(con, database_file=database_file(con)))


_VALUE_FIELDS = (
    "starting_balance_usd", "profit_target_usd", "max_loss_usd", "trailing_mode", "trailing_lock_threshold_usd",
    "daily_loss_limit_usd", "minimum_trading_days",
)
