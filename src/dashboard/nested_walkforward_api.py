"""Thin routes for the nested walk-forward: read-only options and plan, an explicit POST to run, async status, cancel, export.

Nothing here writes to the database or initialises a table.  The study is one background job on the shared study lifecycle; its
single result lives in process memory, is replaced by the next study and is lost on restart (export it to keep it).
"""
from __future__ import annotations

from flask import jsonify, render_template, request

from src.nested_walkforward.engine import (
    LIMITATIONS,
    MAX_PLANNED_EVALUATIONS,
    WalkForwardRequest,
    plan_walkforward,
    validate_request,
)
from src.nested_walkforward.folds import eligible_test_years, session_coverage
from src.nested_walkforward.manifest import (
    EXIT_POLICIES,
    MAX_CANDIDATES,
    MAX_FOLDS,
    MAX_RISK_POLICIES,
    MAX_SHORTLIST,
    SELECTION_RULE_VERSION,
    WALKFORWARD_VERSION,
    WALKFORWARD_VERSIONS,
    ManifestError,
    reference_manifest,
)
from src.nested_walkforward.runner import StudyBusy, walkforward_validation_manager as manager
from src.nested_walkforward.selection import RANK_COMPONENTS

BASE = "/api/research/nested-walkforward"


def _json_body():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        raise ManifestError("The request body must be a JSON object")
    return payload


def register(app, connection_factory):
    @app.get("/research/walkforward-validation")
    def nested_walkforward_page():
        return render_template("research/nested_walkforward.html", active_page="research", research_section="nested_walkforward")

    @app.get(BASE + "/options")
    def nested_walkforward_options():
        from src.research import research_v2_predicates as registry
        manifest = reference_manifest()
        base = {
            "walkforward_version": WALKFORWARD_VERSION, "supported_walkforward_versions": list(WALKFORWARD_VERSIONS),
            "default_manifest": manifest.to_dict(), "selection_rule": SELECTION_RULE_VERSION,
            "ranking_order": list(RANK_COMPONENTS),
            "exit_policies": {n: {"target_r": t, "exit": m.to_dict()} for n, (t, m) in EXIT_POLICIES.items()},
            "limits": {"max_candidates": MAX_CANDIDATES, "max_risk_policies": MAX_RISK_POLICIES, "max_shortlist": MAX_SHORTLIST,
                       "max_folds": MAX_FOLDS, "max_planned_evaluations": MAX_PLANNED_EVALUATIONS},
            "registry": [{"id": p.id, "family": p.family, "label": p.label, "definition": p.definition} for p in registry.predicates()],
            "limitations": LIMITATIONS,
        }
        con = None
        try:
            con = connection_factory()
            start, end = session_coverage(con)          # existing views only; nothing is created
            return jsonify(**base, available=True, coverage={"start": str(start), "end": str(end)},
                           eligible_test_years=eligible_test_years(start, end, manifest.selection.min_training_years))
        except Exception as exc:
            return jsonify(**base, available=False, coverage=None, eligible_test_years=[],
                           warning=f"Canonical data unavailable: {exc}. Validate real data on Windows."), 200
        finally:
            if con is not None:
                con.close()

    @app.post(BASE + "/plan")
    def nested_walkforward_plan():
        con = None
        try:
            config = WalkForwardRequest.parse(_json_body())
            con = connection_factory()
            return jsonify(plan_walkforward(con, config))
        except (ManifestError, ValueError, TypeError) as exc:
            return jsonify(error=str(exc)), 400
        finally:
            if con is not None:
                con.close()

    @app.post(BASE + "/run")
    def nested_walkforward_run():
        con = None
        try:
            config = WalkForwardRequest.parse(_json_body())
            con = connection_factory()
            validate_request(con, config)               # an impossible fold is a 400 now, not a failed job later
            con.close()
            con = None
            return jsonify(manager.start_run(config, connection_factory)), 202
        except StudyBusy as exc:
            return jsonify(error=str(exc)), 409
        except (ManifestError, ValueError, TypeError) as exc:
            return jsonify(error=str(exc)), 400
        finally:
            if con is not None:
                con.close()

    @app.get(BASE + "/status")
    def nested_walkforward_status():
        from src.dashboard.system_status import job_status
        return jsonify(job_status("nested_walkforward"))

    @app.post(BASE + "/cancel")
    def nested_walkforward_cancel():
        return jsonify(manager.cancel_run())

    @app.get(BASE + "/result")
    def nested_walkforward_result():
        result = manager.get_result()
        if result is None:
            return jsonify(error="No completed study in this process; results disappear on restart"), 404
        return jsonify(result)

    @app.get(BASE + "/export")
    def nested_walkforward_export():
        result = manager.get_result()
        if result is None:
            return jsonify(error="No completed study to export"), 404
        response = jsonify(result)
        response.headers["Content-Disposition"] = f'attachment; filename="{result["study_id"]}.json"'
        return response
