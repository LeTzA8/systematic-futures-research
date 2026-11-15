"""Thin routes: frozen request parsing, read-only options, async study and compact export."""
from __future__ import annotations

from flask import jsonify, render_template, request
from src.research.signal_validation.config import StudyRequest
from src.research.signal_validation.runner import study_manager, StudyBusy
from src.research.setup_definitions import list_setup_definitions


def register(app, connection_factory):
    @app.get("/research/signal-validation")
    def signal_validation_page():
        return render_template("research/signal_validation.html",active_page="research",research_section="signal_validation")

    @app.get("/api/research/signal-validation/options")
    def signal_validation_options():
        con = None
        try:
            con = connection_factory()
            setups = list_setup_definitions(con)
            # Check existing views only; do not initialize tables or materialize anything.
            for relation in ("setups_sequenced","bars_1m"):
                con.execute(f"SELECT * FROM {relation} LIMIT 0")
            return jsonify(setups=setups,defaults=StudyRequest().to_dict(),available=True)
        except Exception as exc:
            return jsonify(setups=[],defaults=StudyRequest().to_dict(),available=False,
                           warning=f"Canonical data unavailable: {exc}. Validate real data on Windows."),200
        finally:
            if con is not None:
                con.close()

    @app.post("/api/research/signal-validation/run")
    def signal_validation_run():
        try:
            config = StudyRequest.parse(request.get_json(silent=True))
            return jsonify(study_manager.start_run(config,connection_factory)),202
        except (ValueError,TypeError) as exc:
            return jsonify(error=str(exc)),400
        except StudyBusy as exc:
            return jsonify(error=str(exc)),409

    @app.get("/api/research/signal-validation/status")
    def signal_validation_status():
        from src.dashboard.system_status import job_status
        return jsonify(job_status("signal_validation"))

    @app.post("/api/research/signal-validation/cancel")
    def signal_validation_cancel():
        return jsonify(study_manager.cancel_run())

    @app.get("/api/research/signal-validation/result")
    def signal_validation_result():
        result = study_manager.get_result()
        if result is None:
            return jsonify(error="No completed study in this process"),404
        # Event-level measurements are kept for audit but not needed for the main page.
        return jsonify({key:value for key,value in result.items() if key != "events"})

    @app.get("/api/research/signal-validation/export")
    def signal_validation_export():
        result = study_manager.get_result()
        if result is None:
            return jsonify(error="No completed study to export"),404
        # Compact summary excludes event rows and full plot points.
        horizons = {}
        for h,row in result["horizons"].items():
            horizons[h] = {"quality":row["quality"],"uncertainty_r":row["uncertainty_r"],
                           "original_r":row["views"]["r"]["original"]["statistics"],
                           "reverse_r":row["views"]["r"]["reverse"]["statistics"]}
        payload = {key:value for key,value in result.items() if key not in ("events","horizons")}
        payload["horizons"] = horizons
        response = jsonify(payload)
        response.headers["Content-Disposition"] = f'attachment; filename="signal-validation-{result["study_id"]}.json"'
        return response
