"""Baseline Comparison belongs to one exact Automation result, with async read-only execution."""
from flask import jsonify, request
from src.baseline.config import BaselineRequest, DEFAULT_SEED, MAX_TRIALS, digest
from src.baseline.engine import NOTICES, resolve_source, source_contract
from src.baseline.runner import baseline_manager, StudyBusy


# URL segment -> job registry kind (src.dashboard.system_status.JOB_DEFINITIONS)
JOB_KINDS = {"baseline": "baseline", "exit-diagnostic": "exit_diagnostic", "sensitivity": "sensitivity", "next-bar-be": "next_bar_be"}


def register(app, connection_factory):
    from src.baseline.exit_diagnostic import ExitDiagnosticRequest
    from src.baseline.runner import exit_diagnostic_manager
    from src.sensitivity.engine import SensitivityRequest
    from src.sensitivity.runner import sensitivity_manager
    from src.sensitivity.next_bar_be import NextBarBERequest
    from src.sensitivity.runner import next_bar_be_manager
    _register_study(app, connection_factory, "next-bar-be", next_bar_be_manager, NextBarBERequest)
    _register_study(app, connection_factory, "baseline", baseline_manager, BaselineRequest)
    _register_study(app, connection_factory, "exit-diagnostic", exit_diagnostic_manager, ExitDiagnosticRequest)
    _register_study(app, connection_factory, "sensitivity", sensitivity_manager, SensitivityRequest)


def _register_study(app, connection_factory, kind, manager, request_type):
    prefix = f"/api/automation/runs/<run_id>/results/<result_id>/{kind}"

    def source(run_id, result_id):
        con = connection_factory()
        try:
            run, row, spec = resolve_source(con, run_id, result_id)
            info = {"run_id": run_id, "result_id": result_id,
                    "source_digest": digest(source_contract(run, row)),
                    "candidate": dict(spec.candidate), "contract": source_contract(run, row),
                    "reference_cell": "A" if spec.direction == "original" else "C",
                    "notices": NOTICES, "defaults": {"trials": 1000, "seed": DEFAULT_SEED}, "max_trials": MAX_TRIALS}
            if kind == "exit-diagnostic":
                from src.baseline.exit_diagnostic import diagnostic_policies, DIAGNOSTIC_VERSION
                policies = diagnostic_policies(spec)
                info.update(diagnostic_version=DIAGNOSTIC_VERSION,
                    reference_cell=f"managed_3r / {spec.direction}",
                    exit_policies={n: {"target_r": t, "exit": m.to_dict()} for n, (t, m) in policies.items()})
            if kind == "sensitivity":
                info.update(sensitivity_options(con, run, spec))
            if kind == "next-bar-be":
                info.update(next_bar_be_options(con, run, spec))
            return info
        finally:
            con.close()

    @app.get(prefix + "/options", endpoint=f"{kind}_options")
    def baseline_options(run_id, result_id):
        try:
            return jsonify(source(run_id, result_id))
        except Exception as exc:
            return jsonify(error=str(exc)), 400

    @app.post(prefix + "/run", endpoint=f"{kind}_start")
    def baseline_start(run_id, result_id):
        try:
            payload = request.get_json(silent=True)
            if not isinstance(payload, dict) or set(payload) - {"seed", "trials", "source_digest"}:
                raise ValueError("Only source_digest, seed and trials are allowed")
            info = source(run_id, result_id)
            if payload.get("source_digest") != info["source_digest"]:
                raise ValueError("Frozen source changed; reload its configuration")
            config = request_type(run_id, result_id, info["source_digest"],
                                     payload.get("seed", DEFAULT_SEED), payload.get("trials", info["defaults"]["trials"]))
            return jsonify(manager.start_run(config, connection_factory)), 202
        except StudyBusy as exc:
            return jsonify(error=str(exc)), 409
        except Exception as exc:
            return jsonify(error=str(exc)), 400

    @app.get(prefix + "/status", endpoint=f"{kind}_status")
    def baseline_source_status(run_id, result_id):
        state = manager.get_status()
        config = state.get("config", {})
        if config.get("run_id") != run_id or config.get("result_id") != result_id:
            return jsonify(status="IDLE", message="No study for this result in this process", progress_pct=0)
        return jsonify(state)

    @app.post(prefix + "/cancel", endpoint=f"{kind}_cancel")
    def baseline_cancel(run_id, result_id):
        # Keep the source check and cancellation atomic with respect to a new job.
        with manager._lock:
            config = manager.get_status().get("config", {})
            if config.get("run_id") != run_id or config.get("result_id") != result_id:
                return jsonify(error="Active study belongs to another result"), 409
            return jsonify(manager.cancel_run())

    @app.get(prefix + "/result", endpoint=f"{kind}_result")
    @app.get(prefix + "/export", endpoint=f"{kind}_export")
    def baseline_result(run_id, result_id):
        result = manager.get_result()
        if result is None or result["request"]["run_id"] != run_id or result["request"]["result_id"] != result_id:
            return jsonify(error="No completed study for this result in this process; results disappear on restart"), 404
        response = jsonify(result)
        if request.path.endswith("/export"):
            response.headers["Content-Disposition"] = f'attachment; filename="{result["study_id"]}.json"'
        return response

    @app.get(f"/api/automation/{kind}/status", endpoint=f"{kind}_job_status")
    def baseline_job_status():
        from src.dashboard.system_status import job_status
        return jsonify(job_status(JOB_KINDS[kind]))


def sensitivity_options(con, run, spec):
    """What the Sensitivity section shows before anything runs: the frozen policies, the scenarios and the workload."""
    from src.baseline.engine import freeze_starts
    from src.baseline.exit_diagnostic import diagnostic_policies
    from src.sensitivity.engine import MAX_SENSITIVITY_EVALUATIONS, planned_evaluations
    from src.sensitivity.scenarios import QUALIFICATION, SCENARIOS, SENSITIVITY_VERSION
    policies = diagnostic_policies(spec)
    info = {"sensitivity_version": SENSITIVITY_VERSION, "reference_cell": f"managed_3r / {spec.direction} under S0",
            "exit_policies": {n: {"target_r": t, "exit": m.to_dict()} for n, (t, m) in policies.items()},
            "scenarios": [s.definition() for s in SCENARIOS], "qualification": QUALIFICATION,
            "limits": {"max_account_evaluations": MAX_SENSITIVITY_EVALUATIONS}}
    try:
        starts, _ = freeze_starts(con, spec, run)
        info["starts"] = {name: len(dates) for name, dates in starts.items()}
        info["fixed_evaluations"] = planned_evaluations(starts, len(policies), 0)
        info["evaluations_per_trial"] = planned_evaluations(starts, len(policies), 1) - info["fixed_evaluations"]
    except Exception as exc:                      # start coverage is reported, never hidden; the engine re-checks it
        info["workload_error"] = str(exc)
    return info


def next_bar_be_options(con, run, spec):
    from src.baseline.engine import freeze_starts
    from src.baseline.exit_diagnostic import diagnostic_policies
    from src.sensitivity.engine import MAX_SENSITIVITY_EVALUATIONS
    from src.sensitivity.next_bar_be import VERSION, S3, QUALIFICATION, NOTICES, planned_evaluations
    from src.sensitivity.scenarios import S0
    policies = diagnostic_policies(spec)
    info = {"next_bar_be_version": VERSION, "reference_cell": f"managed_3r / {spec.direction} under S0",
            "exit_policies": {n: {"target_r": t, "exit": m.to_dict()} for n, (t, m) in policies.items()},
            "scenarios": [s.definition() for s in (S0, S3)], "qualification": QUALIFICATION, "notices": NOTICES,
            "defaults": {"trials": 10, "seed": DEFAULT_SEED},
            "limits": {"max_account_evaluations": MAX_SENSITIVITY_EVALUATIONS}}
    try:
        starts, _ = freeze_starts(con, spec, run)
        info["starts"] = {name: len(dates) for name, dates in starts.items()}
        info["fixed_evaluations"] = planned_evaluations(starts, 0)
        info["evaluations_per_trial"] = planned_evaluations(starts, 1) - info["fixed_evaluations"]
    except Exception as exc:
        info["workload_error"] = str(exc)
    return info
