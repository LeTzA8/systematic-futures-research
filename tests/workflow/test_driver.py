"""The pipeline driver THREAD (a real file-backed deployment): it advances pipelines on its own connection, stops when nothing is left
to do, and is started again by the next action.  The database is an in-memory DuckDB (the thread gets a cursor, exactly as the
existing runner tests do); the engines are the scripted fake ports.  Nothing touches ``data/``.
"""

from __future__ import annotations

from pathlib import Path
import threading
import time

import duckdb
import pytest

import src.research_db as research_db
from src.workflow import machine as m
from src.workflow import store
from src.workflow.manager import PipelineManager
from tests.workflow.fakes import AUTOMATION, COVERAGE, RESEARCH, FakePorts

REQUEST = {"research": {}, "handoff": {"selection": "pareto"},
           "automation": {"exit_space": {"target_rs": [2.0], "strategies": {"fixed_target": {}}}}}


@pytest.fixture
def env(monkeypatch):
    con = duckdb.connect()
    ports = FakePorts()
    manager = PipelineManager()
    manager.configure(ports, Path("not-a-real.duckdb"), fixed=True)         # a path: the manager runs a real driver thread
    manager.poll_seconds = 0.02
    monkeypatch.setattr(research_db, "init_research_db", lambda path: con.cursor())
    yield {"con": con, "ports": ports, "manager": manager}
    manager.stop_driver()
    con.close()


def wait_for(predicate, what, seconds=15.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {what}")


def status(env, pipeline_id):
    return store.get(env["con"].cursor(), pipeline_id).status


def driver_alive(env):
    thread = env["manager"]._thread
    return thread is not None and thread.is_alive()


def test_the_driver_thread_advances_a_pipeline_stage_by_stage_and_stops_when_it_waits_for_the_user(env):
    manager, ports = env["manager"], env["ports"]
    pipeline, _ = manager.create(env["con"].cursor(), REQUEST)
    assert pipeline.status == m.RESEARCH_RUNNING and driver_alive(env)             # a real thread now drives it
    ports.finish(RESEARCH)
    wait_for(lambda: status(env, pipeline.pipeline_id) == m.COVERAGE_REQUIRED, "COVERAGE_REQUIRED")
    wait_for(lambda: not driver_alive(env), "the driver to stop (nothing to drive while the user decides)")
    assert manager.get_status()["status"] == m.STATUS_WAITING and ports.count("start_coverage_build") == 0

    # The user's action starts a new driver, which carries the pipeline to the end and then stops again.
    manager.build_coverage(env["con"].cursor(), pipeline.pipeline_id, ["layer-orig-1.25R", "layer-rev-1.25R"])
    ports.finish(COVERAGE)
    wait_for(lambda: status(env, pipeline.pipeline_id) == m.AUTOMATION_RUNNING, "AUTOMATION_RUNNING")
    ports.finish(AUTOMATION)
    wait_for(lambda: status(env, pipeline.pipeline_id) == m.COMPLETED, "COMPLETED")
    wait_for(lambda: not driver_alive(env), "the driver to stop after completion")
    assert manager.get_status()["status"] == m.STATUS_COMPLETE and manager.get_status()["pipeline_id"] == pipeline.pipeline_id


def test_a_kick_while_the_driver_is_finishing_is_never_lost(env):
    manager, ports = env["manager"], env["ports"]
    ports.coverage_steps = []
    for index in range(5):                                                         # five pipelines back to back, each needs a driver
        request = {**REQUEST, "automation": {"exit_space": {"target_rs": [2.0 + index], "strategies": {"fixed_target": {}}}}}
        pipeline, _ = manager.create(env["con"].cursor(), request)
        ports.finish(RESEARCH)
        wait_for(lambda: status(env, pipeline.pipeline_id) == m.AUTOMATION_RUNNING, f"pipeline {index} to reach Automation")
        ports.finish(AUTOMATION)
        wait_for(lambda: status(env, pipeline.pipeline_id) == m.COMPLETED, f"pipeline {index} to complete")
        ports.jobs[RESEARCH] = {**ports.jobs[RESEARCH], "status": "IDLE", "started_at": None}
        ports.jobs[AUTOMATION] = {**ports.jobs[AUTOMATION], "status": "IDLE", "started_at": None}
        ports.research_runs.clear()
        ports.automation_runs.clear()
    assert all(p.status == m.COMPLETED for p in store.list_pipelines(env["con"].cursor()))


def test_a_new_process_resumes_an_unfinished_pipeline_on_its_own_driver(env):
    manager, ports = env["manager"], env["ports"]
    ports.coverage_steps = []
    pipeline, _ = manager.create(env["con"].cursor(), REQUEST)
    manager.stop_driver()                                                          # the old process dies mid-Research ...
    ports.reset_jobs()
    ports.research_runs.add("RV2-FAKE00000001")                                    # ... after its Research run was saved
    fresh = PipelineManager()
    fresh.configure(ports, Path("not-a-real.duckdb"), fixed=True)
    fresh.poll_seconds = 0.02
    try:
        assert fresh.get_status()["status"] == m.STATUS_IDLE
        fresh.recover(env["con"].cursor())
        wait_for(lambda: status(env, pipeline.pipeline_id) == m.AUTOMATION_RUNNING, "the resumed pipeline to reach Automation")
        assert fresh.get_status()["pipeline_id"] == pipeline.pipeline_id
        ports.finish(AUTOMATION)
        wait_for(lambda: status(env, pipeline.pipeline_id) == m.COMPLETED, "the resumed pipeline to complete")
    finally:
        fresh.stop_driver()


def test_the_driver_survives_a_bad_tick_and_keeps_advancing(env, monkeypatch):
    manager, ports = env["manager"], env["ports"]
    original, failures = manager.orchestrator.advance, []

    def flaky(con, pipeline_id):
        # Only the DRIVER's first tick fails (the creating request calls advance too and must not).
        if threading.current_thread().name == "PipelineDriver" and not failures:
            failures.append(1)
            raise RuntimeError("one bad tick")
        return original(con, pipeline_id)

    monkeypatch.setattr(manager.orchestrator, "advance", flaky)
    pipeline, _ = manager.create(env["con"].cursor(), REQUEST)
    wait_for(lambda: failures == [1], "the driver's first tick to fail")
    ports.finish(RESEARCH)
    wait_for(lambda: status(env, pipeline.pipeline_id) == m.COVERAGE_REQUIRED, "the pipeline to advance past the failing tick")
    assert failures == [1]
