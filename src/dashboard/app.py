"""Flask web application for Setup Inspector.

Provides lightweight REST endpoints for setup exploration, canonical candle retrieval
with deterministic clock-aligned timeframe aggregation, and manual audit review persistence.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
import sys
from typing import Any
from urllib.parse import urlencode


# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from flask import Flask, Response, abort, jsonify, redirect, render_template, request, url_for

from src.dashboard import settings_api
from src.dashboard.queries import (
    SUPPORTED_TIMEFRAMES,
    get_canonical_setup_navigation,
    get_dashboard_db,
    get_review,
    get_setup_by_id,
    get_setup_candles,
    get_setup_features,
    get_slice_setup_navigation,
    get_slice_setups_page,
    save_review,
    setup_exists,
)
from src.dashboard.system_status import (
    SYSTEM_SECTIONS,
    build_overview,
    build_system_status,
    job_status,
)
from src.replay.results import ManagedResultsUnavailable

logger = logging.getLogger("backtest_dashboard")
logging.basicConfig(level=logging.INFO)

app = Flask(
    __name__,
    template_folder=str(Path(__file__).parent / "templates"),
    static_folder=str(Path(__file__).parent / "static"),
)
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0


@app.after_request
def add_no_cache_headers(response):
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


import threading

# Persistent shared DuckDB connection
_db_con = None
_db_lock = threading.Lock()


def get_db():
    global _db_con
    with _db_lock:
        if _db_con is None:
            _db_con = get_dashboard_db()
        return _db_con.cursor()


def _database_file(con) -> str:
    """Return the backing DuckDB file, or an empty string for in-memory databases."""
    try:
        rows = con.execute("PRAGMA database_list").fetchall()
        return str(rows[0][2]) if rows and rows[0][2] else ""
    except Exception:
        return ""


# Reusable Prop rulebooks and the read-only Data / Signal facts (src/dashboard/settings_api.py).
settings_api.register(app, get_db, _database_file)


def get_signal_validation_db():
    """Existing shared cursor or an existing read-only file; never call a schema initializer."""
    import duckdb
    from src.research_db import DEFAULT_DB_PATH
    with _db_lock:
        if _db_con is not None:
            return _db_con.cursor()
    if not DEFAULT_DB_PATH.is_file():
        raise FileNotFoundError("Existing canonical research database is required")
    return duckdb.connect(str(DEFAULT_DB_PATH), read_only=True)


from src.dashboard import signal_validation_api
signal_validation_api.register(app, get_signal_validation_db)
from src.dashboard import baseline_api
baseline_api.register(app, get_signal_validation_db)
from src.dashboard import nested_walkforward_api
nested_walkforward_api.register(app, get_signal_validation_db)


# The product is one pipeline: SETUPS -> SIMULATE -> RESEARCH, plus SETTINGS.  Everything else is either part of
# one of those four (Opportunity detail hangs off a Setup's matches) or a hidden legacy page kept reachable
# by its direct URL (/overview, /explorer, /execution, /classic, the Combination Research pages).


@app.route('/')
def index():
    '''The product starts at Setups.  A single redirect: the Overview is no longer a landing page.'''
    return redirect(url_for('strategy_setups_page'))


@app.route('/overview')
def overview_page():
    '''Hidden legacy page: the state of the research environment (System details now live in Settings).'''
    return render_template('overview.html', active_page='overview')


@app.route('/classic')
def classic():
    '''Retired legacy compatibility dashboard.

    Returns a 302 redirect to /setups/<setup_id> if setup_id is specified.
    Otherwise returns 410 Gone with links to current workspaces.
    '''
    setup_id = request.args.get('setup_id', '').strip()
    if setup_id:
        return redirect(url_for('setup_detail_page', setup_id=setup_id), code=302)
    response_body = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Legacy Dashboard Retired · Backtest Research Dashboard</title>
    <link rel="stylesheet" href="/static/css/dashboard.css">
    <link rel="stylesheet" href="/static/css/shell.css">
</head>
<body class="shell-body">
    <div style="max-width: 600px; margin: 80px auto; padding: 32px; background: var(--bg-surface, #131a29); border: 1px solid var(--border-color, #1e293b); border-radius: 8px; text-align: center;">
        <h1 style="font-size: 1.5rem; margin-bottom: 12px; color: var(--text-primary, #f8fafc);">Legacy Dashboard Retired</h1>
        <p style="color: var(--text-secondary, #94a3b8); margin-bottom: 24px; line-height: 1.5;">
            The legacy single-page dashboard has been retired. Please use the current multi-page workspace.
        </p>
        <div style="display: flex; gap: 12px; justify-content: center; flex-wrap: wrap;">
            <a href="/strategies/setups" class="btn btn-primary" style="padding: 8px 16px; border-radius: 6px; text-decoration: none;">Setups</a>
            <a href="/simulate" class="btn btn-secondary" style="padding: 8px 16px; border-radius: 6px; text-decoration: none;">Simulate</a>
            <a href="/research" class="btn btn-secondary" style="padding: 8px 16px; border-radius: 6px; text-decoration: none;">Research</a>
        </div>
    </div>
</body>
</html>"""
    return Response(response_body, status=410, mimetype='text/html')


@app.route('/setups')
def setups_page():
    setup_id = request.args.get('setup_id', '').strip()
    if setup_id:
        query_pairs = [
            (key, value)
            for key, values in request.args.lists()
            if key != 'setup_id'
            for value in values
        ]
        target = url_for('setup_detail_page', setup_id=setup_id)
        query = urlencode(query_pairs)
        return redirect(f'{target}?{query}' if query else target)
    return render_template(
        'setups/index.html',
        active_page='setups',
    )


@app.route('/setups/<setup_id>')
def setup_detail_page(setup_id: str):
    con = get_db()
    found = setup_exists(con, setup_id)
    # Opportunity detail is reached from a Setup's matches (Setups > Setup > Match > Opportunity); the match link
    # carries the originating SetupDefinition so the page can lead back to it.
    origin = _origin_setup(con, request.args.get('from_setup', ''))
    return (
        render_template(
            'setups/detail.html',
            active_page='setups',
            initial_setup_id=setup_id,
            setup_not_found=not found,
            origin_setup=origin,
        ),
        200 if found else 404,
    )


def _origin_setup(con, setup_definition_id: str) -> dict[str, str] | None:
    """The saved SetupDefinition an Opportunity was opened from, or ``None`` (never raises, never writes)."""
    setup_definition_id = str(setup_definition_id or '').strip()
    if not setup_definition_id:
        return None
    from src.research.setup_definitions import current_setup_definition, load_setup_definition

    try:
        current = current_setup_definition()
        definition = current if setup_definition_id == current.id else load_setup_definition(con, setup_definition_id)
    except Exception:
        logger.exception('Could not resolve the originating SetupDefinition %s', setup_definition_id)
        return None
    if definition is None:
        return None
    return {'id': definition.id, 'name': definition.name}


@app.route('/explorer')
def explorer_page():
    return render_template(
        'explorer/index.html',
        active_page='explorer',
    )


@app.route('/research')
def research_page():
    """Research is the setup + risk + direction search (Runs / New Research). One redirect, no chain."""
    return redirect(url_for('research_v2_page'))


# The route names below keep the "v2" implementation suffix; the product simply calls this Research.
@app.route('/research/v2')
def research_v2_page():
    """Research landing: saved runs and the active job."""
    return render_template('research/v2_index.html', active_page='research', research_section='runs')


@app.route('/research/v2/new')
def research_v2_new_page():
    return render_template('research/v2_new.html', active_page='research', research_section='new')


@app.route('/research/v2/runs/<run_id>')
def research_v2_run_page(run_id: str):
    return render_template('research/v2_run.html', active_page='research', research_section='runs', run_id=run_id)


@app.route('/research/v2/runs/<run_id>/results/<result_id>')
def research_v2_result_page(run_id: str, result_id: str):
    return render_template(
        'research/v2_result.html', active_page='research', research_section='runs', run_id=run_id, result_id=result_id,
    )


# ---- Legacy Combination Research: hidden from navigation, reachable by direct URL, backend untouched ----


@app.route('/research/legacy')
def research_legacy_runs_page():
    return render_template('research/index.html', active_page='research', research_section='legacy_runs')


@app.route('/research/new')
def research_new_page():
    return render_template('research/new.html', active_page='research', research_section='legacy_new')


@app.route('/research/runs/<run_id>')
def research_run_page(run_id: str):
    return render_template(
        'research/run.html',
        active_page='research',
        research_section='legacy_runs',
        run_id=run_id,
    )


@app.route('/research/walkforward')
def research_walkforward_page():
    return render_template(
        'research/walkforward.html',
        active_page='research',
        research_section='legacy_walkforward',
    )


# Setup Architecture V2 uses "opportunity" for an individual event and
# "setup" for a saved full conjunction.  The legacy /setups routes remain in
# place for existing event links.
@app.route('/strategies/setups')
def strategy_setups_page():
    return render_template('strategies/setups.html', active_page='strategy_setups')


@app.route('/strategies/setups/<setup_definition_id>')
def strategy_setup_detail_page(setup_definition_id: str):
    return render_template(
        'strategies/setup_detail.html', active_page='strategy_setups',
        setup_definition_id=setup_definition_id,
    )


@app.route('/simulate')
def simulate_page():
    """Simulate: choose a saved Setup Dataset on the page, then the one generic simulator.

    ``?setup=<setup_definition_id>`` preselects the dataset (links from Setups, Research results and old
    bookmarks); the rest of the query is the compact simulation configuration the page itself reads and writes.
    """
    return render_template('simulate.html', active_page='simulate', initial_setup_id=request.args.get('setup', '').strip())


@app.route('/strategies/setups/<setup_definition_id>/simulate')
def strategy_setup_simulate_page(setup_definition_id: str):
    """Compatibility route: one redirect into the single simulator page, keeping the whole configuration."""
    return redirect(simulate_url(setup_definition_id, _passthrough_query(exclude=('setup',))))


def simulate_url(setup_definition_id: str, query: Any = ()) -> str:
    """The canonical address of the simulator for one SetupDefinition (extra ``query`` pairs follow ``setup``)."""
    pairs = [('setup', setup_definition_id), *(query.items() if isinstance(query, dict) else query)]
    return f"{url_for('simulate_page')}?{urlencode([(key, value) for key, value in pairs if value is not None])}"


def _passthrough_query(exclude: tuple[str, ...] = ()) -> list[tuple[str, str]]:
    return [(key, value) for key, values in request.args.lists() if key not in exclude for value in values]


@app.route('/automation')
def automation_page():
    return redirect(url_for('automation_runs_page'))


@app.route('/automation/runs')
def automation_runs_page():
    return render_template('automation/index.html', active_page='automation')


@app.route('/automation/new')
def automation_new_page():
    return render_template('automation/new.html', active_page='automation')


@app.route('/automation/pipelines')
def automation_pipelines_page():
    return render_template('automation/pipelines.html', active_page='automation')


@app.route('/automation/pipelines/new')
def automation_pipeline_new_page():
    return render_template('automation/pipeline_new.html', active_page='automation')


@app.route('/automation/pipelines/<pipeline_id>')
def automation_pipeline_page(pipeline_id: str):
    return render_template('automation/pipeline.html', active_page='automation', pipeline_id=pipeline_id)


@app.route('/automation/runs/<run_id>')
def automation_run_page(run_id: str):
    return render_template('automation/run.html', active_page='automation', run_id=run_id)


@app.route('/automation/runs/<run_id>/results/<result_id>')
def automation_result_page(run_id: str, result_id: str):
    return render_template(
        'automation/result.html', active_page='automation', run_id=run_id, result_id=result_id,
    )


@app.route('/research/features')
def research_features_page():
    """The full Feature Catalog (a reference, linked from the setup builder; not a navigation destination)."""
    return render_template('research/features.html', active_page='strategy_setups')


# Candidate Workspace tabs and the lens each tab's backend actually applies. The
# templates render these flags so every tab states which semantics it displays.
CANDIDATE_TABS: tuple[dict[str, Any], ...] = (
    {'key': 'summary', 'label': 'Summary', 'direction': True, 'break_even': True},
    {'key': 'population', 'label': 'Population', 'direction': True, 'break_even': False},
    {'key': 'stability', 'label': 'Stability', 'direction': False, 'break_even': False},
    {'key': 'execution', 'label': 'Execution', 'direction': False, 'break_even': False},
    {'key': 'paths', 'label': '30-Day Paths', 'direction': True, 'break_even': True},
)
CANDIDATE_TAB_BY_KEY = {tab['key']: tab for tab in CANDIDATE_TABS}


def _candidate_lens_query() -> str:
    """Lens parameters carried between candidate tabs."""
    params: dict[str, str] = {}
    if request.args.get('direction', '').strip().lower() == 'reverse':
        params['direction'] = 'reverse'
    raw_be = request.args.get('be', '').strip()
    try:
        if raw_be and math.isfinite(float(raw_be)) and float(raw_be) > 0:
            params['be'] = raw_be
    except ValueError:
        pass
    return urlencode(params)


@app.route('/research/runs/<run_id>/candidates/<candidate_id>')
def research_candidate_page(run_id: str, candidate_id: str):
    target = url_for('research_candidate_tab_page', run_id=run_id, candidate_id=candidate_id, tab='summary')
    query = request.query_string.decode('utf-8')
    return redirect(f'{target}?{query}' if query else target)


@app.route('/research/runs/<run_id>/candidates/<candidate_id>/<tab>')
def research_candidate_tab_page(run_id: str, candidate_id: str, tab: str):
    active_tab = CANDIDATE_TAB_BY_KEY.get(tab)
    if active_tab is None:
        abort(404)
    lens_query = _candidate_lens_query()
    tab_urls = {}
    for item in CANDIDATE_TABS:
        url = url_for('research_candidate_tab_page', run_id=run_id, candidate_id=candidate_id, tab=item['key'])
        tab_urls[item['key']] = f'{url}?{lens_query}' if lens_query else url
    return render_template(
        f'research/candidate_{tab}.html',
        active_page='research',
        research_section='legacy_runs',
        run_id=run_id,
        candidate_id=candidate_id,
        candidate_tabs=CANDIDATE_TABS,
        active_tab=active_tab,
        tab_urls=tab_urls,
    )


@app.route('/execution')
def execution_page():
    return render_template('execution.html', active_page='execution')


@app.route('/system')
def system_page():
    '''System health (also Settings > System). Kept at its own address for compatibility.'''
    return render_template('system.html', active_page='settings')


@app.route('/settings')
def settings_page():
    """Settings: reusable Prop rulebooks, risk policies, execution profiles, the read-only Data / Signal facts and System."""
    return render_template('settings.html', active_page='settings')


def _status_connection():
    '''Open the shared research connection for a read-only status request.'''
    try:
        return get_db(), None
    except Exception as exc:
        logger.exception('Status request could not open the research database')
        return None, (jsonify({'error': f'Research database unavailable: {exc}'}), 503)


@app.route('/api/overview')
def api_overview():
    '''Headline dataset counts, latest research activity, recent runs and data health.

    Observational only: every statement is a read, so loading the Overview can never
    create a table, start a job or trigger a replay.
    '''
    con, failure = _status_connection()
    if failure:
        return failure
    return jsonify(build_overview(con, database_file=_database_file(con)))


@app.route('/api/system/status')
def api_system_status():
    '''Read-only snapshot of the research environment.

    ``sections`` (comma separated) limits the response, for example ``sections=jobs``
    refreshes job state without touching the database.
    '''
    raw = request.args.get('sections', '').strip()
    sections = [part.strip() for part in raw.split(',') if part.strip()] if raw else None
    unknown = [name for name in (sections or []) if name not in SYSTEM_SECTIONS]
    if unknown:
        return jsonify({
            'error': f"Unknown system section(s): {', '.join(unknown)}",
            'sections': list(SYSTEM_SECTIONS),
        }), 400

    if sections == ['jobs']:
        # Job state lives in memory; do not hold or require a database connection.
        return jsonify(build_system_status(None, sections=sections))
    con, failure = _status_connection()
    if failure:
        return failure
    return jsonify(build_system_status(con, database_file=_database_file(con), sections=sections))


@app.route('/api/setups/navigation')
def api_setup_navigation():
    '''Return bounded previous/next navigation over all canonical setups.'''
    setup_id = request.args.get('setup_id', '').strip() or None
    review_status = request.args.get('review_status', '').strip() or None
    con = get_db()
    try:
        if setup_id and not setup_exists(con, setup_id):
            return jsonify({'error': f'''Setup '{setup_id}' not found'''}), 404
        return jsonify(get_canonical_setup_navigation(con, setup_id=setup_id, review_status=review_status))
    except Exception as exc:
        logger.exception('Failed to navigate canonical setups')
        return jsonify({'error': str(exc)}), 500


@app.route('/api/setups/random')
def api_setup_random():
    '''Return a random setup_id from canonical setups (filtered by review_status if specified).'''
    review_status = request.args.get('review_status', '').strip() or None
    con = get_db()
    try:
        from src.dashboard.queries import get_random_canonical_setup
        setup_id = get_random_canonical_setup(con, review_status=review_status)
        return jsonify({'setup_id': setup_id, 'found': setup_id is not None})
    except Exception as exc:
        logger.exception('Failed to select random canonical setup')
        return jsonify({'error': str(exc)}), 500


def _setup_records(df) -> list[dict[str, Any]]:
    """Navigator list entries (shared by /api/setups and the Explorer population)."""
    records = []
    for _, row in df.iterrows():
        records.append(
            {
                "setup_id": row["setup_id"],
                "session_date": str(row["session_date"]),
                "side": row["side"],
                "instrument": row["instrument"],
                "signal_ts": str(row["signal_ts"]),
                "review_status": row.get("review_status") if isinstance(row.get("review_status"), str) else None,
            }
        )
    return records


def _optional_json_value(value: Any) -> Any:
    '''Convert nullable dataframe scalars to strict JSON values.'''
    if value is None or value.__class__.__name__ in {'NAType', 'NaTType'}:
        return None
    if hasattr(value, 'item'):
        try:
            value = value.item()
        except (TypeError, ValueError):
            pass
    if isinstance(value, float) and math.isnan(value):
        return None
    if hasattr(value, 'isoformat'):
        return str(value)
    return value


def _slice_setup_records(df) -> list[dict[str, Any]]:
    '''Compact setup rows for the paged Stage 5 Explorer table.'''
    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        r_multiple = _optional_json_value(row.get('r_multiple'))
        records.append(
            {
                'setup_id': row['setup_id'],
                'session_date': str(row['session_date']),
                'side': row['side'],
                'instrument': row['instrument'],
                'signal_ts': str(row['signal_ts']),
                'review_status': (
                    row.get('review_status')
                    if isinstance(row.get('review_status'), str)
                    else None
                ),
                'outcome': _optional_json_value(row.get('outcome')),
                'exit_reason': _optional_json_value(row.get('exit_reason')),
                'r_multiple': float(r_multiple) if r_multiple is not None else None,
            }
        )
    return records


@app.route("/api/setup/<setup_id>")
def api_get_setup(setup_id: str):
    """Retrieve setup metadata, prices, contracts, and SGT timestamps."""
    con = get_db()
    try:
        setup = get_setup_by_id(con, setup_id)
    except KeyError:
        return jsonify({"error": f"Setup '{setup_id}' not found"}), 404
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    # Ensure all timestamp objects are JSON serializable
    clean_setup = {}
    for k, v in setup.items():
        if hasattr(v, "isoformat"):
            clean_setup[k] = str(v)
        else:
            clean_setup[k] = v

    # Stored research features for the inspector panel. A problem here must never
    # stop the canonical setup and chart from loading.
    try:
        clean_setup.update(get_setup_features(con, setup_id))
    except Exception as e:
        logger.exception("Failed to load setup features for %s", setup_id)
        clean_setup["features"] = None
        clean_setup["feature_panel"] = {
            "setup_id": setup_id,
            "available": False,
            "message": f"Setup features unavailable: {e}",
            "groups": [],
        }

    return jsonify(clean_setup)


@app.route("/api/setup/<setup_id>/bars")
def api_get_setup_bars(setup_id: str):
    """Retrieve synchronized NQ and ES bars for this setup window.

    Query parameters:
      timeframe: 1s | 1m | 5m | 15m | 30m | 1h (default: 1m)
      lookback: integer minutes (default: 30)
      lookforward: integer minutes (default: 60)
    """
    timeframe = request.args.get("timeframe", "1m").lower()
    if timeframe not in SUPPORTED_TIMEFRAMES:
        return jsonify({"error": f"Invalid timeframe '{timeframe}'. Must be one of {SUPPORTED_TIMEFRAMES}"}), 400

    try:
        lookback = int(request.args.get("lookback", 30))
        lookforward = int(request.args.get("lookforward", 60))
    except ValueError:
        return jsonify({"error": "lookback and lookforward must be integers"}), 400

    con = get_db()
    try:
        candles_data = get_setup_candles(
            con,
            setup_id,
            timeframe=timeframe,
            lookback_minutes=lookback,
            lookforward_minutes=lookforward,
        )
    except KeyError:
        return jsonify({"error": f"Setup '{setup_id}' not found"}), 404
    except Exception as e:
        logger.exception("Failed to retrieve candles for setup %s", setup_id)
        return jsonify({"error": str(e)}), 500

    return jsonify(candles_data)


@app.route("/api/setup/<setup_id>/review", methods=["GET", "POST"])
def api_setup_review(setup_id: str):
    """Retrieve or save manual audit review for a setup."""
    con = get_db()

    if request.method == "GET":
        rev = get_review(con, setup_id)
        return jsonify({"setup_id": setup_id, "review": rev})

    # POST request
    data = request.get_json(silent=True) or {}
    status = data.get("review_status")
    notes = data.get("review_notes", "")

    if not status:
        return jsonify({"error": "Missing 'review_status' field"}), 400

    try:
        # Verify setup exists first
        get_setup_by_id(con, setup_id)
        save_review(con, setup_id, status, notes)
        saved = get_review(con, setup_id)
        return jsonify({"success": True, "setup_id": setup_id, "review": saved})
    except KeyError:
        return jsonify({"error": f"Setup '{setup_id}' not found"}), 404
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        logger.exception("Failed to save review for setup %s", setup_id)
        return jsonify({"error": str(e)}), 500


@app.route("/api/replay/fixed-r/<setup_id>")
def api_get_setup_fixed_r(setup_id: str):
    """Retrieve raw single-setup Fixed-R replay result.
    
    Query parameters:
      target_r: float (default: 2.0)
      resolution: 1m | 1s (default: 1m)
      risk_budget_usd: float (optional, e.g. 300.0)
      fee_profile: str (optional, e.g. 'retail_standard')
    """
    try:
        target_r = float(request.args.get("target_r", 2.0))
    except ValueError:
        return jsonify({"error": "target_r must be a valid float"}), 400

    resolution = request.args.get("resolution", "1m").lower()
    fee_profile = request.args.get("fee_profile")

    risk_budget_usd = None
    risk_budget_param = request.args.get("risk_budget_usd")
    if risk_budget_param is not None and risk_budget_param.strip() != "":
        try:
            import math
            risk_budget_usd = float(risk_budget_param)
            if risk_budget_usd <= 0 or math.isnan(risk_budget_usd) or math.isinf(risk_budget_usd):
                return jsonify({"error": "risk_budget_usd must be a positive finite number"}), 400
        except ValueError:
            return jsonify({"error": "risk_budget_usd must be a valid float"}), 400

    fee_profile = request.args.get("fee_profile", default=None, type=str)
    slippage_profile = request.args.get("slippage_profile", default=None, type=str)

    from src.replay.results import FixedRResultsUnavailable

    con = get_db()
    try:
        from src.dashboard.queries import get_setup_fixed_r_outcome
        res = get_setup_fixed_r_outcome(
            con,
            setup_id,
            target_r=target_r,
            resolution=resolution,
            risk_budget_usd=risk_budget_usd,
            fee_profile=fee_profile,
            slippage_profile=slippage_profile,
        )
        return jsonify(res)
    except FixedRResultsUnavailable as exc:
        return jsonify(exc.to_dict()), 409
    except KeyError:
        return jsonify({"error": f"Setup '{setup_id}' not found"}), 404
    except Exception as e:
        logger.exception("Failed to compute Fixed-R for setup %s", setup_id)
        return jsonify({"error": str(e)}), 500


@app.route("/api/replay/fee-profiles")
def api_get_fee_profiles():
    """Return list of available fee profiles."""
    from src.replay.fees import SUPPORTED_FEE_PROFILES
    profiles = [
        {
            "name": p.name,
            "description": p.description,
            "is_provisional": p.is_provisional,
            "default_total_per_side": p.default_schedule.total_per_contract_side_usd,
        }
        for p in SUPPORTED_FEE_PROFILES.values()
    ]
    return jsonify({"profiles": profiles})


@app.route("/api/replay/slippage-profiles")
def api_get_slippage_profiles():
    """Return list of available deterministic slippage profiles."""
    from src.replay.slippage import CANONICAL_SLIPPAGE_PROFILES, SLIPPAGE_PROFILE_LABELS
    profiles = [
        {
            "name": p.name,
            "label": SLIPPAGE_PROFILE_LABELS[p.name],
            "description": p.description,
            "entry_slippage_ticks": p.entry_slippage_ticks,
            "stop_slippage_ticks": p.stop_slippage_ticks,
            "target_slippage_ticks": p.target_slippage_ticks,
            "forced_exit_slippage_ticks": p.forced_exit_slippage_ticks,
            "is_sensitivity_scenario": p.is_sensitivity_scenario,
        }
        for p in CANONICAL_SLIPPAGE_PROFILES.values()
    ]
    return jsonify({"profiles": profiles})


def _replay_store_writer_busy():
    """A 409 response while a replay coverage build is writing the replay tables, else ``None`` (never overlap two writers)."""
    from src.replay.store_guard import replay_store_guard

    writer = replay_store_guard.writer()
    if not writer:
        return None
    return jsonify({"error": "A replay coverage build is writing the replay store; wait for it to finish before generating replay.",
                    "reason": "replay_store_busy", "holder": writer}), 409


@app.route("/api/replay/managed-results/run", methods=["POST"])
def api_run_managed_results():
    """Explicitly generate one exact break-even managed-result configuration."""
    from src.replay.managed_runner import (
        ManagedReplayBusyError,
        ManagedReplayConfig,
        managed_replay_manager,
    )
    from src.replay.results import managed_results_cache_status

    try:
        config = ManagedReplayConfig.from_mapping(request.get_json(silent=True) or {})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    con = get_db()
    cache = managed_results_cache_status(con, **config.to_dict())
    if cache["available"]:
        return jsonify({
            **cache,
            "status": "COMPLETE",
            "job_id": config.job_id(),
            "progress_pct": 100.0,
            "estimated_remaining_seconds": 0.0,
            "cached": True,
            "message": "Managed results were already cached.",
        })

    busy = _replay_store_writer_busy()
    if busy:
        return busy
    try:
        db_file = _database_file(con)
        if app.config.get("TESTING") or request.args.get("sync") == "1" or not db_file:
            state = managed_replay_manager.run_sync(config, con)
            return jsonify(state), 500 if state["status"] == "FAILED" else 200
        state = managed_replay_manager.start_run(config, Path(db_file))
        return jsonify(state), 200 if state.get("already_running") else 202
    except ManagedReplayBusyError as exc:
        return jsonify({
            "error": str(exc),
            "reason": "managed_replay_busy",
            "active_status": managed_replay_manager.get_status(),
        }), 409
    except Exception as exc:
        logger.exception("Failed to launch managed replay")
        return jsonify({"error": str(exc)}), 500


@app.route("/api/replay/managed-results/status")
def api_managed_results_status():
    """Return current managed replay job status."""
    return jsonify(job_status("managed_replay"))


@app.route("/api/replay/managed-results/cancel", methods=["POST"])
def api_cancel_managed_results():
    """Request cancellation before the managed replay persists its batch."""
    from src.replay.managed_runner import managed_replay_manager
    return jsonify(managed_replay_manager.cancel_run())


@app.route("/api/replay/position-size", methods=["GET", "POST"])
def api_position_size():
    """Compute point-in-time futures position sizing and optional fee evaluation.
    
    Query parameters (GET) or JSON body (POST):
      instrument: str ('ES' or 'NQ')
      risk_budget_usd: float (> 0)
      sizing_reference_price: float
      stop_price: float
      actual_fill_price: float (optional)
      fee_profile: str (optional)
      side: str (optional, default: 'buy')
    """
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
    else:
        data = request.args

    try:
        instrument = str(data.get("instrument", "")).strip()
        if not instrument:
            return jsonify({"error": "Missing required field: 'instrument'"}), 400

        if "risk_budget_usd" not in data:
            return jsonify({"error": "Missing required field: 'risk_budget_usd'"}), 400
        risk_budget_usd = float(data["risk_budget_usd"])

        if "sizing_reference_price" not in data:
            return jsonify({"error": "Missing required field: 'sizing_reference_price'"}), 400
        ref_price = float(data["sizing_reference_price"])

        if "stop_price" not in data:
            return jsonify({"error": "Missing required field: 'stop_price'"}), 400
        stop_price = float(data["stop_price"])

        act_fill = data.get("actual_fill_price")
        act_fill_price = float(act_fill) if act_fill is not None and str(act_fill).strip() != "" else None

        from src.replay.position_sizing import size_position
        result = size_position(
            instrument=instrument,
            risk_budget_usd=risk_budget_usd,
            sizing_reference_price=ref_price,
            stop_price=stop_price,
            actual_fill_price=act_fill_price,
        )
        res_dict = result.to_dict()

        # Optional fee evaluation
        fee_prof = data.get("fee_profile")
        if fee_prof is not None and str(fee_prof).strip() != "" and str(fee_prof).strip().lower() != "none":
            from src.replay.fees import calculate_trade_fees
            side = str(data.get("side", "buy"))
            exit_pr = data.get("exit_price")
            exit_price = float(exit_pr) if exit_pr is not None and str(exit_pr).strip() != "" else None
            outcome = data.get("outcome")

            fee_calc = calculate_trade_fees(
                instrument=instrument,
                contracts=result.contracts,
                planned_position_risk_usd=result.planned_position_risk_usd,
                fee_profile=fee_prof,
                side=side,
                fill_price=act_fill_price,
                exit_price=exit_price,
                outcome=outcome,
            )
            res_dict["fee_calculation"] = fee_calc.to_dict()

        return jsonify(res_dict)
    except (ValueError, TypeError) as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        logger.exception("Failed to size position")
        return jsonify({"error": str(e)}), 500



@app.route("/api/replay/fixed-r/generate", methods=["POST"])
def api_generate_fixed_r():
    """Explicitly generate canonical Fixed-R results for a target_r."""
    from src.replay.fixed_r_runner import (
        FixedRReplayBusyError,
        FixedRReplayConfig,
        fixed_r_replay_manager,
    )
    from src.replay.results import fixed_r_results_cache_status

    try:
        config = FixedRReplayConfig.from_mapping(request.get_json(silent=True) or {})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    con = get_db()
    cache = fixed_r_results_cache_status(con, **config.to_dict())
    if cache["available"]:
        return jsonify({
            **cache,
            "status": "COMPLETE",
            "job_id": config.job_id(),
            "progress_pct": 100.0,
            "estimated_remaining_seconds": 0.0,
            "cached": True,
            "message": "Fixed-R results are already generated and cached.",
        })

    busy = _replay_store_writer_busy()
    if busy:
        return busy
    try:
        db_file = _database_file(con)
        state = fixed_r_replay_manager.start_run(config, Path(db_file) if db_file else None)
        return jsonify(state), 200 if state.get("already_running") or state.get("cached") else 202
    except FixedRReplayBusyError as exc:
        return jsonify({
            "error": str(exc),
            "reason": "fixed_r_replay_busy",
            "active_status": fixed_r_replay_manager.get_status(),
        }), 409
    except Exception as exc:
        logger.exception("Failed to launch Fixed-R replay")
        return jsonify({"error": str(exc)}), 500


@app.route("/api/replay/fixed-r/status")
def api_fixed_r_status():
    """Return current Fixed-R replay job status."""
    return jsonify(job_status("fixed_r"))


@app.route("/api/replay/fixed-r/cancel", methods=["POST"])
def api_cancel_fixed_r():
    """Request cancellation before the Fixed-R replay persists its batch."""
    from src.replay.fixed_r_runner import fixed_r_replay_manager
    return jsonify(fixed_r_replay_manager.cancel_run())


@app.route("/api/analysis/filter-definitions")
def api_get_filter_definitions():
    """Retrieve the central filter dimension registry for the results slicer UI.

    Numeric dimensions carry their observed min/median/max as a threshold hint,
    and `features_status` says whether the derived setup_features table is built.
    """
    from src.replay.slicing import list_filter_definitions
    from src.research.feature_schema import setup_features_status

    con = get_db()
    return jsonify({
        "dimensions": list_filter_definitions(con),
        "features_status": setup_features_status(con),
    })


@app.route("/api/analysis/slice", methods=["POST"])
def api_analysis_slice():
    """Slice already-stored Fixed-R results by generic AND-only filter conditions.

    Reads only persisted `fixed_r_results` rows joined to canonical setup metadata.
    Never reruns the replay engine, regardless of which filters are supplied.

    JSON Body:
      target_r: float (default: 2.0)
      execution_model_version: str (default: "v1")
      resolution: 1m | 1s (default: "1m")
      filters: list of {"field", "operator", "value"} (default: [])
    """
    data = request.get_json(silent=True) or {}
    try:
        target_r = float(data.get("target_r", 2.0))
    except (ValueError, TypeError):
        return jsonify({"error": "target_r must be a valid float"}), 400

    execution_model_version = str(data.get("execution_model_version", "v1"))
    resolution = str(data.get("resolution", "1m")).lower()
    filters = data.get("filters", [])
    direction_mode = str(data.get("direction_mode", "original")).lower().strip()
    if direction_mode not in ("original", "reverse"):
        direction_mode = "original"

    con = get_db()
    try:
        from src.replay.slicing import slice_population
        result = slice_population(
            con,
            target_r=target_r,
            filters=filters,
            execution_model_version=execution_model_version,
            resolution=resolution,
            direction_mode=direction_mode,
        )
        return jsonify(result)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        logger.exception("Failed to compute results slice")
        return jsonify({"error": str(e)}), 500


@app.route("/api/analysis/slice/setups", methods=["POST"])
def api_analysis_slice_setups():
    """Setups of a Results Explorer population, for stepping through them in the navigator.

    Same JSON body as /api/analysis/slice. Reads stored rows only; never replays.
    Passing limit or offset opts into the bounded table response. Calls without
    either field retain the complete response for navigation/API consumers.
    """
    data = request.get_json(silent=True) or {}
    try:
        target_r = float(data.get("target_r", 2.0))
    except (ValueError, TypeError):
        return jsonify({"error": "target_r must be a valid float"}), 400

    direction_mode = str(data.get("direction_mode", "original")).lower().strip()
    if direction_mode not in ("original", "reverse"):
        direction_mode = "original"

    paging_requested = "limit" in data or "offset" in data
    limit = 50
    offset = 0
    if paging_requested:
        try:
            raw_limit = data.get("limit", 50)
            raw_offset = data.get("offset", 0)
            if isinstance(raw_limit, bool) or isinstance(raw_offset, bool):
                raise ValueError
            if isinstance(raw_limit, float) and not raw_limit.is_integer():
                raise ValueError
            if isinstance(raw_offset, float) and not raw_offset.is_integer():
                raise ValueError
            limit = int(raw_limit)
            offset = int(raw_offset)
        except (ValueError, TypeError):
            return jsonify({"error": "limit and offset must be integers"}), 400
        if not 1 <= limit <= 200:
            return jsonify({"error": "limit must be between 1 and 200"}), 400
        if offset < 0:
            return jsonify({"error": "offset must be non-negative"}), 400

    con = get_db()
    try:
        common = {
            "execution_model_version": str(data.get("execution_model_version", "v1")),
            "resolution": str(data.get("resolution", "1m")).lower(),
            "direction_mode": direction_mode,
        }
        if paging_requested:
            df, total = get_slice_setups_page(
                con,
                target_r,
                data.get("filters", []),
                limit=limit,
                offset=offset,
                **common,
            )
        else:
            from src.dashboard.queries import get_slice_setups
            df = get_slice_setups(
                con,
                target_r,
                data.get("filters", []),
                **common,
            )
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        logger.exception("Failed to list slice setups")
        return jsonify({"error": str(e)}), 500

    if paging_requested:
        records = _slice_setup_records(df)
        return jsonify({
            "count": total,
            "page_count": len(records),
            "setups": records,
            "offset": offset,
            "limit": limit,
            "has_more": offset + len(records) < total,
            "direction_mode": direction_mode,
        })
    records = _setup_records(df)
    return jsonify({"count": len(records), "setups": records, "direction_mode": direction_mode})


@app.route("/api/analysis/slice/navigation", methods=["POST"])
def api_analysis_slice_navigation():
    """Return one bounded previous/current/next window for an Explorer slice."""
    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        return jsonify({"error": "JSON body must be an object"}), 400
    try:
        target_r = float(data.get("target_r", 2.0))
    except (ValueError, TypeError):
        return jsonify({"error": "target_r must be a valid float"}), 400

    direction_mode = str(data.get("direction_mode", "original")).lower().strip()
    if direction_mode not in ("original", "reverse"):
        direction_mode = "original"
    setup_id = str(data.get("setup_id", "")).strip() or None
    review_status = str(data.get("review_status", "")).strip() or None

    con = get_db()
    try:
        if setup_id and not setup_exists(con, setup_id):
            return jsonify({"error": f"Setup '{setup_id}' not found"}), 404
        result = get_slice_setup_navigation(
            con,
            target_r,
            data.get("filters", []),
            setup_id=setup_id,
            execution_model_version=str(data.get("execution_model_version", "v1")),
            resolution=str(data.get("resolution", "1m")).lower(),
            direction_mode=direction_mode,
            review_status=review_status,
        )
        return jsonify(result)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        logger.exception("Failed to navigate slice setups")
        return jsonify({"error": str(e)}), 500


@app.route("/api/analysis/slice/random", methods=["POST"])
def api_analysis_slice_random():
    """Return a random setup_id from an Explorer slice (filtered by review_status if specified)."""
    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        return jsonify({"error": "JSON body must be an object"}), 400
    try:
        target_r = float(data.get("target_r", 2.0))
    except (ValueError, TypeError):
        return jsonify({"error": "target_r must be a valid float"}), 400

    direction_mode = str(data.get("direction_mode", "original")).lower().strip()
    if direction_mode not in ("original", "reverse"):
        direction_mode = "original"
    review_status = str(data.get("review_status", "")).strip() or None

    con = get_db()
    try:
        from src.dashboard.queries import get_random_slice_setup
        setup_id = get_random_slice_setup(
            con,
            target_r,
            data.get("filters", []),
            execution_model_version=str(data.get("execution_model_version", "v1")),
            resolution=str(data.get("resolution", "1m")).lower(),
            direction_mode=direction_mode,
            review_status=review_status,
        )
        return jsonify({"setup_id": setup_id, "found": setup_id is not None})
    except Exception as exc:
        logger.exception("Failed to select random slice setup")
        return jsonify({"error": str(exc)}), 500


# ---------------------------------------------------------------------------
# Execution Cost Analysis (Milestone: Batch Execution-Cost Analysis)
# ---------------------------------------------------------------------------


@app.route("/api/execution-cost-analysis")
def api_execution_cost_analysis():
    """Evaluate population-level or candidate-level execution costs for a given configuration."""
    try:
        scope = request.args.get("scope", "all").lower().strip()
        if scope not in {"all", "candidate"}:
            return jsonify({"error": "scope must be 'all' or 'candidate'"}), 400
        candidate_id = request.args.get("candidate_id")
        run_id = request.args.get("run_id")
        period_scope = request.args.get("period_scope", "all").lower().strip()

        target_r_arg = request.args.get("target_r")
        target_r = float(target_r_arg) if target_r_arg not in (None, "") else None
        if target_r is not None and (target_r <= 0 or math.isnan(target_r) or math.isinf(target_r)):
            return jsonify({"error": "target_r must be a positive finite number"}), 400
        risk_budget_usd = float(request.args.get("risk_budget_usd", 300.0))
        if risk_budget_usd <= 0 or math.isnan(risk_budget_usd) or math.isinf(risk_budget_usd):
            return jsonify({"error": "risk_budget_usd must be a positive finite number"}), 400
        fee_profile = request.args.get("fee_profile", "prop_firm_standard")
        slippage_profile = request.args.get("slippage_profile", "moderate")
    except (ValueError, TypeError) as e:
        return jsonify({"error": f"Invalid parameter: {e}"}), 400

    con = get_db()
    try:
        from src.replay.execution_analysis import (
            analyze_population_execution_costs,
            compare_execution_scenarios,
            analyze_candidate_execution_costs,
            compare_candidate_execution_scenarios,
        )

        if scope == "candidate" or candidate_id:
            if not run_id:
                return jsonify({"error": "run_id is required when scope='candidate'"}), 400
            if not candidate_id:
                return jsonify({"error": "candidate_id is required when scope='candidate'"}), 400

            analysis = analyze_candidate_execution_costs(
                con,
                candidate_id=candidate_id,
                run_id=run_id,
                target_r=target_r,
                risk_budget_usd=risk_budget_usd,
                fee_profile=fee_profile,
                slippage_profile=slippage_profile,
                period_scope=period_scope,
            )
            scenarios = compare_candidate_execution_scenarios(
                con,
                candidate_id=candidate_id,
                run_id=run_id,
                target_r=target_r,
                risk_budget_usd=risk_budget_usd,
                fee_profile=fee_profile,
                period_scope=period_scope,
            )
            return jsonify({
                "available": True,
                "scope": "candidate",
                "analysis": analysis.to_dict(),
                "scenarios": scenarios,
            })
        else:
            target_r = 2.0 if target_r is None else target_r
            analysis = analyze_population_execution_costs(
                con,
                target_r=target_r,
                risk_budget_usd=risk_budget_usd,
                fee_profile=fee_profile,
                slippage_profile=slippage_profile,
            )
            scenarios = compare_execution_scenarios(
                con,
                target_r=target_r,
                risk_budget_usd=risk_budget_usd,
                fee_profile=fee_profile,
            )
            return jsonify({
                "available": True,
                "scope": "all",
                "analysis": analysis.to_dict(),
                "scenarios": scenarios,
            })
    except ValueError as e:
        logger.info("Execution cost analysis unavailable: %s", e)
        response = jsonify({
            "available": False,
            "error": str(e),
            "analysis": None,
            "scenarios": [],
        })
        status = 400 if getattr(e, "code", None) == "candidate_target_mismatch" else 200
        return response, status
    except Exception as e:
        logger.exception("Failed to run execution cost analysis")
        return jsonify({"available": False, "error": str(e)}), 500


@app.route("/api/execution-cost-analysis/candidates")
def api_execution_cost_analysis_candidates():
    """Batch candidate-level execution cost analysis for a given Combination Research run."""
    run_id = request.args.get("run_id")
    if not run_id:
        return jsonify({"error": "run_id parameter is required"}), 400

    try:
        target_r_arg = request.args.get("target_r")
        target_r = float(target_r_arg) if target_r_arg not in (None, "") else None
        if target_r is not None and (target_r <= 0 or math.isnan(target_r) or math.isinf(target_r)):
            return jsonify({"error": "target_r must be a positive finite number"}), 400
        risk_budget_usd = float(request.args.get("risk_budget_usd", 300.0))
        if risk_budget_usd <= 0 or math.isnan(risk_budget_usd) or math.isinf(risk_budget_usd):
            return jsonify({"error": "risk_budget_usd must be a positive finite number"}), 400
    except (ValueError, TypeError) as e:
        return jsonify({"error": f"Invalid parameter: {e}"}), 400

    fee_profile = request.args.get("fee_profile", "prop_firm_standard")
    period_scope = request.args.get("period_scope", "all")
    candidate_view = request.args.get("candidate_view", "pareto")

    candidate_ids_raw = request.args.get("candidate_ids")
    candidate_ids = [cid.strip() for cid in candidate_ids_raw.split(",") if cid.strip()] if candidate_ids_raw else None

    con = get_db()
    try:
        from src.replay.execution_analysis import compare_candidate_set

        rows = compare_candidate_set(
            con,
            run_id=run_id,
            candidate_ids=candidate_ids,
            target_r=target_r,
            risk_budget_usd=risk_budget_usd,
            fee_profile=fee_profile,
            period_scope=period_scope,
            candidate_view=candidate_view,
        )
        return jsonify({
            "run_id": run_id,
            "period_scope": period_scope,
            "candidate_view": candidate_view,
            "count": len(rows),
            "candidates": rows,
        })
    except ValueError as e:
        logger.info("Batch candidate execution analysis unavailable: %s", e)
        return jsonify({"error": str(e), "candidates": []}), 400
    except Exception as e:
        logger.exception("Failed to run batch candidate execution analysis")
        return jsonify({"error": str(e)}), 500



# ---------------------------------------------------------------------------
# Setup Architecture V2
# ---------------------------------------------------------------------------


@app.route('/api/research/features')
@app.route('/api/features')
def api_feature_catalog():
    """Versioned, machine-readable metadata for every setup-eligible feature."""
    from src.research.feature_catalog import CATALOG_VERSION, list_feature_definitions, validate_catalog

    validate_catalog()
    return jsonify({"catalog_version": CATALOG_VERSION, "features": list_feature_definitions()})


def _v2_definition_or_404(setup_definition_id: str):
    from src.research.setup_definitions import current_setup_definition, load_setup_definition

    con = get_db()
    # A read: the version-controlled current setup is resolvable from code, so nothing is created or inserted here.
    current = current_setup_definition()
    definition = current if setup_definition_id == current.id else load_setup_definition(con, setup_definition_id)
    if definition is None:
        return con, None
    return con, definition


@app.route('/api/strategies/setups', methods=['GET', 'POST'])
def api_strategy_setups():
    from src.research.setup_definitions import SetupDefinition, list_setup_definitions, save_setup_definition

    con = get_db()
    if request.method == 'GET':
        definitions = list_setup_definitions(con)
        if request.args.get('include_match_counts', '').lower() in ('1', 'true', 'yes'):
            # Raw setup matches: the population before any trading policy, risk or account rule, and the dates they span.
            from src.research.setup_definitions import current_setup_definition, load_setup_definition, matching_summary

            current = current_setup_definition()
            for item in definitions:
                definition = current if item['id'] == current.id else load_setup_definition(con, item['id'])
                try:
                    summary = matching_summary(con, definition)
                    item['match_count'] = summary['count']
                    item['date_coverage'] = {"first_session": summary['first_session'], "last_session": summary['last_session']}
                except Exception:
                    logger.exception('Failed to count matches for SetupDefinition %s', item['id'])
                    item['match_count'] = None
                    item['date_coverage'] = None
        return jsonify({"definitions": definitions})
    data = request.get_json(silent=True) or {}
    provenance: dict[str, Any] = {"kind": "manual"}
    clone_of = str(data.get('clone_of') or '').strip()
    if clone_of:
        # A saved clone records what it was cloned from; the source itself is never touched.
        _, source = _v2_definition_or_404(clone_of)
        if source is None:
            return jsonify({"error": f"SetupDefinition '{clone_of}' not found"}), 404
        provenance = {"kind": "clone", "source_setup_definition_id": source.id}
    try:
        definition = SetupDefinition.build(
            name=str(data.get('name', '')),
            description=str(data.get('description', '')),
            predicates=data.get('predicates', []),
            opportunity_universe=str(data.get('opportunity_universe') or 'canonical_setups_v1'),
            provenance=provenance,
        )
        saved = save_setup_definition(con, definition)
    except (TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(saved.to_dict()), 201


@app.route('/api/strategies/setups/<setup_definition_id>')
def api_strategy_setup_detail(setup_definition_id: str):
    con, definition = _v2_definition_or_404(setup_definition_id)
    if definition is None:
        return jsonify({"error": f"SetupDefinition '{setup_definition_id}' not found"}), 404
    from src.research.setup_definitions import matching_summary

    try:
        summary = matching_summary(con, definition)
    except Exception as exc:
        logger.exception('Failed to resolve SetupDefinition %s', setup_definition_id)
        return jsonify({"error": str(exc)}), 500
    payload = definition.to_dict()
    payload['match_summary'] = summary
    return jsonify(payload)


@app.route('/api/strategies/setups/<setup_definition_id>/matches')
def api_strategy_setup_matches(setup_definition_id: str):
    con, definition = _v2_definition_or_404(setup_definition_id)
    if definition is None:
        return jsonify({"error": f"SetupDefinition '{setup_definition_id}' not found"}), 404
    from src.research.setup_definitions import matching_opportunity_page

    try:
        return jsonify(matching_opportunity_page(
            con, definition, limit=request.args.get('limit', 100), offset=request.args.get('offset', 0),
        ))
    except (TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400


@app.route('/api/strategies/setups/<setup_definition_id>/clone', methods=['POST'])
def api_strategy_setup_clone(setup_definition_id: str):
    _, source = _v2_definition_or_404(setup_definition_id)
    if source is None:
        return jsonify({"error": f"SetupDefinition '{setup_definition_id}' not found"}), 404
    from src.research.setup_definitions import SetupDefinition

    data = request.get_json(silent=True) or {}
    try:
        draft = SetupDefinition.build(
            name=str(data.get('name', f'Copy of {source.name}')),
            description=str(data.get('description', source.description)),
            predicates=data.get('predicates') if data.get('predicates') is not None else source.predicates,
            opportunity_universe=source.opportunity_universe,
            provenance={"kind": "clone", "source_setup_definition_id": source.id},
        )
    except (TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    # A clone is a draft. Saving it is explicit and semantic duplicates resolve
    # to the same deterministic ID rather than mutating the source definition.
    return jsonify({"draft": draft.to_dict(), "save_url": url_for('api_strategy_setups')})


@app.route('/api/strategies/setups/<setup_definition_id>/parity')
def api_strategy_setup_parity(setup_definition_id: str):
    con, definition = _v2_definition_or_404(setup_definition_id)
    if definition is None:
        return jsonify({"error": f"SetupDefinition '{setup_definition_id}' not found"}), 404
    from src.research.setup_definitions import current_setup_definition, parity_report

    if definition.id != current_setup_definition().id:
        return jsonify({"error": "Parity report is defined only for the baseline setup"}), 400
    return jsonify(parity_report(con))


@app.route('/api/strategies/setups/<setup_definition_id>/simulation-handoff')
def api_strategy_setup_simulation_handoff(setup_definition_id: str):
    """Where to go from a saved setup.

    Every saved setup -- hand built, cloned or promoted from a candidate -- simulates through the same
    generic page and ``POST /api/simulations``.  A promoted candidate additionally keeps a link back to the
    frozen Candidate Workspace it came from; that is provenance, not a second simulator.
    """
    _, definition = _v2_definition_or_404(setup_definition_id)
    if definition is None:
        return jsonify({"error": f"SetupDefinition '{setup_definition_id}' not found"}), 404
    provenance = definition.provenance
    result = {
        "setup_definition_id": definition.id,
        "simulate_url": simulate_url(definition.id),
        "simulations_api": url_for('api_simulations'),
        "fixed_r_explorer_url": url_for('explorer_page'),
        "matches_url": url_for('api_strategy_setup_matches', setup_definition_id=definition.id),
        "source_candidate": None,
        "notice": "Fixed-R outcomes are existing stored outcomes for legacy canonical opportunities; no replay is triggered.",
    }
    if provenance.get('kind') == 'promoted_candidate':
        run_id, candidate_id = provenance['source_run_id'], provenance['source_candidate_id']
        result['source_candidate'] = {
            "run_id": run_id, "candidate_id": candidate_id,
            "workspace_url": url_for('research_candidate_tab_page', run_id=run_id, candidate_id=candidate_id, tab='summary'),
        }
    return jsonify(result)


# ---------------------------------------------------------------------------
# Risk policies and setup-driven simulation
# ---------------------------------------------------------------------------


@app.route('/api/risk-policies', methods=['GET', 'POST'])
def api_risk_policies():
    """Built-in and user-saved risk policy presets.  Saved policies are immutable and keyed by semantics."""
    from src.research.risk_policies import (
        DEFAULT_PROP_RISK_POLICY_ID, DEFAULT_STRATEGY_RISK_POLICY_ID, RISK_POLICY_TYPES,
        RiskPolicyDefinition, RiskPolicyError, list_risk_policies, load_risk_policy, save_risk_policy,
    )

    con = get_db()
    if request.method == 'GET':
        return jsonify({
            "policies": [policy.to_dict() for policy in list_risk_policies(con)],
            "types": [
                {"id": key, "label": spec['label'], "description": spec['description'],
                 "needs_account": spec['needs_account'], "parameters": list(spec['parameters'])}
                for key, spec in RISK_POLICY_TYPES.items()
            ],
            "defaults": {"strategy": DEFAULT_STRATEGY_RISK_POLICY_ID, "prop": DEFAULT_PROP_RISK_POLICY_ID},
        })
    data = request.get_json(silent=True) or {}
    try:
        parameters = data.get('parameters')
        if parameters is None:
            parameters = {k: v for k, v in data.items() if k not in ('name', 'type', 'provenance')}
        provenance = data.get('provenance')
        definition = RiskPolicyDefinition.build(
            name=str(data.get('name', '')), type=str(data.get('type', '')), parameters=parameters,
            provenance=provenance if isinstance(provenance, dict) and provenance.get('kind') == 'clone' else {"kind": "manual"},
        )
        existed = load_risk_policy(con, definition.id) is not None
        saved = save_risk_policy(con, definition)
    except (RiskPolicyError, TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({**saved.to_dict(), "already_saved": existed}), (200 if existed else 201)


@app.route('/api/risk-policies/<policy_id>')
def api_risk_policy_detail(policy_id: str):
    from src.research.risk_policies import load_risk_policy

    policy = load_risk_policy(get_db(), policy_id)
    if policy is None:
        return jsonify({"error": f"Risk policy '{policy_id}' not found"}), 404
    return jsonify(policy.to_dict())


@app.route('/api/risk-policies/<policy_id>/clone', methods=['POST'])
def api_risk_policy_clone(policy_id: str):
    """An editable draft derived from a saved policy.  Saving is a separate, explicit POST of a new definition."""
    from src.research.risk_policies import RiskPolicyError, clone_risk_policy, load_risk_policy

    source = load_risk_policy(get_db(), policy_id)
    if source is None:
        return jsonify({"error": f"Risk policy '{policy_id}' not found"}), 404
    data = request.get_json(silent=True) or {}
    try:
        draft = clone_risk_policy(
            source, name=str(data.get('name') or f'Copy of {source.name}'), parameters=data.get('parameters'),
        )
    except (RiskPolicyError, TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({"draft": draft.to_dict(), "source_id": source.id, "save_url": url_for('api_risk_policies')})


def _simulation_exit_options() -> dict[str, Any]:
    """The exit-management vocabulary Simulate offers, straight from the shared registry (the one Automation uses)."""
    from src.replay.exit_management import (
        MANAGED_EXIT_VERSION, STRATEGY_DESCRIPTIONS, STRATEGY_LABELS, STRATEGY_ORDER, TRAIL_MODE_LABELS, TRAIL_MODES,
    )

    fields = {
        "break_even": ["be_arm"], "r_trail": ["trail_arm", "trail_dist"], "prev_bar_trail": ["trail_arm"],
        "be_then_trail": ["be_arm", "trail_arm", "trail_mode", "trail_dist"], "profit_lock": ["lock_arm", "lock_r"],
    }
    return {
        "strategies": [
            {"id": key, "label": STRATEGY_LABELS[key], "description": STRATEGY_DESCRIPTIONS[key], "fields": fields.get(key, [])}
            for key in STRATEGY_ORDER
        ],
        "trail_modes": [{"id": mode, "label": TRAIL_MODE_LABELS[mode]} for mode in TRAIL_MODES],
        "managed_exit_version": MANAGED_EXIT_VERSION,
        "prop_hint": "To simulate break-even, a trailing stop or a profit lock in Prop Evaluation, use Exit management.",
        "help": (
            "Break-even, trailing stops and profit locks are replayed on complete one-minute bars: a stop updated from a "
            "completed bar takes effect on the next bar, stops only ratchet, and nothing is inferred inside a candle. "
            "Available in Prop Evaluation; the hard target stays."
        ),
    }


@app.route('/api/simulations/options')
def api_simulation_options():
    """Everything the simulate page offers, taken from the repo's own registries (no copies)."""
    from src.replay.fees import SUPPORTED_FEE_PROFILES
    from src.replay.slippage import CANONICAL_SLIPPAGE_PROFILES, SLIPPAGE_PROFILE_LABELS
    from src.research.path_simulator import EVALUATION_WINDOW_DAYS
    from src.research.prop_rulebooks import list_prop_rulebooks
    from src.research.prop_simulator import PROP_UNSUPPORTED_LENS_NOTICE, TRAILING_MODES, UNSUPPORTED_TRAILING_MODES
    from src.research.risk_policies import (
        DEFAULT_PROP_RISK_POLICY_ID, DEFAULT_STRATEGY_RISK_POLICY_ID, list_risk_policies,
    )
    from src.research.simulation_request import (
        BREAK_EVEN_OPTIONS, DEFAULT_TARGET_R, SIMULATION_ENGINE_VERSION, SIMULATION_MODES,
    )

    con = get_db()
    targets = [
        {"target_r": float(row[0]), "execution_model_version": row[1], "resolution": row[2], "setups": int(row[3])}
        for row in con.execute(
            "SELECT target_r, execution_model_version, resolution, count(*) FROM fixed_r_results "
            "GROUP BY 1, 2, 3 ORDER BY 1, 2, 3"
        ).fetchall()
    ]
    default_target = next(
        (t["target_r"] for t in targets if abs(t["target_r"] - DEFAULT_TARGET_R) < 1e-9),
        targets[0]["target_r"] if targets else DEFAULT_TARGET_R,
    )
    return jsonify({
        "engine_version": SIMULATION_ENGINE_VERSION,
        "window_days": EVALUATION_WINDOW_DAYS,
        "modes": [{"id": key, "label": label} for key, label in SIMULATION_MODES.items()],
        "replay_targets": targets,
        "default_target_r": default_target,
        "break_even_options": list(BREAK_EVEN_OPTIONS),
        "fee_profiles": [
            {"name": p.name, "description": p.description, "is_provisional": p.is_provisional}
            for p in SUPPORTED_FEE_PROFILES.values()
        ],
        "penalty_profiles": [
            {"name": p.name, "label": SLIPPAGE_PROFILE_LABELS[p.name], "description": p.description}
            for p in CANONICAL_SLIPPAGE_PROFILES.values()
        ],
        "risk_policies": [policy.to_dict() for policy in list_risk_policies(con)],
        "default_risk_policy": {"strategy": DEFAULT_STRATEGY_RISK_POLICY_ID, "prop": DEFAULT_PROP_RISK_POLICY_ID},
        "rulebooks": [definition.to_dict() for definition in list_prop_rulebooks(con)],
        "trailing_modes": [{"id": key, "label": label} for key, label in TRAILING_MODES.items()],
        "unsupported_trailing_modes": dict(UNSUPPORTED_TRAILING_MODES),
        "start_options": ["all", 250, 100, 50],
        "defaults": {
            "mode": "strategy", "starts_mode": "all", "period": "full",
            "trading_policy": {"one_trade_per_session": False},
            "execution_policy": {"direction": "original", "break_even_trigger_r": None,
                                 "fee_profile": "prop_firm_standard", "penalty_profile": "moderate"},
        },
        "exit_management": _simulation_exit_options(),
        "notices": {
            "prop_lens": PROP_UNSUPPORTED_LENS_NOTICE,
            "rulebook": "Local research presets, not official provider rulebooks.",
            "universe": "Setups are matched within the canonical setup universe (canonical_setups_v1) only.",
        },
    })


@app.route('/api/simulations', methods=['POST'])
def api_simulations():
    """Run one simulation of one saved setup under one manually chosen configuration.

    Unspecified ``starts_mode`` means ALL eligible 30-day start paths.  User-invalid configuration is a 4xx
    with a message; a 500 is reserved for genuine faults.
    """
    from src.research.simulation_request import (
        NoEligibleStartsError, ReplayCoverageError, SimulationRequestError, parse_simulation_request,
    )
    from src.research.setup_simulation import SetupNotFoundError, simulate_setup

    con = get_db()
    try:
        simulation = parse_simulation_request(request.get_json(silent=True), con)
        return jsonify(simulate_setup(con, simulation))
    except SetupNotFoundError as exc:
        return jsonify({"error": str(exc.args[0]), "code": "setup_not_found"}), 404
    except ReplayCoverageError as exc:
        return jsonify({"error": str(exc), "code": "replay_coverage_missing", "replay_coverage": exc.coverage}), 409
    except NoEligibleStartsError as exc:
        return jsonify({"error": str(exc), "code": "no_eligible_starts"}), 422
    except (SimulationRequestError, ValueError) as exc:
        return jsonify({"error": str(exc), "code": "invalid_request"}), 400
    except Exception as exc:
        logger.exception("Failed to simulate setup")
        return jsonify({"error": str(exc), "code": "simulation_failed"}), 500


# ---------------------------------------------------------------------------
# Combination Research (src/research/combination_search.py)
# ---------------------------------------------------------------------------

RESEARCH_DATASET_ID = "canonical_setups"
RESEARCH_DATASET_LABEL = "Canonical Setup Dataset"


def _exact_period_filters(run: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Explorer filters for the run's persisted period bounds.

    Unlike ``period_filters`` (open-ended splits used by the classic Load button), these
    also apply the stored discovery start and confirmation end, the same bounds that the
    candidate execution and start-path analyses use.
    """
    def bounded(start: Any, end: Any) -> list[dict[str, Any]]:
        if start and end:
            return [{"field": "session_date", "operator": "between", "value": [str(start), str(end)]}]
        if end:
            return [{"field": "session_date", "operator": "<=", "value": str(end)}]
        if start:
            return [{"field": "session_date", "operator": ">=", "value": str(start)}]
        return []

    return {
        "all": [],
        "discovery": bounded(run.get("discovery_start"), run["discovery_end"]),
        "confirmation": bounded(run["confirmation_start"], run.get("confirmation_end")),
    }



def _combination_config(data: dict[str, Any]):
    from src.research import combination_config as defaults
    from src.research.combination_matrix import CombinationSearchError
    from src.research.combination_search import SearchConfig

    dataset_id = str(data.get("dataset_id", RESEARCH_DATASET_ID)).strip()
    if dataset_id != RESEARCH_DATASET_ID:
        raise CombinationSearchError(f"Unsupported research dataset '{dataset_id}'")

    return SearchConfig(
        target_r=data.get("target_r", 2.0),
        execution_model_version=str(data.get("execution_model_version", "v1")),
        resolution=str(data.get("resolution", "1m")),
        discovery_end=data.get("discovery_end") or defaults.DEFAULT_DISCOVERY_END,
        max_depth=data.get("max_depth", defaults.DEFAULT_MAX_DEPTH),
        min_total=data.get("min_total", defaults.DEFAULT_MIN_TOTAL),
        min_decided=data.get("min_decided", defaults.DEFAULT_MIN_DECIDED),
        min_retained_pct=data.get("min_retained_pct", defaults.DEFAULT_MIN_RETAINED_PCT),
        top_k=data.get("top_k", defaults.DEFAULT_TOP_K),
        backend=str(data.get("backend", "auto")),
    )


@app.route("/api/research/combinations")
def api_combination_overview():
    """Stored combination-search runs, searchable fixed-R targets and the default settings."""
    from src.research import combination_config as defaults
    from src.research import combination_store as store
    from src.research.combination_runner import run_manager

    con = get_db()
    targets = con.execute(
        "SELECT target_r, count(*) FROM fixed_r_results "
        "WHERE execution_model_version = 'v1' AND resolution = '1m' GROUP BY 1 ORDER BY 1"
    ).fetchall()
    runs = store.list_runs(con)
    for run in runs:
        run["dataset_id"] = RESEARCH_DATASET_ID
        run["dataset_label"] = RESEARCH_DATASET_LABEL
    return jsonify({
        "dataset": {"id": RESEARCH_DATASET_ID, "label": RESEARCH_DATASET_LABEL},
        "datasets": [{"id": RESEARCH_DATASET_ID, "label": RESEARCH_DATASET_LABEL}],
        "runs": runs,
        "available_targets": [{"target_r": float(t), "setups": int(n)} for t, n in targets],
        "active_status": run_manager.get_status(),
        "defaults": {
            "discovery_end": defaults.DEFAULT_DISCOVERY_END,
            "max_depth": defaults.DEFAULT_MAX_DEPTH,
            "max_supported_depth": defaults.MAX_SUPPORTED_DEPTH,
            "min_total": defaults.DEFAULT_MIN_TOTAL,
            "min_decided": defaults.DEFAULT_MIN_DECIDED,
            "min_retained_pct": defaults.DEFAULT_MIN_RETAINED_PCT,
            "top_k": defaults.DEFAULT_TOP_K,
            "backend": "auto",
        },
    })


@app.route("/api/research/combinations/estimate", methods=["POST"])
def api_combination_estimate():
    """Plan a search (split, predicates, search-space size) without evaluating or storing it."""
    from src.research.combination_matrix import CombinationSearchError
    from src.research.combination_search import plan_search

    con = get_db()
    try:
        plan = plan_search(con, _combination_config(request.get_json(silent=True) or {}))
    except CombinationSearchError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        logger.exception("Failed to plan combination search")
        return jsonify({"error": str(e)}), 500
    report = plan.report()
    report["dataset"] = {"id": RESEARCH_DATASET_ID, "label": RESEARCH_DATASET_LABEL}
    return jsonify(report)


@app.route("/api/research/combinations/run", methods=["POST"])
def api_combination_run():
    """Trigger an isolated, manual combination search in the background.

    Returns 409 if a run is already in progress.
    """
    from src.research import combination_store as store
    from src.research.combination_matrix import CombinationSearchError
    from src.research.combination_runner import run_manager
    from src.research.combination_search import compute_run_id, plan_search

    data = request.get_json(silent=True) or {}
    force = bool(data.get("force", False))

    con = get_db()
    try:
        cfg = _combination_config(data).validated()
    except CombinationSearchError as e:
        return jsonify({"error": str(e)}), 400

    try:
        plan = plan_search(con, cfg)
    except CombinationSearchError as e:
        return jsonify({"error": str(e)}), 400

    # Quick check if identical run exists and force=False
    if not force:
        try:
            run_id = compute_run_id(plan)
            if store.run_exists(con, run_id):
                run = store.get_run(con, run_id)
                return jsonify({**run, "already_existed": True, "status": "COMPLETE"})
        except Exception:
            pass

    # Synchronous path for tests, in-memory databases, or explicit sync requests
    db_file = ""
    try:
        rows = con.execute("PRAGMA database_list").fetchall()
        if rows and rows[0][2]:
            db_file = rows[0][2]
    except Exception:
        db_file = ""

    if app.config.get("TESTING") or request.args.get("sync") == "1" or not db_file:
        from src.research.combination_search import run_search
        try:
            result = run_search(con, cfg, persist=True, force=force, plan=plan)
            clean_result = {k: v for k, v in result.items() if k not in ("results", "discovery")}
            return jsonify(clean_result)
        except CombinationSearchError as e:
            return jsonify({"error": str(e)}), 400
        except Exception as e:
            logger.exception("Synchronous combination search failed")
            return jsonify({"error": str(e)}), 500

    try:
        state = run_manager.start_run(cfg, db_path=Path(db_file), force=force)
        return jsonify(state)
    except CombinationSearchError as e:
        if "already active" in str(e).lower():
            return jsonify({"error": str(e), "active_status": run_manager.get_status()}), 409
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        logger.exception("Failed to launch combination search")
        return jsonify({"error": str(e)}), 500


@app.route("/api/research/combinations/status")
def api_combination_status():
    """Current background execution state of the combination runner."""
    return jsonify(job_status("research"))


@app.route("/api/research/combinations/cancel", methods=["POST"])
def api_combination_cancel():
    """Cancel an active combination search."""
    from src.research.combination_runner import run_manager
    return jsonify(run_manager.cancel_run())


# ---------------------------------------------------------------------------
# Research V2: immutable SetupDefinition × RiskPolicy × Direction searches
# ---------------------------------------------------------------------------


def _research_v2_force(value: Any) -> bool:
    """Parse the one UI-only V2 control that is deliberately outside its frozen config."""
    return value is True or (isinstance(value, str) and value.strip().lower() in {"1", "true", "yes", "on"})


def _research_v2_simulator_url(run: dict[str, Any], row: dict[str, Any], period: str) -> str:
    """A URL that populates the Simulate page with a frozen Research result.

    It deliberately uses the simulator's existing compact query schema rather than creating a second chart or
    account-path implementation.  Every frozen value travels in the URL (setup, risk policy, direction, rulebook,
    target, fees, penalty, DLL, one trade per session, period, starts), so a later edit of a saved rulebook or a
    preset can never change what the hand-off means.  The saved setup is a prerequisite because the simulator
    works from immutable SetupDefinitions; callers expose this URL only after the explicit Save Setup action.
    """
    config = run["config"]
    periods = config["periods"]
    if period == "discovery":
        start, end = periods.get("discovery_start") or "", periods["discovery_end"]
    elif period == "confirmation":
        start, end = periods["confirmation_start"], periods.get("confirmation_end") or ""
    else:
        raise ValueError("period must be discovery or confirmation")
    policy = row["risk_policy"]
    rulebook = config["rulebook"]
    template = _rulebook_template(rulebook)
    params: dict[str, Any] = {
        "from_run": run["run_id"],
        "from_result": row["result_id"],
        "mode": "prop",
        "one_trade": "1" if config["trading_policy"]["one_trade_per_session"] else None,
        "direction": row["direction"],
        "fee_profile": config["fee_profile"],
        "penalty_profile": config["penalty_profile"],
        "target_r": config["target_r"],
        "risk_policy": "draft",
        "risk_type": policy["type"],
        "risk_usd": policy["parameters"].get("risk_usd"),
        "divisor": policy["parameters"].get("divisor"),
        "floor": policy["parameters"].get("floor_usd"),
        "rulebook": template or "custom",
        "balance": rulebook["starting_balance_usd"],
        "target": rulebook["profit_target_usd"],
        "max_loss": rulebook["max_loss_usd"],
        "trailing": rulebook["trailing_mode"],
        "trail_lock": rulebook.get("trailing_lock_threshold_usd") if rulebook.get("trailing_lock_threshold_usd") is not None else "none",
        "dll": rulebook.get("daily_loss_limit_usd") if rulebook.get("daily_loss_limit_usd") is not None else "off",
        "min_days": rulebook.get("minimum_trading_days", 0),
        "period": f"{start}..{end}",
        "starts": "all",
    }
    return simulate_url(row["setup_definition_id"], {key: value for key, value in params.items() if value is not None})


def _rulebook_template(rulebook: dict[str, Any]) -> str | None:
    """The built-in template key whose values equal a frozen rulebook, else ``None`` (the hand-off then says custom)."""
    from src.research.prop_rulebooks import RULE_FIELDS, builtin_by_id, rulebook_definition_id

    template = builtin_by_id().get(rulebook_definition_id({field: rulebook.get(field) for field in RULE_FIELDS}))
    return template.template_key if template else None


def _automation_simulator_url(run: dict[str, Any], row: dict[str, Any], period: str = "discovery") -> str:
    """A URL that populates the Simulate page with one frozen Automation deployment (it never auto-runs).

    Everything the result froze travels in the query: the fixed Research candidate (setup, risk policy, direction), the
    deployment (target R, exit management and its parameters, DLL, one trade per session, minimum trading days), the full
    rulebook, fee / penalty, period and ALL start paths.  Simulate reads exit management through the same shared model
    Automation used, so the page shows exactly the policy that produced the result.
    """
    config = run.get("config") or {}
    periods = config.get("periods") or {}
    if isinstance(periods, dict) and "discovery_end" in periods:
        if period == "discovery":
            start, end = periods.get("discovery_start") or "", periods.get("discovery_end") or ""
        elif period == "confirmation":
            start, end = periods.get("confirmation_start") or "", periods.get("confirmation_end") or ""
        else:
            raise ValueError("period must be discovery or confirmation")
    elif isinstance(periods, dict) and ("discovery" in periods or "confirmation" in periods):
        disc = periods.get("discovery") or {}
        conf = periods.get("confirmation") or {}
        if period == "discovery":
            start, end = disc.get("start") or "", disc.get("end") or ""
        elif period == "confirmation":
            start, end = conf.get("start") or "", conf.get("end") or ""
        else:
            raise ValueError("period must be discovery or confirmation")
    else:
        start, end = "", ""

    policy = row.get("risk_policy") or {}
    policy_params = policy.get("parameters") or {}
    rulebook = row.get("frozen_rulebook") or config.get("base_rulebook") or {}
    execution = config.get("execution") or {}
    exit_info = row.get("exit") or {}
    managed = exit_info.get("strategy") not in (None, "", "fixed_target")
    template = _rulebook_template(rulebook)
    dll_val = "off" if row.get("dll_usd") is None else str(row["dll_usd"])
    setup_id = row.get("setup_definition_id") or run.get("setup_definition_id") or config.get("setup_definition_id") or ""

    params: dict[str, Any] = {
        "from_run": run.get("run_id"),
        "from_result": row.get("result_id"),
        "mode": "prop",
        "one_trade": "1" if row.get("one_trade_per_session") else None,
        "direction": row.get("direction"),
        "fee_profile": execution.get("fee_profile", "prop_firm_standard"),
        "penalty_profile": execution.get("slippage_profile") or execution.get("penalty_profile", "moderate"),
        "target_r": row.get("target_r"),
        "exit": exit_info.get("strategy") if managed else None,
        "be_arm": exit_info.get("be_arm_r") if managed else None,
        "trail_arm": exit_info.get("trail_arm_r") if managed else None,
        "trail_mode": exit_info.get("trail_mode") if managed else None,
        "trail_dist": exit_info.get("trail_distance_r") if managed else None,
        "lock_arm": exit_info.get("lock_arm_r") if managed else None,
        "lock_r": exit_info.get("lock_r") if managed else None,
        "risk_policy": "draft",
        "risk_type": policy.get("type"),
        "risk_usd": policy_params.get("risk_usd"),
        "divisor": policy_params.get("divisor"),
        "floor": policy_params.get("floor_usd"),
        "rulebook": template or "custom",
        "balance": rulebook.get("starting_balance_usd") or rulebook.get("starting_balance"),
        "target": rulebook.get("profit_target_usd"),
        "max_loss": rulebook.get("max_loss_usd") or rulebook.get("maximum_loss_usd"),
        "trailing": rulebook.get("trailing_mode"),
        "trail_lock": rulebook.get("trailing_lock_threshold_usd") if rulebook.get("trailing_lock_threshold_usd") is not None else ("none" if rulebook.get("trailing_lock_threshold") is None else rulebook.get("trailing_lock_threshold")),
        "dll": dll_val,
        "min_days": row.get("minimum_trading_days", 0),
        "period": f"{start}..{end}" if (start or end) else None,
        "starts": "all",
    }
    return simulate_url(setup_id, {key: value for key, value in params.items() if value is not None})


def _research_v2_result_payload(con, run: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    """Stored row plus its explicit full setup and safe simulator handoff metadata."""
    from src.research import research_v2_predicates as registry
    from src.research.setup_definitions import load_setup_definition

    definition = registry.build_setup_definition(row["predicate_ids"])
    saved = load_setup_definition(con, definition.id)
    payload = dict(row)
    payload.update({
        "setup_conditions": registry.full_setup_conditions(row["predicate_ids"]),
        "setup_saved": saved is not None,
        "saved_setup_name": saved.name if saved else None,
        "save_setup_url": url_for("api_research_v2_result_save_setup", run_id=run["run_id"], result_id=row["result_id"]),
        "save_risk_policy_url": url_for("api_research_v2_result_save_risk", run_id=run["run_id"], result_id=row["result_id"]),
        "simulator_urls": (
            {period: _research_v2_simulator_url(run, row, period) for period in ("discovery", "confirmation")}
            if saved is not None else {}
        ),
    })
    return payload


def _research_v2_options(con) -> dict[str, Any]:
    """The closed v1 vocabulary and fixed controls—no catalog expansion or data-derived thresholds."""
    from src.replay.fees import SUPPORTED_FEE_PROFILES
    from src.replay.slippage import CANONICAL_SLIPPAGE_PROFILES, SLIPPAGE_PROFILE_LABELS
    from src.research import research_v2_predicates as registry
    from src.research.prop_rulebooks import list_prop_rulebooks
    from src.research.prop_simulator import TRAILING_MODES, UNSUPPORTED_TRAILING_MODES
    from src.research.research_v2_config import DIRECTION_LABELS, ResearchV2Config, RUN_TYPE, RUN_TYPE_LABEL

    defaults = ResearchV2Config().display()
    targets = [
        {"target_r": float(row[0]), "execution_model_version": row[1], "resolution": row[2], "setups": int(row[3])}
        for row in con.execute(
            "SELECT target_r, execution_model_version, resolution, count(*) FROM fixed_r_results GROUP BY 1, 2, 3 ORDER BY 1, 2, 3"
        ).fetchall()
    ]
    return {
        "run_type": RUN_TYPE,
        "run_type_label": RUN_TYPE_LABEL,
        "opportunity_universe": {
            "id": defaults["opportunity_universe"], "label": defaults["opportunity_universe_label"],
            "notice": "Research searches only the canonical setup universe.",
        },
        "registry_version": registry.REGISTRY_VERSION,
        "families": [
            {**family.to_dict(), "predicates": [predicate.to_dict() for predicate in registry.predicates_in_family(family.id)]}
            for family in registry.FAMILIES
        ],
        "max_search_depth": registry.MAX_SEARCH_DEPTH,
        "directions": [{"id": key, "label": label} for key, label in DIRECTION_LABELS.items()],
        "risk_grid": {
            "default": {"fixed": list(defaults["risk_grid"]["fixed_usd"]),
                        "buffer": {"divisors": list(defaults["risk_grid"]["buffer"]["divisors"]),
                                   "floors": list(defaults["risk_grid"]["buffer"]["floors_usd"])}},
            "policy_count": len(ResearchV2Config().policies()),
        },
        "replay_targets": targets,
        "fee_profiles": [{"name": profile.name, "description": profile.description, "is_provisional": profile.is_provisional}
                         for profile in SUPPORTED_FEE_PROFILES.values()],
        "penalty_profiles": [{"name": profile.name, "label": SLIPPAGE_PROFILE_LABELS[profile.name], "description": profile.description}
                             for profile in CANONICAL_SLIPPAGE_PROFILES.values()],
        "rulebooks": [definition.to_dict() for definition in list_prop_rulebooks(con)],
        "trailing_modes": [{"id": key, "label": label} for key, label in TRAILING_MODES.items()],
        "unsupported_trailing_modes": dict(UNSUPPORTED_TRAILING_MODES),
        "defaults": defaults,
        "fixed_settings": ["rulebook", "target_r", "break_even_off", "fee_profile", "penalty_profile", "daily_loss_limit",
                           "one_trade_per_session", "discovery_confirmation_periods", "minimum_support", "screening_starts",
                           "predicate_registry_version", "risk_grid", "simulator_versions"],
        "exclusions": ["No broader opportunity universe", "No ML", "No continuous risk optimizer"],
    }


@app.route("/api/research/v2")
@app.route("/api/research/v2/runs")
def api_research_v2_overview():
    """Research V2 options, immutable saved runs, and the one active V2 job."""
    from src.research import research_v2_store as store
    from src.research.research_v2_runner import run_manager

    con = get_db()
    return jsonify({"options": _research_v2_options(con), "runs": store.list_runs(con), "active_status": job_status("research_v2")})


@app.route("/api/research/v2/estimate", methods=["POST"])
def api_research_v2_estimate():
    """Validate and size a V2 search without simulating accounts or writing tables."""
    from src.research.research_v2_config import ResearchV2ConfigError, parse_config
    from src.research.research_v2_engine import ResearchV2CoverageError, plan_research_v2

    try:
        config = parse_config(request.get_json(silent=True) or {})
        return jsonify(plan_research_v2(get_db(), config).to_dict())
    except ResearchV2CoverageError as exc:
        return jsonify({"error": str(exc), "code": "replay_coverage_missing", "replay_coverage": exc.coverage}), 409
    except (ResearchV2ConfigError, ValueError) as exc:
        return jsonify({"error": str(exc), "code": "invalid_configuration"}), 400
    except Exception as exc:
        logger.exception("Failed to plan Research V2")
        return jsonify({"error": str(exc), "code": "research_v2_plan_failed"}), 500


@app.route("/api/research/v2/run", methods=["POST"])
def api_research_v2_run():
    """Start an isolated V2 job, or run synchronously for tests/in-memory databases."""
    from src.research import research_v2_store as store
    from src.research.research_v2_config import ResearchV2ConfigError, parse_config
    from src.research.research_v2_engine import ResearchV2CoverageError, compute_run_id, plan_research_v2, run_research_v2
    from src.research.research_v2_runner import ResearchV2Busy, run_manager

    data = request.get_json(silent=True) or {}
    force = _research_v2_force(data.get("force"))
    con = get_db()
    try:
        config = parse_config(data)
        plan = plan_research_v2(con, config)
        run_id = compute_run_id(con, config)
    except ResearchV2CoverageError as exc:
        return jsonify({"error": str(exc), "code": "replay_coverage_missing", "replay_coverage": exc.coverage}), 409
    except (ResearchV2ConfigError, ValueError) as exc:
        return jsonify({"error": str(exc), "code": "invalid_configuration"}), 400

    if store.run_exists(con, run_id) and not force:
        run = store.get_run(con, run_id)
        return jsonify({**run, "already_existed": True, "status": "COMPLETE"})

    db_file = _database_file(con)
    if app.config.get("TESTING") or request.args.get("sync") == "1" or not db_file:
        try:
            result = run_research_v2(con, config, run_id=run_id)
            store.save_run(con, result, runtime_seconds=result.metadata["stage_seconds"]["total"], replace=force)
            return jsonify({**store.get_run(con, run_id), "already_existed": False, "status": "COMPLETE", "plan": plan.to_dict()})
        except ResearchV2CoverageError as exc:
            return jsonify({"error": str(exc), "code": "replay_coverage_missing", "replay_coverage": exc.coverage}), 409
        except (ResearchV2ConfigError, ValueError) as exc:
            return jsonify({"error": str(exc), "code": "invalid_configuration"}), 400
        except Exception as exc:
            logger.exception("Synchronous Research V2 run failed")
            return jsonify({"error": str(exc), "code": "research_v2_run_failed"}), 500
    try:
        return jsonify(run_manager.start_run(config, db_path=Path(db_file), force=force, coverage=plan.coverage))
    except ResearchV2Busy as exc:
        return jsonify({"error": str(exc), "active_status": run_manager.get_status()}), 409


@app.route("/api/research/v2/status")
def api_research_v2_status():
    """The Research job, in the same normalized shape as every other background job (and in the shell indicator)."""
    return jsonify(job_status("research_v2"))


@app.route("/api/research/v2/cancel", methods=["POST"])
def api_research_v2_cancel():
    from src.research.research_v2_runner import run_manager
    return jsonify(run_manager.cancel_run())


@app.route("/api/research/v2/runs/<run_id>")
def api_research_v2_run_detail(run_id: str):
    from src.research import research_v2_store as store
    from src.research.research_v2_summary import frozen_run_summary

    run = store.get_run(get_db(), run_id)
    if run is None:
        return jsonify({"error": f"Research run '{run_id}' not found"}), 404
    # The risk space and conditions come from the run's own stored record, never from today's defaults.
    return jsonify({**run, "frozen_summary": frozen_run_summary(run)})


@app.route("/api/research/v2/runs/<run_id>/results")
def api_research_v2_results(run_id: str):
    from src.research import research_v2_store as store

    con = get_db()
    run = store.get_run(con, run_id)
    if run is None:
        return jsonify({"error": f"Research run '{run_id}' not found"}), 404
    try:
        limit, offset = int(request.args.get("limit", 100)), int(request.args.get("offset", 0))
        if offset < 0:
            raise ValueError("offset must be non-negative")
        direction = request.args.get("direction") or None
        if direction not in (None, "original", "reverse"):
            raise ValueError("direction must be original or reverse")
        view = request.args.get("view", "all")
        if view not in {"all", "pareto"}:
            raise ValueError("view must be all or pareto")
        order = request.args.get("order") or None
        if order not in (None, "asc", "desc"):
            raise ValueError("order must be asc or desc")
        raw = store.query_results(
            con, run_id, sort=request.args.get("sort", "pass"), period=request.args.get("period", "discovery"),
            descending={"asc": False, "desc": True}.get(order),
            direction=direction, pareto_only=view == "pareto",
            query=request.args.get("q") or None, risk_policy_id=request.args.get("risk_policy_id") or None,
            min_support=int(request.args["min_support"]) if request.args.get("min_support") else None,
            limit=limit, offset=offset,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc), "code": "invalid_query"}), 400
    raw["rows"] = [_research_v2_result_payload(con, run, row) for row in raw["rows"]]
    raw["notice"] = "Rows are exploratory historical candidates, not proven winners or alpha."
    return jsonify(raw)


@app.route("/api/research/v2/runs/<run_id>/results/<result_id>")
def api_research_v2_result_detail(run_id: str, result_id: str):
    from src.research import research_v2_store as store
    from src.research.research_v2_summary import risk_policy_summary

    con = get_db()
    run = store.get_run(con, run_id)
    if run is None:
        return jsonify({"error": f"Research run '{run_id}' not found"}), 404
    row = store.get_result(con, run_id, result_id)
    if row is None:
        return jsonify({"error": f"Research result '{result_id}' not found in run '{run_id}'"}), 404
    return jsonify({**_research_v2_result_payload(con, run, row), "risk_policy_summary": risk_policy_summary(row["risk_policy"])})


@app.route("/api/research/v2/runs/<run_id>/results/<result_id>/save-setup", methods=["POST"])
def api_research_v2_result_save_setup(run_id: str, result_id: str):
    """Persist the full immutable setup behind a frozen result; Research V2 rows stay unchanged."""
    from src.research import research_v2_predicates as registry
    from src.research import research_v2_store as store
    from src.research.setup_definitions import save_setup_definition

    con = get_db()
    row = store.get_result(con, run_id, result_id)
    run = store.get_run(con, run_id)
    if run is None or row is None:
        return jsonify({"error": "Research run or result not found"}), 404
    data = request.get_json(silent=True) or {}
    try:
        saved = save_setup_definition(con, registry.build_setup_definition(row["predicate_ids"], name=data.get("name") or None))
    except (TypeError, ValueError) as exc:
        return jsonify({"error": str(exc), "code": "invalid_setup"}), 400
    return jsonify({
        "setup_definition": saved.to_dict(),
        "detail_url": url_for("strategy_setup_detail_page", setup_definition_id=saved.id),
        "simulator_urls": {period: _research_v2_simulator_url(run, row, period) for period in ("discovery", "confirmation")},
    }), 201


@app.route("/api/research/v2/runs/<run_id>/results/<result_id>/save-risk-policy", methods=["POST"])
def api_research_v2_result_save_risk(run_id: str, result_id: str):
    """Save the exact finite-grid policy as an immutable reusable policy (never edits the research row)."""
    from src.research import research_v2_store as store
    from src.research.risk_policies import RiskPolicyDefinition, RiskPolicyError, save_risk_policy

    con = get_db()
    row = store.get_result(con, run_id, result_id)
    if row is None or store.get_run(con, run_id) is None:
        return jsonify({"error": "Research run or result not found"}), 404
    data = request.get_json(silent=True) or {}
    risk = row["risk_policy"]
    try:
        definition = RiskPolicyDefinition.build(
            name=data.get("name") or risk["label"], type=risk["type"], parameters=risk["parameters"],
            provenance={"kind": "research_v2_result", "run_id": run_id, "result_id": result_id},
        )
        saved = save_risk_policy(con, definition)
    except (RiskPolicyError, TypeError, ValueError) as exc:
        return jsonify({"error": str(exc), "code": "invalid_risk_policy"}), 400
    return jsonify({"risk_policy": saved.to_dict()}), 201


# ---------------------------------------------------------------------------
# Automation Workflow API
# ---------------------------------------------------------------------------
#
# Research finds candidates (Setup + Risk Policy + Direction).  Automation takes FIXED candidates and tests how to deploy them
# (target R, exit management, DLL, one trade per session, minimum trading days).  The candidate source is resolved on the
# server and the exact candidates are frozen with the run; the client never supplies a candidate list to trust.


def _automation_config(con, data: dict[str, Any]):
    """Resolve the candidate source (freezing the exact candidates), then validate the whole request into a config.

    The same function the Research -> Automation pipeline uses: one place resolves a candidate source and applies the period policy.
    """
    from src.automation.request import build_automation_config

    return build_automation_config(con, data)


def _automation_error(exc: Exception):
    """(JSON response, status) for a user-facing Automation error."""
    from src.automation.config import AutomationConfigError
    from src.automation.coverage import AutomationCoverageError
    from src.replay.managed_trades import ManagedReplayUnavailable
    from src.research.setup_matches import SetupNotFoundError

    if isinstance(exc, AutomationCoverageError):
        return jsonify({"error": str(exc), "code": "replay_coverage_missing", "coverage": exc.coverage}), 409
    if isinstance(exc, AutomationConfigError):
        return jsonify({"error": str(exc), "code": getattr(exc, "code", "invalid_configuration")}), 400
    if isinstance(exc, SetupNotFoundError):
        return jsonify({"error": str(exc.args[0]), "code": "setup_not_found"}), 404
    if isinstance(exc, ManagedReplayUnavailable):
        # The requested managed replay cannot be generated (bars or resolution unavailable): explicit, never a fallback.
        return jsonify({"error": str(exc), "code": "replay_coverage_missing"}), 409
    # Any other ValueError is an invalid request: a JSON error, never an HTML 500 from re-raising inside a handler.
    return jsonify({"error": str(exc), "code": "invalid_request"}), 400


_AUTOMATION_FILTER_PARAMS = {
    "candidate": ("candidate_key", str), "setup": ("setup_definition_id", str), "direction": ("direction", str),
    "risk_type": ("risk_type", str), "risk_policy_id": ("risk_policy_id", str), "exit_strategy": ("exit_strategy", str),
    "target_r": ("target_r", float), "be_arm_r": ("be_arm_r", float), "trail_arm_r": ("trail_arm_r", float),
    "trail_mode": ("trail_mode", str), "trail_distance_r": ("trail_distance_r", float), "lock_arm_r": ("lock_arm_r", float),
    "lock_r": ("lock_r", float), "dll": ("dll", str), "one_trade_per_session": ("one_trade_per_session", str),
    "minimum_trading_days": ("minimum_trading_days", int), "min_discovery_pass": ("min_discovery_pass", float),
    "min_confirmation_pass": ("min_confirmation_pass", float), "q": ("q", str),
    # Provenance: a result matches ANY of the Research runs / results its candidate came from.
    "source_run": ("source_run", str), "source_result": ("source_result", str),
}


def _automation_filters(args) -> dict[str, Any]:
    """Server-side filters from the query string (invalid numbers are a 400 for the caller, never ignored)."""
    filters: dict[str, Any] = {}
    for name, (key, kind) in _AUTOMATION_FILTER_PARAMS.items():
        raw = args.get(name)
        if raw in (None, ""):
            continue
        try:
            filters[key] = kind(raw)
        except ValueError as exc:
            raise ValueError(f"'{name}' must be a valid {kind.__name__}, got {raw!r}") from exc
    return filters


@app.route("/api/automation/options")
def api_automation_options():
    """What the planner offers: manual-candidate choices, strategies and their suggested values, fixed execution choices."""
    from src.automation import config as auto
    from src.automation.candidates import DIRECTION_LABELS
    from src.replay.exit_management import (
        MANAGED_EXIT_VERSION, STRATEGY_DESCRIPTIONS, STRATEGY_LABELS, STRATEGY_ORDER, TRAIL_MODE_LABELS, TRAIL_MODES,
    )
    from src.replay.fees import SUPPORTED_FEE_PROFILES
    from src.replay.slippage import CANONICAL_SLIPPAGE_PROFILES, SLIPPAGE_PROFILE_LABELS
    from src.research.prop_rulebooks import list_prop_rulebooks
    from src.research.prop_simulator import TRAILING_MODES
    from src.research.risk_policies import list_risk_policies
    from src.research.setup_definitions import (
        current_setup_definition, list_setup_definitions, load_setup_definition, matching_summary,
    )
    from src.automation import store as automation_store

    con = get_db()
    current = current_setup_definition()
    setups = []
    for item in list_setup_definitions(con):
        entry: dict[str, Any] = {
            "id": item["id"],
            "name": item["name"],
            "description": item.get("description") or "",
            "conditions": [
                f"{p['feature']['label']} {p['operator']} {p['value']}" for p in item.get("predicates") or []
            ],
            "matches_count": None,
            "date_range": None,
        }
        try:
            definition = current if item["id"] == current.id else load_setup_definition(con, item["id"])
            summary = matching_summary(con, definition)
            entry["matches_count"] = summary["count"]
            if summary["first_session"] and summary["last_session"]:
                entry["date_range"] = f"{summary['first_session']} → {summary['last_session']}"
        except Exception:
            logger.exception("Failed to count matches for SetupDefinition %s", item["id"])
        setups.append(entry)
    params = {
        "break_even": [("be_arm_rs", "Break-even arm (R)", auto.DEFAULT_BE_ARM_RS)],
        "r_trail": [("trail_arm_rs", "Trail arm (R)", auto.DEFAULT_TRAIL_ARM_RS),
                    ("trail_distance_rs", "Trail distance (R)", auto.DEFAULT_TRAIL_DISTANCE_RS)],
        "prev_bar_trail": [("trail_arm_rs", "Trail arm (R)", auto.DEFAULT_TRAIL_ARM_RS)],
        "be_then_trail": [("be_arm_rs", "Break-even arm (R)", auto.DEFAULT_BE_ARM_RS),
                          ("trail_arm_rs", "Trail arm (R)", auto.DEFAULT_TRAIL_ARM_RS),
                          ("trail_distance_rs", "Trail distance (R)", auto.DEFAULT_TRAIL_DISTANCE_RS)],
        "profit_lock": [("lock_arm_rs", "Lock arm (R)", auto.DEFAULT_LOCK_ARM_RS),
                        ("lock_rs", "Locked profit (R)", auto.DEFAULT_LOCK_RS)],
    }
    return jsonify({
        "product": auto.PRODUCT_SUMMARY,
        "setups": setups,
        "risk_policies": [policy.to_dict() for policy in list_risk_policies(con)],
        "directions": [{"id": key, "label": label} for key, label in DIRECTION_LABELS.items()],
        "strategies": [
            {"id": key, "label": STRATEGY_LABELS[key], "description": STRATEGY_DESCRIPTIONS[key],
             "default_selected": key == "fixed_target",
             "params": [{"name": n, "label": label, "defaults": list(values)} for n, label, values in params.get(key, [])]}
            for key in STRATEGY_ORDER
        ],
        "trail_modes": [{"id": mode, "label": TRAIL_MODE_LABELS[mode]} for mode in TRAIL_MODES],
        "defaults": {
            "target_rs": list(auto.DEFAULT_TARGET_RS),
            "dlls_usd": list(auto.DEFAULT_DLLS_USD),
            "dll_fractions_of_mll": list(auto.DEFAULT_DLL_FRACTIONS_OF_MLL),
            "one_trade_per_session": list(auto.DEFAULT_ONE_TRADE_PER_SESSION),
            "min_trading_days": list(auto.DEFAULT_MIN_TRADING_DAYS),
            "discovery_end": auto.DEFAULT_DISCOVERY_END,
            "candidate_selection": "pareto",
        },
        "execution": {
            "fee_profiles": [{"name": p.name, "description": p.description} for p in SUPPORTED_FEE_PROFILES.values()],
            "penalty_profiles": [
                {"name": p.name, "label": SLIPPAGE_PROFILE_LABELS[p.name], "description": p.description}
                for p in CANONICAL_SLIPPAGE_PROFILES.values()
            ],
            "default_fee_profile": auto.DEFAULT_FEE_PROFILE,
            "default_penalty_profile": auto.DEFAULT_PENALTY_PROFILE,
            "resolution": auto.DEFAULT_RESOLUTION,
            "managed_exit_version": MANAGED_EXIT_VERSION,
        },
        "rulebooks": [rb.to_dict() for rb in list_prop_rulebooks(con)],
        "trailing_modes_account": [{"id": k, "label": v} for k, v in TRAILING_MODES.items()],
        "thresholds": {"large": auto.LARGE_EXPERIMENT_CONFIGURATIONS, "very_large": auto.VERY_LARGE_EXPERIMENT_CONFIGURATIONS},
        "page_size": {"default": automation_store.DEFAULT_PAGE_SIZE, "max": automation_store.MAX_PAGE_SIZE},
    })


@app.route("/api/automation/research-runs")
def api_automation_research_runs():
    """Research runs a candidate batch can come from (read-only)."""
    from src.automation.candidates import research_run_overview

    return jsonify({"runs": research_run_overview(get_db())})


@app.route("/api/automation/research-runs/<run_id>/candidates")
def api_automation_research_candidates(run_id: str):
    """The Research candidates of one run, compact: what the planner lists for 'select manually' (read-only)."""
    from src.research import research_v2_store as research_store

    con = get_db()
    if research_store.get_run(con, run_id) is None:
        return jsonify({"error": f"Research run '{run_id}' not found", "code": "research_run_not_found"}), 404
    try:
        view = request.args.get("view", "all")
        if view not in ("all", "pareto"):
            raise ValueError("view must be all or pareto")
        limit, offset = int(request.args.get("limit", 500)), int(request.args.get("offset", 0))
        direction = request.args.get("direction") or None
        if direction not in (None, "original", "reverse"):
            raise ValueError("direction must be original or reverse")
        page = research_store.query_results(
            con, run_id, sort="pass", period="discovery", pareto_only=view == "pareto", limit=limit, offset=offset,
            direction=direction, query=request.args.get("q") or None,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc), "code": "invalid_query"}), 400
    rows = [
        {
            "result_id": row["result_id"], "setup_label": row["setup_label"], "setup_definition_id": row["setup_definition_id"],
            "direction": row["direction"], "risk_policy_label": row["risk_policy"].get("label"),
            "pareto_discovery": bool(row["pareto_discovery"]), "discovery_support": row["discovery_support"],
            "discovery_pass_pct": row["discovery"].get("pass_pct"), "discovery_fail_pct": row["discovery"].get("fail_pct"),
            "discovery_expire_pct": row["discovery"].get("expire_pct"),
        }
        for row in page["rows"]
    ]
    return jsonify({"total": page["total"], "limit": page["limit"], "offset": page["offset"], "view": view, "rows": rows})


_AUTOMATION_CANDIDATE_PREVIEW = 200      # the browser is never sent thousands of candidate rows; the rest is paged on the server


@app.route("/api/automation/candidates/resolve", methods=["POST"])
def api_automation_resolve_candidates():
    """Freeze the exact candidate set of a source (a Research result, a Research run selection or a manual choice)."""
    from src.automation.candidates import resolve_candidate_source
    from src.research.setup_matches import SetupNotFoundError

    data = request.get_json(silent=True) or {}
    try:
        resolved = resolve_candidate_source(get_db(), data.get("candidate_source") or data)
    except (ValueError, SetupNotFoundError) as exc:
        return _automation_error(exc)
    from src.automation.candidate_pool import describe_pool

    shown = resolved.candidates[:_AUTOMATION_CANDIDATE_PREVIEW]
    return jsonify({
        "candidates": [candidate.to_dict() for candidate in shown],
        "count": len(resolved.candidates),
        "candidates_truncated": len(shown) < len(resolved.candidates),
        "source": resolved.source.canonical(),
        "pool": describe_pool(resolved.candidates, resolved.source),
    })


def _automation_plan_view(config, plan: dict[str, Any]) -> dict[str, Any]:
    """The plan the planner shows: the Candidate Pool summary (raw references, duplicates, unique) and a capped candidate list."""
    from src.automation.candidate_pool import describe_pool

    candidates = plan.get("candidates") or []
    pool = describe_pool(config.candidates, config.source)
    size = plan["size"]
    pool["deployment"] = {
        "exit_configurations_per_candidate": size["exit_configurations_per_candidate"],
        "account_configurations": size["account_configurations"],
        "configurations_per_candidate": size["configurations_per_candidate"],
        "total_configurations": size["total_configurations"],
    }
    return {**plan, "candidates": candidates[:_AUTOMATION_CANDIDATE_PREVIEW], "candidates_total": len(candidates),
            "candidates_truncated": len(candidates) > _AUTOMATION_CANDIDATE_PREVIEW, "pool": pool}


@app.route("/api/automation/estimate", methods=["POST"])
def api_automation_estimate():
    """Validate and size an Automation run without running simulations."""
    from src.automation.engine import plan_automation
    from src.research.setup_matches import SetupNotFoundError

    con = get_db()
    data = request.get_json(silent=True) or {}
    try:
        config = _automation_config(con, data)
        plan = plan_automation(con, config, check_coverage=False)
        return jsonify(_automation_plan_view(config, plan))
    except (ValueError, SetupNotFoundError) as exc:
        return _automation_error(exc)
    except Exception as exc:
        logger.exception("Failed to estimate Automation run")
        return jsonify({"error": str(exc), "code": "automation_plan_failed"}), 500


@app.route("/api/automation/preflight", methods=["POST"])
def api_automation_preflight():
    """Exact replay coverage of every (candidate x configuration group); never a fallback."""
    from src.automation.engine import plan_automation
    from src.research.setup_matches import SetupNotFoundError

    con = get_db()
    data = request.get_json(silent=True) or {}
    try:
        config = _automation_config(con, data)
        plan = plan_automation(con, config, check_coverage=True)
        return jsonify({**plan["coverage"], "size": plan["size"], "candidates_matched": [
            {"candidate_key": c["candidate_key"], "matching_count": c["matching_count"]} for c in plan["candidates"]]})
    except (ValueError, SetupNotFoundError) as exc:
        return _automation_error(exc)
    except Exception as exc:
        logger.exception("Automation coverage preflight failed")
        return jsonify({"error": str(exc), "code": "automation_preflight_failed"}), 500


# --- Replay coverage build ------------------------------------------------------------------------------------------------------
#
# The preflight above is READ-ONLY.  Filling missing coverage is an explicit second step in three parts: ``plan`` (read-only: the
# exact stored replay the request is missing, and what building it would take), ``build`` (the ONLY mutation: it builds the layers
# the user confirmed, as a background job of its own) and ``status`` / ``cancel``.  None of them starts an Automation run, and the
# browser never supplies a path: the build uses the dashboard's own database.


def _coverage_not_confirmed():
    return jsonify({"error": "A replay build needs the plan the user confirmed (confirmed_steps, from the plan response).",
                    "code": "plan_not_confirmed"}), 400


@app.route("/api/automation/coverage/plan", methods=["POST"])
def api_automation_coverage_plan():
    """What Fill Missing Coverage would build for this request: requested vs stored, prerequisites, unbuildable layers.  Read-only."""
    from src.automation.coverage_build import coverage_build_manager
    from src.automation.coverage_plan import plan_coverage_build
    from src.research.setup_matches import SetupNotFoundError

    con = get_db()
    data = request.get_json(silent=True) or {}
    try:
        config = _automation_config(con, data)
        body = plan_coverage_build(con, config).plan.to_dict()
        body["active_build"] = coverage_build_manager.get_status() if coverage_build_manager.is_running() else None
        return jsonify(body)
    except (ValueError, SetupNotFoundError) as exc:
        return _automation_error(exc)
    except Exception as exc:
        logger.exception("Replay coverage plan failed")
        return jsonify({"error": str(exc), "code": "coverage_plan_failed"}), 500


@app.route("/api/automation/coverage/build", methods=["POST"])
def api_automation_coverage_build():
    """Explicitly build the confirmed missing replay layers as a background job (the only route here that writes replay)."""
    from src.automation.coverage_build import CoverageBuildBusyError, PlanChangedError, coverage_build_manager
    from src.automation.coverage_plan import plan_coverage_build
    from src.replay.store_guard import ReplayStoreBusyError
    from src.research.setup_matches import SetupNotFoundError

    con = get_db()
    data = request.get_json(silent=True) or {}
    confirmed = data.get("confirmed_steps")
    if not isinstance(confirmed, list) or not all(isinstance(key, str) for key in confirmed):
        return _coverage_not_confirmed()
    try:
        # The plan is recomputed from the request: a layer is built only if the server finds it missing AND the user confirmed it.
        config = _automation_config(con, {k: v for k, v in data.items() if k != "confirmed_steps"})
        context = plan_coverage_build(con, config)
    except (ValueError, SetupNotFoundError) as exc:
        return _automation_error(exc)
    except Exception as exc:
        logger.exception("Replay coverage plan failed")
        return jsonify({"error": str(exc), "code": "coverage_plan_failed"}), 500

    plan = context.plan
    if not plan.steps and plan.errors and not coverage_build_manager.is_running():
        return jsonify({"error": plan.message(), "code": "replay_not_buildable", "plan": plan.to_dict()}), 409
    try:
        db_file = _database_file(con)
        if app.config.get("TESTING") or not db_file:
            # In-memory / test databases only: there is no file a background worker could open.  A real database is always built
            # in the background, never inside a held-open request.
            state = coverage_build_manager.run_sync(context, confirmed, con)
            return jsonify({**state, "plan": plan.to_dict()})
        state = coverage_build_manager.start(context, confirmed, db_file)
        done = state.get("already_running") or state.get("nothing_to_build")
        return jsonify({**state, "plan": plan.to_dict()}), 200 if done else 202
    except PlanChangedError as exc:
        return jsonify({"error": str(exc), "code": "plan_changed", "unconfirmed": exc.unconfirmed, "plan": plan.to_dict()}), 409
    except CoverageBuildBusyError as exc:
        return jsonify({"error": str(exc), "code": "coverage_build_busy", "active_build": coverage_build_manager.get_status()}), 409
    except ReplayStoreBusyError as exc:
        return jsonify({"error": str(exc), "code": "replay_store_busy", "holder": exc.holder}), 409
    except Exception as exc:
        logger.exception("Failed to launch the replay coverage build")
        return jsonify({"error": str(exc), "code": "coverage_build_failed"}), 500


@app.route("/api/automation/coverage/build/status")
def api_automation_coverage_build_status():
    """The replay coverage build job, in the same normalized shape as every other background job (and the shell indicator)."""
    return jsonify(job_status("replay_coverage"))


@app.route("/api/automation/coverage/build/cancel", methods=["POST"])
def api_automation_coverage_build_cancel():
    """Cancel the active build: the layer in progress is not written, finished layers are kept."""
    from src.automation.coverage_build import coverage_build_manager

    return jsonify(coverage_build_manager.cancel_run())


@app.route("/api/automation/run", methods=["POST"])
def api_automation_run():
    """Start an Automation run, or execute synchronously in tests."""
    import time

    from src.automation import store
    from src.automation.coverage import AutomationCoverageError
    from src.automation.engine import run_automation
    from src.automation.runner import automation_manager
    from src.research.setup_matches import SetupNotFoundError

    con = get_db()
    data = request.get_json(silent=True) or {}
    force = data.get("force") is True or request.args.get("force") == "1"
    try:
        config = _automation_config(con, {k: v for k, v in data.items() if k != "force"})
        run_id = config.run_id()
    except (ValueError, SetupNotFoundError) as exc:
        return _automation_error(exc)

    if store.run_exists(con, run_id) and not force:
        run = store.get_run(con, run_id)
        return jsonify({**run, "already_existed": True, "status": "COMPLETE"})

    db_file = _database_file(con)
    if app.config.get("TESTING") or request.args.get("sync") == "1" or not db_file:
        from src.replay.store_guard import OWNER_AUTOMATION_SYNC, ReplayStoreBusyError, replay_store_guard

        try:
            replay_store_guard.acquire_shared(OWNER_AUTOMATION_SYNC)
        except ReplayStoreBusyError as exc:
            return jsonify({"error": str(exc), "code": "automation_busy"}), 409
        try:
            started = time.perf_counter()
            result = run_automation(con, config)
            runtime = time.perf_counter() - started
            store.save_run(con, result, runtime_seconds=runtime, replace=force)
            return jsonify({
                "run_id": run_id,
                "status": "COMPLETE",
                "configurations": len(result.rows),
                "runtime_seconds": runtime,
            })
        except (AutomationCoverageError, SetupNotFoundError) as exc:
            return _automation_error(exc)
        except Exception as exc:
            logger.exception("Sync automation run failed")
            return jsonify({"error": str(exc), "code": "automation_failed"}), 500
        finally:
            replay_store_guard.release(OWNER_AUTOMATION_SYNC)

    try:
        started_state = automation_manager.start_run(config, db_file, force=force)
        return jsonify(started_state), 202
    except RuntimeError as exc:
        return jsonify({"error": str(exc), "code": "automation_busy"}), 409


@app.route("/api/automation/status")
def api_automation_status():
    """The Automation job, in the same normalized shape as every other background job (and in the shell indicator)."""
    return jsonify(job_status("automation"))


@app.route("/api/automation/cancel", methods=["POST"])
def api_automation_cancel():
    """Cancel the currently active Automation run."""
    from src.automation.runner import automation_manager

    res = automation_manager.cancel_run()
    return jsonify(res)


@app.route("/api/automation/runs")
def api_automation_runs():
    """List all saved Automation runs (summary: no result rows)."""
    from src.automation import store

    con = get_db()
    return jsonify({"runs": [store.slim_run(run) for run in store.list_runs(con)]})


@app.route("/api/automation/runs/<run_id>")
def api_automation_run_detail(run_id: str):
    """Run record plus ONE page of results (or of per-candidate groups), filtered and sorted on the server.

    The browser never receives a run's whole result set: ``page`` / ``page_size`` (at most 200) bound every response.
    The default order is Discovery pass rate, highest first; Confirmation is a column to read, never the default optimiser.
    """
    from src.automation import store

    con = get_db()
    run = store.get_run(con, run_id)
    if run is None:
        return jsonify({"error": f"Automation run '{run_id}' not found"}), 404
    try:
        filters = _automation_filters(request.args)
        sort_by = request.args.get("sort_by", "discovery_pass_pct")
        sort_desc = request.args.get("sort_desc", "1") in ("1", "true", "yes")
        page, page_size = request.args.get("page", "1"), request.args.get("page_size")
        out: dict[str, Any] = {"run": store.slim_run(run)}
        if request.args.get("view") == "groups":
            out["groups"] = store.list_candidate_groups(
                con, run_id, filters=filters,
                sort_by=request.args.get("group_sort", "highest_discovery_pass_pct"), sort_desc=sort_desc,
                page=page, page_size=page_size,
            )
        elif request.args.get("view") == "source_runs":
            # A presentation over provenance: a candidate found by several Research runs appears in each, never duplicated.
            out["source_runs"] = store.list_source_run_groups(con, run_id, filters=filters, sort_desc=sort_desc,
                                                              page=page, page_size=page_size)
        else:
            # The table needs only the summary columns; one result's full metrics come from /results/<result_id>.
            out["results"] = store.list_results(
                con, run_id, sort_by=sort_by, sort_desc=sort_desc, filters=filters, page=page, page_size=page_size,
                summary_only=True,
            )
        if request.args.get("facets") in ("1", "true"):
            out["facets"] = store.facets(con, run_id)
            from src.automation.candidate_pool import pool_from_config

            out["pool"] = pool_from_config(run["config"] or {})
    except ValueError as exc:
        return jsonify({"error": str(exc), "code": "invalid_query"}), 400
    return jsonify(out)


@app.route("/api/automation/runs/<run_id>/candidates")
def api_automation_run_candidates(run_id: str):
    """The Research candidates a run froze, one page at a time, each with every Research run / result it came from."""
    from src.automation import store

    con = get_db()
    if store.get_run(con, run_id) is None:
        return jsonify({"error": f"Automation run '{run_id}' not found"}), 404
    try:
        page = store.list_frozen_candidates(
            con, run_id, page=request.args.get("page"), page_size=request.args.get("page_size"),
            source_run=request.args.get("source_run") or None, q=request.args.get("q") or None)
    except ValueError as exc:
        return jsonify({"error": str(exc), "code": "invalid_query"}), 400
    return jsonify(page)


@app.route("/api/automation/runs/<run_id>/results/<result_id>")
def api_automation_result_detail(run_id: str, result_id: str):
    """One single frozen deployment result: its fixed Research candidate and its deployment configuration."""
    from src.automation import store

    con = get_db()
    res = store.get_result(con, run_id, result_id)
    if res is None:
        return jsonify({"error": f"Result '{result_id}' not found in run '{run_id}'"}), 404
    # The run's frozen settings (execution, periods, base rulebook), so the page shows what was used, not defaults.
    run = store.get_run(con, run_id)
    res["run"] = None if run is None else {
        key: run[key] for key in ("run_id", "setup_definition_id", "config", "metadata", "created_at", "automation_version")
    }
    # A Research candidate's setup need not be in the Setups library (Research rebuilds it from its conditions); the page links
    # to the Setup only when there is a page to open.  A read-only lookup, like the Simulate hand-off's GET.
    setup_id = res.get("setup_definition_id") or (run or {}).get("setup_definition_id")
    res["setup_saved"] = bool(setup_id) and _automation_setup_saved(con, setup_id)
    # Every Research run / result this candidate came from (a pooled candidate may have several), from the run's frozen record.
    res["research_sources"] = store.run_provenance(con, run_id).get(res.get("candidate_key"), []) if res.get("candidate_key") else []
    return jsonify(res)


@app.route("/api/automation/runs/<run_id>/results/<result_id>/detail")
def api_automation_result_simulation_detail(run_id: str, result_id: str):
    """On-demand simulation reconstruction for Discovery or Confirmation period."""
    from src.automation import store
    from src.automation.engine import reconstruct_result_detail

    con = get_db()
    run = store.get_run(con, run_id)
    if run is None:
        return jsonify({"error": f"Run '{run_id}' not found"}), 404
    result = store.get_result(con, run_id, result_id)
    if result is None:
        return jsonify({"error": f"Result '{result_id}' not found in run '{run_id}'"}), 404

    period = request.args.get("period", "discovery").strip().lower()
    detail_date = request.args.get("detail_start_date")
    try:
        sim_data = reconstruct_result_detail(con, run, result, period=period, detail_start_date=detail_date)
        return jsonify(sim_data)
    except Exception as exc:
        logger.exception("Failed to reconstruct result simulation")
        return jsonify({"error": str(exc), "code": "reconstruction_failed"}), 500


def _automation_setup_saved(con, setup_id: str) -> bool:
    from src.research.setup_matches import SetupNotFoundError, load_definition_or_raise

    try:
        load_definition_or_raise(con, setup_id)
        return True
    except SetupNotFoundError:
        return False


@app.route("/api/automation/runs/<run_id>/results/<result_id>/simulate-url", methods=["GET", "POST"])
def api_automation_result_simulate_url(run_id: str, result_id: str):
    """Exact hand-off URL that loads this deployment into Simulate (it never runs the simulation).

    Simulate works from saved SetupDefinitions.  A Research candidate's setup need not be in the library, so ``POST`` (an
    explicit user action) saves it first, exactly as Research's Save Setup does; ``GET`` is read-only and answers 409
    ``setup_not_saved`` instead of writing.
    """
    from src.automation import store
    from src.automation.engine import frozen_deployment, resolve_definition
    from src.research.setup_definitions import save_setup_definition

    con = get_db()
    run = store.get_run(con, run_id)
    if run is None:
        return jsonify({"error": f"Run '{run_id}' not found"}), 404
    result = store.get_result(con, run_id, result_id)
    if result is None:
        return jsonify({"error": f"Result '{result_id}' not found in run '{run_id}'"}), 404

    period = request.args.get("period", "discovery").strip().lower()
    spec = frozen_deployment(run, result)
    if not _automation_setup_saved(con, spec.setup_definition_id):
        if request.method != "POST":
            return jsonify({
                "error": "This Research candidate's setup is not saved yet; Simulate works from saved setups.",
                "code": "setup_not_saved", "setup_definition_id": spec.setup_definition_id,
            }), 409
        try:
            save_setup_definition(con, resolve_definition(con, spec.setup_definition_id, spec.predicate_ids))
        except (ValueError, KeyError) as exc:
            return jsonify({"error": str(exc.args[0] if exc.args else exc), "code": "setup_not_found"}), 404
    try:
        url = _automation_simulator_url(run, result, period=period)
    except ValueError as exc:
        return jsonify({"error": str(exc), "code": "invalid_period"}), 400
    return jsonify({"simulate_url": url, "setup_saved": True})


# ---------------------------------------------------------------------------
# Research -> Automation pipelines (orchestration only)
# ---------------------------------------------------------------------------
#
# A pipeline runs Research, freezes its candidates through the shared Candidate Pool builder, makes sure the replay Automation needs
# exists and runs Automation: it ORCHESTRATES the two existing engines through their own managers and stores only its own state and
# references (src/workflow).  Nothing here searches, evaluates or builds anything itself.


def _pipelines():
    """The pipeline manager, wired to the dashboard's database (and resumed once per process after a restart)."""
    from src.workflow.manager import pipeline_manager

    con = get_db()
    pipeline_manager.ensure_configured(_database_file(con))
    pipeline_manager.recover(con)
    return pipeline_manager, con


def _pipeline_error(exc: Exception):
    """(JSON response, status) for a user-facing pipeline error."""
    from src.research.research_v2_engine import ResearchV2CoverageError
    from src.workflow.machine import InvalidTransition
    from src.workflow.manager import PipelineActive
    from src.workflow.orchestrator import PipelineBusy, PipelinePlanChanged
    from src.workflow.request import PipelineRequestError

    if isinstance(exc, PipelineRequestError):
        return jsonify({"error": str(exc), "code": "invalid_configuration"}), 400
    if isinstance(exc, ResearchV2CoverageError):
        return jsonify({"error": str(exc), "code": "replay_coverage_missing", "replay_coverage": exc.coverage}), 409
    if isinstance(exc, PipelineActive):
        return jsonify({"error": str(exc), "code": "pipeline_active"}), 409
    if isinstance(exc, PipelineBusy):
        return jsonify({"error": str(exc), "code": "engine_busy"}), 409
    if isinstance(exc, PipelinePlanChanged):
        return jsonify({"error": str(exc), "code": "plan_changed", "unconfirmed": exc.unconfirmed}), 409
    if isinstance(exc, InvalidTransition):
        return jsonify({"error": str(exc), "code": "invalid_state"}), 409
    if isinstance(exc, KeyError):
        return jsonify({"error": f"Pipeline '{exc.args[0]}' not found", "code": "pipeline_not_found"}), 404
    logger.error("Unexpected pipeline error", exc_info=exc)
    return jsonify({"error": str(exc), "code": "pipeline_failed"}), 500


@app.route("/api/automation/pipelines")
def api_automation_pipelines():
    """Every Research -> Automation pipeline, newest first (one summary row each; the results are linked, never copied)."""
    manager, con = _pipelines()
    return jsonify({"pipelines": manager.summaries(con), "active_status": manager.get_status()})


@app.route("/api/automation/pipelines/plan", methods=["POST"])
def api_automation_pipeline_plan():
    """Validate a pipeline request with the engines' own parsers and size it.  Writes nothing and starts nothing."""
    manager, con = _pipelines()
    try:
        return jsonify(manager.plan(con, request.get_json(silent=True) or {}))
    except Exception as exc:                                    # noqa: BLE001 - always a JSON error, never an HTML 500
        return _pipeline_error(exc)


@app.route("/api/automation/pipelines", methods=["POST"])
def api_automation_pipeline_create():
    """Create a pipeline and start its Research stage.  An identical pipeline that exists is returned instead of a second one."""
    manager, con = _pipelines()
    try:
        pipeline, existed = manager.create(con, request.get_json(silent=True) or {})
    except Exception as exc:                                    # noqa: BLE001
        return _pipeline_error(exc)
    return jsonify({**manager.view(con, pipeline.pipeline_id), "already_existed": existed}), 200 if existed else 201


@app.route("/api/automation/pipelines/status")
def api_automation_pipelines_status():
    """The pipeline job, in the same normalized shape as every other background job (and in the shell indicator)."""
    _pipelines()
    return jsonify(job_status("pipeline"))


@app.route("/api/automation/pipelines/<pipeline_id>")
def api_automation_pipeline_detail(pipeline_id: str):
    manager, con = _pipelines()
    view = manager.view(con, pipeline_id)
    if view is None:
        return jsonify({"error": f"Pipeline '{pipeline_id}' not found", "code": "pipeline_not_found"}), 404
    return jsonify(view)


def _pipeline_action(pipeline_id: str, call):
    manager, con = _pipelines()
    try:
        call(manager, con)
    except Exception as exc:                                    # noqa: BLE001
        return _pipeline_error(exc)
    return jsonify(manager.view(con, pipeline_id))


@app.route("/api/automation/pipelines/<pipeline_id>/cancel", methods=["POST"])
def api_automation_pipeline_cancel(pipeline_id: str):
    """Cancel the stage that is running (its own job only) or stop a waiting pipeline; nothing already saved is deleted."""
    return _pipeline_action(pipeline_id, lambda manager, con: manager.cancel(con, pipeline_id))


@app.route("/api/automation/pipelines/<pipeline_id>/retry", methods=["POST"])
def api_automation_pipeline_retry(pipeline_id: str):
    """Retry the stage that failed (Research or Automation); earlier stages are not repeated."""
    stage = str((request.get_json(silent=True) or {}).get("stage") or "")
    if stage not in ("research", "automation"):
        return jsonify({"error": "stage must be 'research' or 'automation'", "code": "invalid_request"}), 400
    action = (lambda manager, con: manager.retry_research(con, pipeline_id)) if stage == "research" else (
        lambda manager, con: manager.retry_automation(con, pipeline_id))
    return _pipeline_action(pipeline_id, action)


@app.route("/api/automation/pipelines/<pipeline_id>/coverage/build", methods=["POST"])
def api_automation_pipeline_coverage_build(pipeline_id: str):
    """The user's confirmed replay build for a pipeline waiting at COVERAGE_REQUIRED (the plan is recomputed and compared)."""
    confirmed = (request.get_json(silent=True) or {}).get("confirmed_steps")
    if not isinstance(confirmed, list) or not all(isinstance(key, str) for key in confirmed):
        return _coverage_not_confirmed()
    return _pipeline_action(pipeline_id, lambda manager, con: manager.build_coverage(con, pipeline_id, confirmed))


@app.route("/api/automation/pipelines/<pipeline_id>/restart", methods=["POST"])
def api_automation_pipeline_restart(pipeline_id: str):
    """Restart a cancelled pipeline; stages whose results already exist are reused."""
    return _pipeline_action(pipeline_id, lambda manager, con: manager.restart(con, pipeline_id))


@app.route("/api/research/combinations/runs/<run_id>")
def api_combination_run_detail(run_id: str):
    """One stored run: configuration, split, baselines, frozen predicates and period filters."""
    from src.research import combination_store as store
    from src.research.combination_search import period_filters

    con = get_db()
    run = store.get_run(con, run_id)
    if run is None:
        return jsonify({"error": f"Combination run '{run_id}' not found"}), 404
    run["predicates"] = store.get_predicates(con, run_id)
    run["period_filters"] = period_filters(run["discovery_end"], run["confirmation_start"])
    run["exact_period_filters"] = _exact_period_filters(run)
    run["dataset_id"] = RESEARCH_DATASET_ID
    run["dataset_label"] = RESEARCH_DATASET_LABEL
    return jsonify(run)


@app.route("/api/research/combinations/runs/<run_id>/candidates")
def api_combination_candidates(run_id: str):
    """Candidate rows of a run.

    Query parameters:
      view: confirmation (default) | pareto | eligible | all
      sort: a numeric result column (default discovery_expectancy_r)
      order: desc (default) | asc
      limit: max rows (default 500)
      direction_mode: original (default) | reverse
      q: free-text search (candidate id, filter id, rule text, predicate ids)
      condition_count: only candidates with exactly this many predicates
      predicate: a frozen predicate id the rule must contain; repeat for several
        (``predicate_ids=P0001,P0002`` is accepted as well)
      predicate_match: contains (default) | exact (the selected predicates are the whole rule)
    All search filters are ANDed and run server-side over the run's whole candidate population.
    """
    from src.research import combination_store as store

    con = get_db()
    if not store.run_exists(con, run_id):
        return jsonify({"error": f"Combination run '{run_id}' not found"}), 404
    try:
        limit = int(request.args.get("limit", 500))
        offset = int(request.args.get("offset", 0))
    except ValueError:
        return jsonify({"error": "limit and offset must be integers"}), 400
    if offset < 0:
        return jsonify({"error": "offset must be non-negative"}), 400

    direction_mode = request.args.get("direction_mode", "original").strip().lower()
    if direction_mode not in ("original", "reverse"):
        return jsonify({"error": f"direction_mode must be 'original' or 'reverse', got '{direction_mode}'"}), 400

    raw_be = request.args.get("break_even_trigger_r")
    break_even_trigger_r = None
    if raw_be is not None and str(raw_be).strip().lower() not in ("off", "none", "", "null"):
        try:
            break_even_trigger_r = float(raw_be)
            if break_even_trigger_r <= 0:
                return jsonify({"error": "break_even_trigger_r must be positive (> 0)"}), 400
        except ValueError:
            return jsonify({"error": f"Invalid break_even_trigger_r '{raw_be}'"}), 400

    condition_count = None
    raw_count = (request.args.get("condition_count") or "").strip()
    if raw_count and raw_count.lower() != "any":
        try:
            condition_count = int(raw_count)
        except ValueError:
            return jsonify({"error": f"condition_count must be an integer, got '{raw_count}'"}), 400
    predicate_ids = [
        pid
        for raw in (*request.args.getlist("predicate"), *request.args.getlist("predicate_ids"))
        for pid in raw.split(",")
        if pid.strip()
    ]

    try:
        result = store.get_candidates(
            con,
            run_id,
            view=request.args.get("view", "confirmation"),
            sort=request.args.get("sort", "discovery_expectancy_r"),
            descending=request.args.get("order", "desc").lower() != "asc",
            limit=limit,
            offset=offset,
            direction_mode=direction_mode,
            break_even_trigger_r=break_even_trigger_r,
            search_query=request.args.get("q") or request.args.get("search_query"),
            condition_count=condition_count,
            predicate_ids=predicate_ids,
            predicate_match=request.args.get("predicate_match", "contains"),
        )
    except ManagedResultsUnavailable as exc:
        return jsonify(exc.to_dict()), 409
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify(result)


def _candidate_id_problem(con, run_id: str, candidate_id: str):
    """``None`` for an exact stored candidate ID, otherwise the ``(response, status)`` to return.

    Search accepts partial text; every action on one candidate (open, promote, save as setup, simulate)
    needs the authoritative ID.  A prefix is never resolved to one of its matches on the caller's behalf:
    it is rejected and the number of candidates it could mean is reported.
    """
    from src.research import combination_store as store

    status, count = store.candidate_id_status(con, run_id, candidate_id)
    if status == "exact":
        return None
    if status == "prefix":
        return jsonify({
            "error": (
                f"'{candidate_id}' is not a candidate ID: it is the start of {count} candidate IDs in run '{run_id}'. "
                "Actions on a candidate require the exact ID; partial text is for search only."
            ),
            "code": "exact_candidate_id_required", "prefix_match_count": count,
        }), 400
    return jsonify({"error": f"Candidate '{candidate_id}' not found in run '{run_id}'", "code": "candidate_not_found"}), 404


@app.route("/api/research/combinations/runs/<run_id>/candidates/<candidate_id>")
def api_combination_candidate_detail(run_id: str, candidate_id: str):
    """Single candidate row with optional direction_mode and break_even_trigger_r."""
    from src.research import combination_store as store

    con = get_db()
    if not store.run_exists(con, run_id):
        return jsonify({"error": f"Combination run '{run_id}' not found"}), 404

    direction_mode = request.args.get("direction_mode", "original").strip().lower()
    if direction_mode not in ("original", "reverse"):
        return jsonify({"error": f"direction_mode must be 'original' or 'reverse', got '{direction_mode}'"}), 400

    raw_be = request.args.get("break_even_trigger_r")
    break_even_trigger_r = None
    if raw_be is not None and str(raw_be).strip().lower() not in ("off", "none", "", "null"):
        try:
            break_even_trigger_r = float(raw_be)
            if break_even_trigger_r <= 0:
                return jsonify({"error": "break_even_trigger_r must be positive (> 0)"}), 400
        except ValueError:
            return jsonify({"error": f"Invalid break_even_trigger_r '{raw_be}'"}), 400

    try:
        cand = store.get_candidate(
            con,
            run_id,
            candidate_id,
            direction_mode=direction_mode,
            break_even_trigger_r=break_even_trigger_r,
            include_baselines=True,
        )
    except ManagedResultsUnavailable as exc:
        return jsonify(exc.to_dict()), 409
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    if cand is None:
        return _candidate_id_problem(con, run_id, candidate_id)
    return jsonify(cand)


@app.route("/api/research/combinations/runs/<run_id>/candidates/<candidate_id>/setup-definition")
def api_combination_candidate_setup_definition(run_id: str, candidate_id: str):
    """Expand a historical candidate with the explicit origin conditions.

    Also reports whether that full definition is already saved, and where to open / simulate it, so the
    candidate pages can link a promoted candidate to its saved setup instead of offering to save it again.
    """
    from src.research.setup_definitions import candidate_setup_definition, load_setup_definition

    con = get_db()
    problem = _candidate_id_problem(con, run_id, candidate_id)
    if problem is not None:
        return problem
    try:
        definition = candidate_setup_definition(con, run_id, candidate_id)
    except KeyError as exc:
        return jsonify({"error": str(exc)}), 404
    except (TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    saved = load_setup_definition(con, definition.id)
    payload = definition.to_dict()
    payload.update({
        "saved": saved is not None,
        "saved_name": saved.name if saved else None,
        "detail_url": url_for("strategy_setup_detail_page", setup_definition_id=definition.id) if saved else None,
        "simulate_url": simulate_url(definition.id) if saved else None,
    })
    return jsonify(payload)


@app.route("/api/research/combinations/runs/<run_id>/candidates/<candidate_id>/promote", methods=["POST"])
def api_combination_candidate_promote(run_id: str, candidate_id: str):
    """Save a full immutable setup; historical candidate IDs and rows remain unchanged."""
    from src.research.setup_definitions import candidate_setup_definition, save_setup_definition

    data = request.get_json(silent=True) or {}
    problem = _candidate_id_problem(get_db(), run_id, candidate_id)
    if problem is not None:
        return problem
    try:
        definition = candidate_setup_definition(get_db(), run_id, candidate_id, name=data.get("name") or None)
        saved = save_setup_definition(get_db(), definition)
    except KeyError as exc:
        return jsonify({"error": str(exc)}), 404
    except (TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({
        "setup_definition": saved.to_dict(),
        "detail_url": url_for("strategy_setup_detail_page", setup_definition_id=saved.id),
        "simulate_url": simulate_url(saved.id),
    }), 201


@app.route("/api/research/combinations/runs/<run_id>/candidates/<candidate_id>/population")
def api_combination_candidate_population(run_id: str, candidate_id: str):
    """Results Explorer slice of a frozen candidate over one period, against that period's baseline.

    Membership is the stored candidate rule plus the run's persisted period bounds and the
    target is the run's. The slice reads stored outcomes only: direction is supported,
    break-even management is not, so a break-even request is rejected rather than ignored.

    Query parameters:
      period: confirmation (default) | discovery | all
      direction_mode: original (default) | reverse
    """
    from src.research import combination_store as store
    from src.replay.slicing import slice_population
    from src.replay.statistics import calculate_deltas

    con = get_db()
    run = store.get_run(con, run_id)
    if run is None:
        return jsonify({"error": f"Combination run '{run_id}' not found"}), 404
    candidate = store.get_candidate(con, run_id, candidate_id)
    if candidate is None:
        return jsonify({"error": f"Candidate '{candidate_id}' not found in run '{run_id}'"}), 404

    period = request.args.get("period", "confirmation").strip().lower()
    if period not in ("all", "discovery", "confirmation"):
        return jsonify({"error": f"period must be 'all', 'discovery' or 'confirmation', got '{period}'"}), 400
    direction_mode = request.args.get("direction_mode", "original").strip().lower()
    if direction_mode not in ("original", "reverse"):
        return jsonify({"error": f"direction_mode must be 'original' or 'reverse', got '{direction_mode}'"}), 400
    raw_be = request.args.get("break_even_trigger_r")
    if raw_be is not None and str(raw_be).strip().lower() not in ("off", "none", "", "null"):
        return jsonify({"error": "Break-even management is not supported by the population slice"}), 400

    period_filter = _exact_period_filters(run)[period]
    filters = candidate["filters"] + period_filter
    common = {
        "target_r": float(run["target_r"]),
        "execution_model_version": run.get("execution_model_version") or "v1",
        "resolution": run.get("resolution") or "1m",
        "direction_mode": direction_mode,
    }
    try:
        matched = slice_population(con, filters=filters, **common)
        baseline = slice_population(con, filters=period_filter, **common)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        logger.exception("Failed to slice candidate population")
        return jsonify({"error": str(e)}), 500

    matched_stats = matched.get("filtered")
    baseline_stats = baseline.get("filtered")
    comparison = None
    if matched_stats is not None and baseline_stats is not None:
        # The slice reports deltas against all stored setups; compare with the same period instead.
        win_rate_delta_pp, expectancy_delta_r = calculate_deltas(
            baseline_win_rate=baseline_stats["win_rate"],
            filtered_win_rate=matched_stats["win_rate"],
            baseline_expectancy_r=baseline_stats["expectancy_r"],
            filtered_expectancy_r=matched_stats["expectancy_r"],
        )
        comparison = {
            "retained_pct": (
                matched_stats["total"] / baseline_stats["total"] * 100.0 if baseline_stats["total"] else None
            ),
            "win_rate_delta_pp": win_rate_delta_pp,
            "expectancy_delta_r": expectancy_delta_r,
        }
    return jsonify({
        "available": bool(matched.get("available")),
        "message": matched.get("message"),
        "run_id": run_id,
        "candidate_id": candidate_id,
        "period": period,
        "target_r": common["target_r"],
        "direction_mode": direction_mode,
        "break_even_trigger_r": None,
        "lens_support": {"direction": True, "break_even": False},
        "candidate_filters": candidate["filters"],
        "period_filters": period_filter,
        "filters": matched.get("filters", filters),
        "filter_description": candidate["filter_description"],
        "filter_id": candidate["filter_id"],
        "matched": matched_stats,
        "baseline": baseline_stats,
        "comparison": comparison,
        "features_warning": matched.get("features_warning"),
    })


def _parse_candidate_path_lens():
    """Shared period / lens / start-count query parsing for the 30-day Strategy and Prop path APIs.

    Returns ``(values, None)`` or ``(None, error_response)``.
    """
    target_r_arg = request.args.get("target_r")
    try:
        target_r = float(target_r_arg) if target_r_arg is not None else None
    except ValueError:
        return None, (jsonify({"error": f"Invalid target_r '{target_r_arg}'"}), 400)

    period_scope = (request.args.get("period") or request.args.get("period_scope", "confirmation")).strip().lower()
    if period_scope not in ("all", "discovery", "confirmation"):
        return None, (jsonify({"error": f"Invalid period_scope '{period_scope}'"}), 400)

    direction_mode = (request.args.get("direction") or request.args.get("direction_mode", "original")).strip().lower()
    if direction_mode not in ("original", "reverse"):
        return None, (jsonify({"error": f"direction_mode must be 'original' or 'reverse', got '{direction_mode}'"}), 400)

    raw_be = request.args.get("be") or request.args.get("break_even_trigger_r")
    break_even_trigger_r = None
    if raw_be is not None and str(raw_be).strip().lower() not in ("off", "none", "", "null"):
        try:
            break_even_trigger_r = float(raw_be)
            if break_even_trigger_r <= 0:
                return None, (jsonify({"error": "break_even_trigger_r must be positive (> 0)"}), 400)
        except ValueError:
            return None, (jsonify({"error": f"Invalid break_even_trigger_r '{raw_be}'"}), 400)

    requested_paths = request.args.get("paths") or request.args.get("requested_paths")
    if requested_paths is not None and str(requested_paths).strip().lower() in ("all", "none", "", "null"):
        requested_paths = None
    elif requested_paths is not None:
        try:
            requested_paths = int(requested_paths)
            if requested_paths <= 0:
                return None, (jsonify({"error": "requested_paths must be positive"}), 400)
        except ValueError:
            return None, (jsonify({"error": f"Invalid requested_paths '{requested_paths}'"}), 400)

    return {
        "target_r": target_r,
        "period_scope": period_scope,
        "direction_mode": direction_mode,
        "break_even_trigger_r": break_even_trigger_r,
        "requested_paths": requested_paths,
    }, None


@app.route("/api/research/combinations/runs/<run_id>/candidates/<candidate_id>/start-paths")
@app.route("/api/research/combinations/runs/<run_id>/candidates/<candidate_id>/paths")
def api_combination_candidate_start_paths(run_id: str, candidate_id: str):
    """Historical 30-calendar-day evaluation window path simulator for a frozen candidate."""
    from src.research.path_simulator import simulate_candidate_start_paths
    from src.research import combination_store as store

    con = get_db()
    if not store.run_exists(con, run_id):
        return jsonify({"error": f"Combination run '{run_id}' not found"}), 404

    lens, error = _parse_candidate_path_lens()
    if error is not None:
        return error
    target_r = lens["target_r"]
    period_scope = lens["period_scope"]
    direction_mode = lens["direction_mode"]
    break_even_trigger_r = lens["break_even_trigger_r"]
    requested_paths = lens["requested_paths"]

    try:
        risk_budget_usd = float(request.args.get("risk_budget_usd", 300.0))
        if risk_budget_usd <= 0:
            return jsonify({"error": "risk_budget_usd must be positive"}), 400
    except (ValueError, TypeError):
        return jsonify({"error": "Invalid risk_budget_usd"}), 400

    fee_profile = request.args.get("fee_profile", "prop_firm_standard").strip()
    penalty_profile = (request.args.get("penalty_profile") or request.args.get("slippage_profile", "moderate")).strip()
    include_all_paths = request.args.get("include_all_paths", "true").lower() in ("true", "1", "yes")

    try:
        result = simulate_candidate_start_paths(
            con,
            run_id=run_id,
            candidate_id=candidate_id,
            target_r=target_r,
            period_scope=period_scope,
            direction_mode=direction_mode,
            break_even_trigger_r=break_even_trigger_r,
            requested_paths=requested_paths,
            risk_budget_usd=risk_budget_usd,
            fee_profile=fee_profile,
            penalty_profile=penalty_profile,
            include_all_paths=include_all_paths,
        )
        return jsonify(result.to_dict())
    except ManagedResultsUnavailable as exc:
        return jsonify(exc.to_dict()), 409
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        logger.exception("Failed to simulate candidate start paths")
        return jsonify({"error": str(e)}), 500


def _prop_config_from_args() -> tuple[dict[str, Any], dict[str, Any], str, str]:
    """Rulebook, risk policy and execution profiles of a Prop Evaluation request.

    Starts from a bundled preset (``rulebook``) and applies any explicit field overrides, so the
    request always carries a complete rulebook. Validation errors surface as ``PropConfigError``.
    """
    from src.research.prop_simulator import PROP_RULEBOOK_PRESETS, RISK_POLICY_PRESETS

    args = request.args
    rulebook_id = (args.get("rulebook") or "custom_50k").strip().lower()
    rulebook: dict[str, Any] = {"rulebook_id": rulebook_id}
    if rulebook_id in PROP_RULEBOOK_PRESETS:
        rulebook.update(PROP_RULEBOOK_PRESETS[rulebook_id].to_dict())
    for source, target in (
        ("starting_balance_usd", "starting_balance_usd"),
        ("profit_target_usd", "profit_target_usd"),
        ("max_loss_usd", "max_loss_usd"),
        ("trailing_mode", "trailing_mode"),
        ("trailing_lock_usd", "trailing_lock_threshold_usd"),
        ("daily_loss_limit_usd", "daily_loss_limit_usd"),
        ("minimum_trading_days", "minimum_trading_days"),
    ):
        if source in args:
            rulebook[target] = args.get(source)

    policy_kind = (args.get("risk_policy") or "buffer_divisor").strip().lower()
    if policy_kind in ("fixed", "fixed_dollar"):
        policy: dict[str, Any] = {"policy": "fixed", "risk_usd": args.get("risk_usd", 300)}
    elif policy_kind in RISK_POLICY_PRESETS:
        policy = RISK_POLICY_PRESETS[policy_kind][1].to_dict()
    else:
        policy = {
            "policy": "buffer_divisor",
            "divisor": args.get("divisor", 3),
            "floor_usd": args.get("floor_usd", 300),
        }
    fee_profile = (args.get("fee_profile") or "prop_firm_standard").strip()
    penalty_profile = (args.get("penalty_profile") or args.get("slippage_profile") or "moderate").strip()
    return rulebook, policy, fee_profile, penalty_profile


@app.route("/api/research/prop/presets")
def api_prop_presets():
    """Bundled editable research rulebooks, risk-policy presets and supported drawdown modes."""
    from src.research.prop_simulator import (
        CURRENT_RISK_PRESET_ID,
        PROP_RULEBOOK_PRESETS,
        PROP_SIMULATOR_VERSION,
        RISK_POLICY_PRESETS,
        TRAILING_MODES,
        UNSUPPORTED_TRAILING_MODES,
    )

    return jsonify({
        "simulator_version": PROP_SIMULATOR_VERSION,
        "rulebooks": [rb.to_dict() for rb in PROP_RULEBOOK_PRESETS.values()],
        "risk_policies": [
            {"id": key, "label": label, **policy.to_dict()} for key, (label, policy) in RISK_POLICY_PRESETS.items()
        ],
        "default_risk_policy": CURRENT_RISK_PRESET_ID,
        "trailing_modes": [{"id": key, "label": label} for key, label in TRAILING_MODES.items()],
        "unsupported_trailing_modes": dict(UNSUPPORTED_TRAILING_MODES),
        "notice": "Presets are editable local research placeholders, not official provider rulebooks.",
    })


@app.route("/api/research/combinations/runs/<run_id>/candidates/<candidate_id>/prop-paths")
def api_combination_candidate_prop_paths(run_id: str, candidate_id: str):
    """Prop-evaluation simulation over the same historical 30-day start windows as Strategy paths.

    Read-only and deterministic. ``start_date`` returns the trade-by-trade account trajectory of that
    single window instead of the aggregate. ``compare=accounts`` adds a 50K/100K/150K comparison.
    """
    from src.replay.results import ReplayCoverageMissingError
    from src.research import combination_store as store
    from src.research.prop_simulator import PROP_RULEBOOK_PRESETS, PropConfigError, simulate_candidate_prop_paths

    con = get_db()
    if not store.run_exists(con, run_id):
        return jsonify({"error": f"Combination run '{run_id}' not found"}), 404

    lens, error = _parse_candidate_path_lens()
    if error is not None:
        return error
    try:
        rulebook, policy, fee_profile, penalty_profile = _prop_config_from_args()
        compare = None
        if request.args.get("compare", "").strip().lower() in ("accounts", "1", "true"):
            compare = [PROP_RULEBOOK_PRESETS[key].to_dict() for key in ("custom_50k", "custom_100k", "custom_150k")]
        result = simulate_candidate_prop_paths(
            con, run_id, candidate_id,
            target_r=lens["target_r"],
            period_scope=lens["period_scope"],
            direction_mode=lens["direction_mode"],
            break_even_trigger_r=lens["break_even_trigger_r"],
            requested_paths=lens["requested_paths"],
            rulebook=rulebook,
            risk_policy=policy,
            fee_profile=fee_profile,
            penalty_profile=penalty_profile,
            compare_rulebooks=compare,
            detail_start_date=request.args.get("start_date") or None,
        )
        return jsonify(result)
    except ReplayCoverageMissingError as exc:
        if exc.direction_mode != "reverse":
            return jsonify({"error": str(exc)}), 400                 # Original: the endpoint's historical behaviour
        # Missing stored Reverse replay: explicit, never a fallback to Original outcomes.
        return jsonify(exc.to_dict()), 409
    except (PropConfigError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        logger.exception("Failed to simulate candidate prop paths")
        return jsonify({"error": str(exc)}), 500



@app.route("/api/replay/fixed-r/results")
def api_get_fixed_r_results():
    """Retrieve aggregate statistics for a given target_r.
    
    Query parameters:
      target_r: float (default: 2.0)
      resolution: 1m | 1s (default: 1m)
    """
    try:
        target_r = float(request.args.get("target_r", 2.0))
    except ValueError:
        return jsonify({"error": "target_r must be a valid float"}), 400

    resolution = request.args.get("resolution", "1m").lower()
    con = get_db()
    try:
        from src.dashboard.queries import get_fixed_r_summary_db
        summary = get_fixed_r_summary_db(con, target_r=target_r, resolution=resolution)
        return jsonify(summary)
    except Exception as e:
        logger.exception("Failed to retrieve Fixed-R results")
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# Combination Robustness & Stability Endpoints (Mode A)
# ---------------------------------------------------------------------------


@app.route("/api/research/stability/run", methods=["POST"])
def api_stability_run():
    """Trigger a Mode A Frozen Candidate Stability Audit."""
    from src.research.combination_stability import StabilityConfig, stability_run_manager, run_stability_audit
    from src.research.combination_matrix import CombinationSearchError

    data = request.get_json(silent=True) or {}
    source_run_id = data.get("source_run_id")
    if not source_run_id:
        return jsonify({"error": "source_run_id is required"}), 400

    scope = data.get("scope", "confirmation")
    annual = bool(data.get("annual", True))
    rolling_2y = bool(data.get("rolling_2y", True))
    rolling_3y = bool(data.get("rolling_3y", True))
    parent_comparison = bool(data.get("parent_comparison", True))

    cfg = StabilityConfig(
        source_run_id=source_run_id,
        scope=scope,
        annual=annual,
        rolling_2y=rolling_2y,
        rolling_3y=rolling_3y,
        parent_comparison=parent_comparison,
    )

    con = get_db()
    db_file = ""
    try:
        rows = con.execute("PRAGMA database_list").fetchall()
        if rows and rows[0][2]:
            db_file = rows[0][2]
    except Exception:
        db_file = ""

    if app.config.get("TESTING") or request.args.get("sync") == "1" or not db_file:
        try:
            result = run_stability_audit(con, cfg, persist=True)
            clean_result = {k: v for k, v in result.items() if k not in ("candidates",)}
            return jsonify(clean_result)
        except CombinationSearchError as e:
            return jsonify({"error": str(e)}), 400
        except Exception as e:
            logger.exception("Synchronous stability audit failed")
            return jsonify({"error": str(e)}), 500

    try:
        state = stability_run_manager.start_run(cfg, db_path=Path(db_file))
        return jsonify(state)
    except CombinationSearchError as e:
        if "already active" in str(e).lower():
            return jsonify({"error": str(e), "active_status": stability_run_manager.get_status()}), 409
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        logger.exception("Failed to launch stability audit")
        return jsonify({"error": str(e)}), 500


@app.route("/api/research/stability/status")
def api_stability_status():
    """Current background execution state of the stability runner."""
    return jsonify(job_status("stability"))


@app.route("/api/research/stability/cancel", methods=["POST"])
def api_stability_cancel():
    """Cancel an active stability audit."""
    from src.research.combination_stability import stability_run_manager
    return jsonify(stability_run_manager.cancel_run())


@app.route("/api/research/stability/runs")
def api_stability_runs():
    """List all stored stability audit runs."""
    from src.research.combination_stability import list_stability_runs
    con = get_db()
    return jsonify(list_stability_runs(con))


@app.route("/api/research/stability/runs/<stability_run_id>")
def api_stability_run_detail(stability_run_id: str):
    """Retrieve details for a stability run."""
    from src.research.combination_stability import get_stability_run, STABILITY_SUMMARY_TABLE
    con = get_db()
    run = get_stability_run(con, stability_run_id)
    if run is None:
        return jsonify({"error": f"Stability run '{stability_run_id}' not found"}), 404

    cur = con.execute(
        f"SELECT * FROM {STABILITY_SUMMARY_TABLE} WHERE stability_run_id = ? ORDER BY candidate_id",
        [stability_run_id],
    )
    names = [d[0] for d in cur.description]
    candidates = [dict(zip(names, r)) for r in cur.fetchall()]
    run["candidates"] = candidates
    return jsonify(run)


@app.route("/api/research/stability/runs/<stability_run_id>/candidate/<candidate_id>")
def api_stability_candidate_detail(stability_run_id: str, candidate_id: str):
    """Retrieve full temporal stability breakdown (annual, rolling, summary) for a single candidate."""
    from src.research.combination_stability import get_candidate_stability_details
    con = get_db()
    details = get_candidate_stability_details(con, stability_run_id, candidate_id)
    if details is None:
        return jsonify({"error": f"Candidate '{candidate_id}' not found in stability run '{stability_run_id}'"}), 404
    return jsonify(details)


# ---------------------------------------------------------------------------
# Combination Walk-Forward Research Endpoints (Mode B)
# ---------------------------------------------------------------------------


@app.route("/api/research/walkforward/run", methods=["POST"])
def api_walkforward_run():
    """Trigger a Mode B Walk-Forward Research Run."""
    from src.research.combination_walkforward import WalkForwardConfig, walkforward_run_manager, run_walkforward_research
    from src.research.combination_matrix import CombinationSearchError

    data = request.get_json(silent=True) or {}
    target_r = float(data.get("target_r", 2.0))
    start_test_year = int(data.get("start_test_year", WalkForwardConfig.start_test_year))
    end_test_year = int(data.get("end_test_year", WalkForwardConfig.end_test_year))
    max_depth = int(data.get("max_depth", 3))
    min_total = int(data.get("min_total", 250))
    min_decided = int(data.get("min_decided", 250))
    min_retained_pct = float(data.get("min_retained_pct", 2.0))
    top_k = int(data.get("top_k", 25))

    cfg = WalkForwardConfig(
        target_r=target_r,
        start_test_year=start_test_year,
        end_test_year=end_test_year,
        max_depth=max_depth,
        min_total=min_total,
        min_decided=min_decided,
        min_retained_pct=min_retained_pct,
        top_k=top_k,
    )

    con = get_db()
    db_file = ""
    try:
        rows = con.execute("PRAGMA database_list").fetchall()
        if rows and rows[0][2]:
            db_file = rows[0][2]
    except Exception:
        db_file = ""

    if app.config.get("TESTING") or request.args.get("sync") == "1" or not db_file:
        try:
            result = run_walkforward_research(con, cfg, persist=True)
            clean_result = {k: v for k, v in result.items() if k not in ("fold_results",)}
            return jsonify(clean_result)
        except CombinationSearchError as e:
            return jsonify({"error": str(e)}), 400
        except Exception as e:
            logger.exception("Synchronous walk-forward research failed")
            return jsonify({"error": str(e)}), 500

    try:
        state = walkforward_run_manager.start_run(cfg, db_path=Path(db_file))
        return jsonify(state)
    except CombinationSearchError as e:
        if "already active" in str(e).lower():
            return jsonify({"error": str(e), "active_status": walkforward_run_manager.get_status()}), 409
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        logger.exception("Failed to launch walk-forward research")
        return jsonify({"error": str(e)}), 500


@app.route("/api/research/walkforward/status")
def api_walkforward_status():
    """Current background execution state of the walk-forward runner."""
    return jsonify(job_status("walkforward"))


@app.route("/api/research/walkforward/cancel", methods=["POST"])
def api_walkforward_cancel():
    """Cancel an active walk-forward research run."""
    from src.research.combination_walkforward import walkforward_run_manager
    return jsonify(walkforward_run_manager.cancel_run())


@app.route("/api/research/walkforward/runs")
def api_walkforward_runs():
    """List all stored walk-forward runs."""
    from src.research.combination_walkforward import list_walkforward_runs
    con = get_db()
    return jsonify(list_walkforward_runs(con))


@app.route("/api/research/walkforward/runs/<wf_run_id>")
def api_walkforward_run_detail(wf_run_id: str):
    """Retrieve details for a walk-forward run."""
    from src.research.combination_walkforward import get_walkforward_run, WF_RESULTS_TABLE
    con = get_db()
    run = get_walkforward_run(con, wf_run_id)
    if run is None:
        return jsonify({"error": f"Walk-forward run '{wf_run_id}' not found"}), 404

    cur = con.execute(
        f"SELECT * FROM {WF_RESULTS_TABLE} WHERE wf_run_id = ? ORDER BY fold_idx, candidate_id",
        [wf_run_id],
    )
    names = [d[0] for d in cur.description]
    results = [dict(zip(names, r)) for r in cur.fetchall()]
    run["results"] = results
    return jsonify(run)


if __name__ == "__main__":
    try:
        _pipelines()                      # resume any unfinished Research -> Automation pipeline of the previous run
    except Exception:                     # noqa: BLE001 - the dashboard must start even if a pipeline cannot be resumed
        logger.exception("Could not resume pipelines")
    app.run(host="127.0.0.1", port=5000, debug=False)
