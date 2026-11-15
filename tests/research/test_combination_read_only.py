"""Read-only candidate navigation must not reinitialize an already-current combination catalog."""
import hashlib
import re

import duckdb

from src.research import combination_store as store


class ReadsOnly:
    def __init__(self, con):
        self.con = con

    def execute(self, sql, *args, **kwargs):
        assert not re.match(r'\s*(CREATE|ALTER|DROP|INSERT|UPDATE|DELETE)', sql, re.I), sql
        return self.con.execute(sql, *args, **kwargs)


def test_current_combination_catalog_issues_no_ddl():
    with duckdb.connect(':memory:') as con:
        store.init_combination_tables(con)
        assert not store.run_exists(ReadsOnly(con), 'absent')
        assert store.get_run(ReadsOnly(con), 'absent') is None


def test_current_combination_catalog_is_readable_without_file_changes(tmp_path):
    path = tmp_path / 'combination.duckdb'
    with duckdb.connect(str(path)) as con:
        store.init_combination_tables(con)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    with duckdb.connect(str(path), read_only=True) as con:
        store.init_combination_tables(con)
        assert not store.run_exists(con, 'absent')
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    assert not path.with_suffix('.duckdb.wal').exists()


def test_missing_columns_are_still_migrated():
    with duckdb.connect(':memory:') as con:
        store.init_combination_tables(con)
        con.execute('ALTER TABLE combination_runs DROP COLUMN backend')
        store.init_combination_tables(con)
        assert 'backend' in {row[1] for row in con.execute("PRAGMA table_info('combination_runs')").fetchall()}
        store.init_combination_tables(ReadsOnly(con))


def test_other_schema_does_not_hide_missing_current_tables():
    with duckdb.connect(':memory:') as con:
        con.execute('CREATE SCHEMA other')
        con.execute("SET schema='other'")
        store.init_combination_tables(con)
        con.execute("SET schema='main'")
        store.init_combination_tables(con)
        assert con.execute("SELECT count(*) FROM duckdb_tables() WHERE schema_name='main'").fetchone()[0] == 3


def test_read_only_candidate_start_paths_matches_writable_responses(
    tmp_path, combination_rows, combination_db_builder, no_replay, monkeypatch,
):
    import src.dashboard.app as dashboard
    from tests.combination_fixtures import prepare_simulation_db, add_original_penalty_results
    from tests.duckdb_race import run_concurrently

    path = tmp_path / 'candidate.duckdb'
    writer = duckdb.connect(str(path))
    try:
        combination_db_builder(combination_rows, con=writer)
        prepare_simulation_db(writer)
        add_original_penalty_results(writer, 'moderate')
        monkeypatch.setattr(dashboard, '_db_con', writer)
        monkeypatch.setitem(dashboard.app.config, 'TESTING', True)
        with dashboard.app.test_client() as client:
            response = client.post('/api/research/combinations/run', json={
                'target_r': 2.0, 'discovery_end': '2018-12-31', 'min_total': 30,
                'min_decided': 30, 'min_retained_pct': 1.0, 'top_k': 10,
            })
            assert response.status_code == 200
            run_id = response.json['run_id']
            candidate_id = client.get(f'/api/research/combinations/runs/{run_id}/candidates').json['rows'][0]['candidate_id']
            base = f'/api/research/combinations/runs/{run_id}/candidates/{candidate_id}/start-paths'
            urls = [base + f'?period_scope={period}&penalty_profile=moderate' for period in ('all', 'confirmation')]
            expected = []
            for url in urls:
                response = client.get(url)
                assert response.status_code == 200 and response.json['paths']
                expected.append(response.json)
    finally:
        writer.close()
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    with duckdb.connect(str(path), read_only=True) as reader:
        monkeypatch.setattr(dashboard, '_db_con', reader)
        def fetch(url):
            with dashboard.app.test_client() as client:
                response = client.get(url)
                assert response.status_code == 200, response.get_data(as_text=True)
                return response.json
        results = run_concurrently([lambda url=url: fetch(url) for url in urls * 3])
        assert [error for _, error in results] == [None] * 6
        assert [payload for payload, _ in results] == expected * 3
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_initialized_stability_listing_issues_no_ddl(tmp_path):
    from src.research import combination_stability as stability
    path = tmp_path / 'stability.duckdb'
    with duckdb.connect(str(path)) as con:
        stability.init_stability_tables(con)
        assert stability.list_stability_runs(ReadsOnly(con)) == []
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    with duckdb.connect(str(path), read_only=True) as con:
        assert stability.list_stability_runs(con) == []
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_missing_stability_table_is_still_created():
    from src.research import combination_stability as stability
    with duckdb.connect(':memory:') as con:
        stability.init_stability_tables(con)
        con.execute('DROP TABLE ' + stability.STABILITY_SUMMARY_TABLE)
        stability.init_stability_tables(con)
        stability.init_stability_tables(ReadsOnly(con))
