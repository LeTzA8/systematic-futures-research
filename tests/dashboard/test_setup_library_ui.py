from __future__ import annotations

from src.dashboard.app import app


def test_setup_library_and_feature_dictionary_routes_expose_v2_terminology():
    app.config['TESTING'] = True
    with app.test_client() as client:
        library = client.get('/strategies/setups')
        dictionary = client.get('/research/features')
        catalog = client.get('/api/features')
    assert library.status_code == 200
    assert b'<h1>Setups</h1>' in library.data and b'Create Setup' in library.data and b'Setup Dataset' in library.data
    assert b'Setup Library' not in library.data and b'Opportunities</a>' not in library.data      # one Setups concept, no sub-nav
    assert dictionary.status_code == 200 and b'Feature Catalog' in dictionary.data and b'Feature Dictionary' not in dictionary.data
    assert catalog.status_code == 200
    payload = catalog.get_json()
    assert payload['catalog_version']
    assert any(feature['id'] == 'origin.signal_event' for feature in payload['features'])
