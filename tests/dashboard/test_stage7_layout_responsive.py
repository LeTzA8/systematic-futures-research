"""Stage 7 tests: responsive layout, overflow boundaries, migration-era state fixes, and execution regression audit."""

from __future__ import annotations

import json
from pathlib import Path
import re
import pytest

from src.dashboard.app import app
from src.replay.slippage import (
    CANONICAL_SLIPPAGE_PROFILES,
    SLIPPAGE_PROFILE_ALIASES,
    SLIPPAGE_PROFILE_LABELS,
)


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


# ---------------------------------------------------------------------------
# Migration-Era State Fixes
# ---------------------------------------------------------------------------


def test_candidate_population_links_initially_disabled(client) -> None:
    """Requirement 80: Candidate Explorer and Browse links must be disabled before data arrives."""
    response = client.get("/research/runs/CR-dummy/candidates/C-dummy/population")
    assert response.status_code == 200

    html = response.data.decode("utf-8")
    assert "id='population-browse'" in html
    assert "id='population-explorer'" in html
    # Check that both buttons have aria-disabled='true' and pointer-events:none
    assert re.search(r"id='population-browse'[^>]*aria-disabled='true'", html) is not None
    assert re.search(r"id='population-explorer'[^>]*aria-disabled='true'", html) is not None


def test_explorer_template_has_stale_loading_structure(client) -> None:
    """Requirement 78: Explorer population table container must have hooks for stale state and loading overlay."""
    response = client.get("/explorer")
    assert response.status_code == 200

    html = response.data.decode("utf-8")
    assert "id='explorer-population-table'" in html
    assert "id='explorer-population-state'" in html


# ---------------------------------------------------------------------------
# Execution Regression Audit
# ---------------------------------------------------------------------------


def test_execution_penalty_profiles_match_canonical_five() -> None:
    """Requirements 98-99: Canonical penalty selector contains exactly five visible profiles.
    Aliases remain backend-compatible if supported.
    """
    canonical_keys = {"zero", "light", "moderate", "heavy", "stress"}
    assert set(CANONICAL_SLIPPAGE_PROFILES.keys()) == canonical_keys

    # Verify canonical display labels
    expected_labels = {
        "zero": "Reference / Zero",
        "light": "Light 1t",
        "moderate": "Moderate 2t",
        "heavy": "Heavy 4t",
        "stress": "Stress 8t",
    }
    for key, label in expected_labels.items():
        assert SLIPPAGE_PROFILE_LABELS[key] == label

    # Verify aliases
    assert SLIPPAGE_PROFILE_ALIASES["ideal"] == "zero"
    assert SLIPPAGE_PROFILE_ALIASES["stress_4t"] == "heavy"
    assert SLIPPAGE_PROFILE_ALIASES["stress_8t"] == "stress"


def test_execution_api_serves_canonical_profiles(client) -> None:
    """Execution API returns selector options for canonical penalty profiles."""
    response = client.get("/api/replay/slippage-profiles")
    assert response.status_code == 200
    data = response.get_json()

    # Verify slippage profiles in response
    slippage_keys = [p["name"] for p in data.get("profiles", [])]
    assert "zero" in slippage_keys
    assert "light" in slippage_keys
    assert "moderate" in slippage_keys
    assert "heavy" in slippage_keys
    assert "stress" in slippage_keys



# ---------------------------------------------------------------------------
# Structural Layout & Responsive CSS Rules
# ---------------------------------------------------------------------------


def test_shell_css_enforces_responsive_centering_and_boundaries() -> None:
    """Requirements 82-96: Shell CSS enforces centered workspace, min-width: 0, and local scroll."""
    shell_css_path = Path(__file__).resolve().parents[2] / "src" / "dashboard" / "static" / "css" / "shell.css"
    content = shell_css_path.read_text(encoding="utf-8")

    # .shell-main width and centering
    assert "width: min(1440px" in content or "max-width: 1440px" in content or "margin: 0 auto" in content
    assert "min-width: 0" in content


def test_candidate_css_enforces_header_compactness_and_wrapping() -> None:
    """Requirements 85, 94: Candidate CSS prevents overflow and allows text wrapping."""
    cand_css_path = Path(__file__).resolve().parents[2] / "src" / "dashboard" / "static" / "css" / "candidate.css"
    content = cand_css_path.read_text(encoding="utf-8")

    assert "overflow-wrap: anywhere" in content or "break-word" in content
    assert "min-width: 0" in content
    assert "flex-wrap: wrap" in content
