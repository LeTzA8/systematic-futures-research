"""A Research -> Automation pipeline request: validated with the engines' OWN parsers, never a second configuration model.

    {
      "research":   <exactly what POST /api/research/v2/run takes>,
      "handoff":    {"selection": "pareto" | "all_retained"},
      "automation": <the deployment part of POST /api/automation/run: exit_space, account_space, base_rulebook, execution, periods>,
      "coverage":   {"auto_build": false}
    }

The Research part is parsed by ``parse_config`` and the deployment part by the Automation parsers, so every rule of either engine
applies unchanged.  Candidates are not part of the request: they are what Research produces and the hand-off freezes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from src.automation.candidates import SELECTION_ALL_RETAINED, SELECTION_PARETO
from src.automation.config import AutomationConfigError
from src.automation.request import DeploymentTemplate, parse_deployment_template
from src.research.research_v2_config import ResearchV2Config, ResearchV2ConfigError, parse_config
from src.workflow.machine import pipeline_identity

HANDOFF_SELECTIONS = (SELECTION_PARETO, SELECTION_ALL_RETAINED)
HANDOFF_LABELS = {
    SELECTION_PARETO: "Pareto candidates from the Research run",
    SELECTION_ALL_RETAINED: "All retained candidates from the Research run",
}
_KEYS = {"research", "handoff", "automation", "coverage"}


class PipelineRequestError(ValueError):
    """The pipeline request is invalid (a user error)."""


@dataclass(frozen=True)
class PipelineRequest:
    research_request: dict[str, Any]
    research: ResearchV2Config
    selection: str
    template: DeploymentTemplate
    auto_build_coverage: bool

    @property
    def pipeline_id(self) -> str:
        return pipeline_identity(self.research.canonical(), self.selection, self.template.canonical(), self.auto_build_coverage)

    def stored_config(self) -> dict[str, Any]:
        """The frozen configuration kept with the pipeline (re-parsed by the same parsers whenever a stage starts)."""
        return {
            "research_request": self.research_request, "research_canonical": self.research.canonical(),
            "handoff": {"selection": self.selection}, "automation": self.template.canonical(),
            "coverage": {"auto_build": self.auto_build_coverage},
        }


def parse_pipeline_request(data: Any) -> PipelineRequest:
    if not isinstance(data, Mapping):
        raise PipelineRequestError("The request must be a JSON object")
    unknown = sorted(set(data) - _KEYS)
    if unknown:
        raise PipelineRequestError(f"Unknown field(s): {', '.join(unknown)}")
    research = dict(data.get("research") or {})
    if research.get("force") not in (None, False):
        raise PipelineRequestError("A pipeline never forces a Research re-run: an identical Research run that exists is reused")
    research.pop("force", None)
    try:
        config = parse_config(research)
    except ResearchV2ConfigError as exc:
        raise PipelineRequestError(f"Research: {exc}") from exc
    handoff = data.get("handoff") or {}
    if not isinstance(handoff, Mapping) or set(handoff) - {"selection"}:
        raise PipelineRequestError("handoff must be an object with a 'selection'")
    selection = str(handoff.get("selection") or SELECTION_PARETO)
    if selection not in HANDOFF_SELECTIONS:
        raise PipelineRequestError(f"handoff.selection must be one of {', '.join(HANDOFF_SELECTIONS)}, got {selection!r}")
    coverage = data.get("coverage") or {}
    if not isinstance(coverage, Mapping) or set(coverage) - {"auto_build"}:
        raise PipelineRequestError("coverage must be an object with 'auto_build'")
    auto = coverage.get("auto_build", False)
    if not isinstance(auto, bool):
        raise PipelineRequestError("coverage.auto_build must be true or false")
    try:
        template = parse_deployment_template(data.get("automation"))
    except AutomationConfigError as exc:
        raise PipelineRequestError(f"Automation: {exc}") from exc
    return PipelineRequest(research_request=research, research=config, selection=selection, template=template, auto_build_coverage=auto)
