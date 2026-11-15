"""Shared mathematical engine: one measurement set, descriptive views and primary inference."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable

from .config import StudyRequest, identity
from .inference import bootstrap, directional_null, check_cancel
from .measurement import measure
from .statistics import describe, distribution

SELECTION_WARNING = ("This setup may have been selected using the same historical data. Statistical comparisons "
                     "do not correct for the earlier search process.")
LIMITATIONS = [
    "Statistical evidence is distinct from economic tradeability; no costs or exit management are simulated.",
    "Random directions preserve setup timestamps and paths; they do not test random entry times.",
    "Original and Reverse are deterministic matched views, not twice the sample size.",
    "MFE/MAE extrema are not realizable profit; intrabar ordering is unknown.",
    "Confirmation has already been inspected and is not an untouched holdout; fresh forward validation is needed.",
    "Only median R at the frozen primary horizon is primary; mean/proportion null tests are secondary, uncorrected diagnostics.",
    "Other horizons, annual results and strata: Exploratory — not independently confirmed. No subgroup selection occurs.",
    "Percentile cluster intervals assume independent exchangeable clusters; coverage may be poor in heavy tails.",
    "Event-window samples differ by horizon; horizon comparisons are descriptive, not paired tests.",
    "The primary median question and a symmetric sign-randomization null are related but distinct hypotheses.",
]


def metric_view(rows: list[dict], unit: str, reverse: bool = False) -> dict[str,Any]:
    valid = [r for r in rows if r[f"return_{unit}"] is not None]
    values = {"return": [(-1 if reverse else 1)*r[f"return_{unit}"] for r in valid],
              "mfe": [r[f"{'mae' if reverse else 'mfe'}_{unit}"] for r in valid],
              "mae": [r[f"{'mfe' if reverse else 'mae'}_{unit}"] for r in valid]}
    return {"n": len(valid),"days": len({r["day"] for r in valid}),"weeks": len({r["week"] for r in valid}),
            "statistics": {key: describe(x,ticks=unit == "ticks") for key,x in values.items()},
            "distributions": {key: distribution(x) for key,x in values.items()},
            "mfe_mae": [[r[f"{'mae' if reverse else 'mfe'}_{unit}"],r[f"{'mfe' if reverse else 'mae'}_{unit}"]]
                        for r in valid]}


def summary_rows(rows: list[dict], unit: str, field: str) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        if row[f"return_{unit}"] is not None:
            groups[str(row[field])].append(row)
    return [{"label": label,"n": len(members),"days": len({r["day"] for r in members}),
             "weeks": len({r["week"] for r in members}),
             "return": describe([r[f"return_{unit}"] for r in members],ticks=unit == "ticks"),
             "distribution": distribution([r[f"return_{unit}"] for r in members])}
            for label,members in sorted(groups.items())]


def summarize(measured: dict, config: StudyRequest, *, progress: Callable[[str,float],None] | None = None,
              cancel: Callable[[],bool] | None = None) -> dict[str,Any]:
    results = {}
    for i,h in enumerate(config.horizons):
        check_cancel(cancel)
        rows = measured["observations"][h]
        dates = [r["day"] for r in rows]
        invalid_r = sum(r["return_r"] is None for r in rows)
        instruments = sorted({r["instrument"] for r in rows})
        views = {"r": {"original": metric_view(rows,"r"),"reverse": metric_view(rows,"r",True)}}
        views["ticks"] = {symbol: {"original": metric_view([r for r in rows if r["instrument"] == symbol],"ticks"),
                                  "reverse": metric_view([r for r in rows if r["instrument"] == symbol],"ticks",True)}
                           for symbol in instruments}
        valid = [r for r in rows if r["return_r"] is not None]
        interval = bootstrap([r["return_r"] for r in valid],[r[config.cluster_unit] for r in valid],
                             replications=config.bootstrap_replications,seed=config.bootstrap_seed,cancel=cancel)
        annual = summary_rows(rows,"r","year")
        for group in annual:
            subset = [r for r in valid if str(r["year"]) == group["label"]]
            group["uncertainty"] = bootstrap([r["return_r"] for r in subset],[r[config.cluster_unit] for r in subset],
                                            replications=config.bootstrap_replications,seed=config.bootstrap_seed,cancel=cancel)
        quality = {"eligible": measured["total_events"],"complete": len(rows),
                   "excluded": sum(measured["exclusions"][h].values()),
                   "exclusions": measured["exclusions"][h],"invalid_r": invalid_r,"r_complete": len(valid),
                   "days": len(set(dates)),"weeks": len({r["week"] for r in rows}),
                   "start": min(dates) if dates else None,"end": max(dates) if dates else None}
        assert quality["eligible"] == quality["complete"]+quality["excluded"]
        tick_intervals = {}
        for symbol in instruments:
            subset = [r for r in rows if r["instrument"] == symbol]
            tick_intervals[symbol] = bootstrap([r["return_ticks"] for r in subset],
                                              [r[config.cluster_unit] for r in subset],
                                              replications=config.bootstrap_replications,
                                              seed=config.bootstrap_seed,cancel=cancel)
        results[str(h)] = {"quality": quality,"views": views,"uncertainty_r": interval,
                           "uncertainty_ticks": tick_intervals,"annual_r": annual,
                           "period_r": summary_rows(rows,"r","period"),
                           "strata_r": {field: summary_rows(rows,"r",field) for field in
                                        ("side","instrument")},
                           "annual_ticks": {symbol: summary_rows([r for r in rows if r["instrument"] == symbol],"ticks","year")
                                            for symbol in instruments}}
        if progress:
            progress(f"Summarizing {h}-minute outcomes and cluster uncertainty",40+40*(i+1)/len(config.horizons))
    primary_rows = [r for r in measured["observations"][config.primary_horizon] if r["return_r"] is not None]
    signed = [r["return_r"] for r in primary_rows]
    raw = [r["raw_r"] for r in primary_rows]
    days = [r["day"] for r in primary_rows]
    primary = results[str(config.primary_horizon)]
    null = directional_null(raw,signed,days,replications=config.random_replications,seed=config.seed,cancel=cancel)
    if progress:
        progress("Testing whole-day sign sensitivity",90)
    flip = directional_null(raw,signed,days,replications=config.random_replications,seed=config.seed+1,
                            cluster_flip=True,cancel=cancel)
    sensitivity = {unit: bootstrap(signed,[r[unit] for r in primary_rows],
                                  replications=config.bootstrap_replications,seed=config.bootstrap_seed,cancel=cancel)
                   for unit in ("day","week")}
    intervals = primary["uncertainty_r"]["intervals"]
    median_ci = intervals.get("median") if intervals else None
    interpretation = "Sample/coverage insufficient"
    if median_ci:
        if median_ci[0] > 0:
            interpretation = "Positive median directional movement; assess null assumptions and temporal robustness"
        elif median_ci[1] < 0:
            interpretation = "Negative directional movement. Possible reverse-direction signal requiring independent validation."
        else:
            interpretation = "Directional advantage not distinguishable from zero by the clustered median interval"
    # Compact event measurements enable exact annual/reverse inspection and provenance without raw paths.
    return {"study_id": identity({"request":config.to_dict(),"data":measured["data_fingerprint"]}),
            "request_id": config.request_id,"request": config.to_dict(),
            "provenance": {"data_fingerprint": measured["data_fingerprint"],"storage":"process_memory_only"},
            "total_events": measured["total_events"],"source_days": measured["source_days"],
            "horizons": results,"primary": {"horizon":config.primary_horizon,"units":"R",
                "hypothesis":"Median original-direction-adjusted structural-risk-normalized return > 0",
                "random_direction": null,"day_sign_flip": flip,"cluster_sensitivity": sensitivity,
                "interpretation": interpretation},
            "selection_warning": SELECTION_WARNING if config.setup_definition_id else None,
            "limitations": LIMITATIONS,
            "events": {str(h):rows for h,rows in measured["observations"].items()}}


def run_study(con, config: StudyRequest, *, progress: Callable[[str,float],None] | None = None,
              cancel: Callable[[],bool] | None = None) -> dict[str,Any]:
    config.validate()
    measured = measure(con,config,progress=progress,cancel=cancel)
    return summarize(measured,config,progress=progress,cancel=cancel)
