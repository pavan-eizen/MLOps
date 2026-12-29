"""Push the weekly monitoring numbers to a Prometheus Pushgateway, so Grafana can chart them and alert on them.

monitor.py is a short batch job, so Prometheus cannot scrape it; it pushes instead. Switched on by setting PUSHGATEWAY_URL
(e.g. http://127.0.0.1:9091). Unset = does nothing. A gateway that is down never breaks the weekly run: we print one line and go on.
"""
from __future__ import annotations

import os

from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

JOB = "weekly_forecast_monitor"
LEVEL = {"stable": 0, "WATCH": 1, "DRIFT": 2}
_USE_ENV = object()


def build_registry(version, score: dict, ref: float, action: str, psi: dict | None, drift_flags: list[dict] | None) -> CollectorRegistry:
    reg = CollectorRegistry()
    v = {"model_version": str(version)}
    for name, doc, value in [
        ("forecast_wmape_percent", "WMAPE of the latest scored week", score["wmape"]),
        ("forecast_bias_percent", "bias of the latest scored week (signed)", score["bias"]),
        ("forecast_baseline_wmape_percent", "WMAPE of 'same as last week' on the same week", score["baseline_wmape"]),
        ("forecast_reference_wmape_percent", "WMAPE the model scored on its golden set", ref),
        ("forecast_scored_week", "the forecast week that was scored", score["week"]),
        ("forecast_retrain_recommended", "1 when the monitor recommends a retrain", 1 if action == "retrain" else 0),
    ]:
        Gauge(name, doc, list(v), registry=reg).labels(**v).set(float(value))
    if psi:
        g = Gauge("drift_psi", "PSI of this week vs the reference (marginals) or the last 4 weeks (concept, promo depth)",
                  ["model_version", "signal"], registry=reg)
        for k, x in psi.items():
            g.labels(str(version), k.removeprefix("psi_")).set(float(x))
        flags = {d["type"]: LEVEL.get(d["level"], 0) for d in (drift_flags or [])}
        gl = Gauge("drift_level", "diagnosed drift: 0 none, 1 WATCH, 2 DRIFT (per drift type)", ["model_version", "type"], registry=reg)
        for t in ("covariate", "prior", "concept", "concept_inconclusive"):
            gl.labels(str(version), t).set(flags.get(t, 0))
    return reg


def push(version, score: dict, ref: float, action: str, psi: dict | None, drift_flags: list[dict] | None,
         url: str | None | object = _USE_ENV) -> bool:
    """Push metrics; omitted ``url`` uses the environment, explicit ``None`` disables pushing."""
    if url is _USE_ENV:
        url = os.environ.get("PUSHGATEWAY_URL")
    if not url:
        return False
    try:
        push_to_gateway(url, job=JOB, registry=build_registry(version, score, ref, action, psi, drift_flags),
                        grouping_key={"model_version": str(version)})
        print(f"pushed metrics to {url} (job {JOB})")
        return True
    except Exception as e:                                           # monitoring must never break the weekly run
        print(f"could not push metrics to {url}: {type(e).__name__}: {e}")
        return False
