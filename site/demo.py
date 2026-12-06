"""Glue between the project page and the fedtrustx simulator.

The page runs this file in the browser with Pyodide. It turns the settings chosen on the page into one
federated run per aggregation rule and reports progress through a callback. Nothing in here depends on
the browser, so the normal test suite covers it.
"""
from __future__ import annotations

import json
import math

import numpy as np

from fedtrustx import build_rule
from fedtrustx.attacks import ATTACKS, DATA_ATTACKS
from fedtrustx.data import make_synthetic_cohort
from fedtrustx.simulation import TrainConfig, build_federation, run_federated, trust_report

RULES = {
    "fedavg": "FedAvg",
    "median": "Coordinate-wise median",
    "multi_krum": "Multi-Krum",
    "fedtrustx": "FedTrustX",
}
PARTITIONS = {"iid": ("iid", 1.0), "dirichlet_0.5": ("dirichlet", 0.5), "dirichlet_0.1": ("dirichlet", 0.1)}
COHORT_SIZE = 1500      # made-up records; small enough for a browser
MIN_SITE_SIZE = 20


def _clamp(value, low, high, default):
    try:
        value = int(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, value))


def _num(value, digits=4):
    """A number JSON can carry: NaN and infinity become None."""
    if value is None:
        return None
    value = float(value)
    return round(value, digits) if math.isfinite(value) else None


def settings(cfg):
    """Read the page settings and keep them inside what a browser runs in a few seconds."""
    sites = _clamp(cfg.get("sites"), 4, 12, 8)
    attack = cfg.get("attack") if cfg.get("attack") in ATTACKS else "none"
    faulty = _clamp(cfg.get("faulty"), 0, (sites - 1) // 2, 2) if attack != "none" else 0
    if faulty == 0:
        attack = "none"
    wanted = cfg.get("rules") or list(RULES)
    rules = [name for name in RULES if name in wanted] or list(RULES)
    return {
        "sites": sites,
        "faulty": faulty,
        "attack": attack,
        "partition": cfg.get("partition") if cfg.get("partition") in PARTITIONS else "iid",
        "rounds": _clamp(cfg.get("rounds"), 10, 60, 30),
        "seed": _clamp(cfg.get("seed"), 0, 9999, 0),
        "rules": rules,
    }


def _make_rule(name, num_faulty):
    if name == "multi_krum":
        return build_rule(name, num_byzantine=num_faulty)     # Multi-Krum is told how many sites are faulty
    return build_rule(name)


def _trust(out, faulty, sites):
    """What the FedTrustX audit log says about each site."""
    audit = out["audit"]
    shares = trust_report(out, faulty, sites)["weight_share"]
    last, first = {}, {}
    for row in audit:
        last[row["client"]] = row
        if row.get("quarantined") and not row.get("skipped") and row["client"] not in first:
            first[row["client"]] = row["round"]
    rows = []
    for site in sites:
        c = site.site_id
        share = shares.get(c)
        rows.append({
            "id": c,
            "faulty": c in faulty,
            "reputation": _num(last[c]["reputation"], 3) if c in last else None,
            "quarantined_at": first.get(c),
            "quarantined_now": c in out["quarantined"],
            "weight_share": _num(share["weight_share"], 3) if share else None,
            "sample_share": _num(share["sample_share"], 3) if share else None,
        })
    return {
        "rounds": max((row["round"] for row in audit), default=0),
        "rounds_with_evidence": len({row["round"] for row in audit if not row.get("skipped")}),
        "faulty_quarantined": sum(1 for c in first if c in faulty),
        "honest_quarantined": sum(1 for c in first if c not in faulty),
        "sites": rows,
    }


def run_json(settings_json, send):
    """Entry point for the page: settings arrive as JSON text and every event leaves as JSON text."""
    return run(json.loads(settings_json), lambda event: send(json.dumps(event, allow_nan=False)))


def run(cfg, emit):
    """Run every chosen rule on the same federation. emit(dict) is called for each event.

    Events: setup, then point (one per evaluation) and rule_done for every rule, then finished.
    An uneven split that cannot be made with so few records gives one error event instead.
    """
    s = settings(cfg)
    cohort = make_synthetic_cohort(n=COHORT_SIZE, seed=s["seed"])
    rng = np.random.default_rng([s["seed"], 99])
    faulty = sorted(rng.choice(s["sites"], s["faulty"], replace=False).tolist()) if s["faulty"] else []
    data_attack = s["attack"] if s["attack"] in DATA_ATTACKS else None
    update_attack = s["attack"] if faulty and not data_attack else None
    kind, alpha = PARTITIONS[s["partition"]]
    try:
        sites = build_federation(cohort, s["sites"], kind, alpha, s["seed"], faulty=faulty,
                                 data_attack=data_attack, min_site_size=MIN_SITE_SIZE)
    except RuntimeError:
        emit({"type": "error", "message": "This split leaves some hospital with almost no records. "
                                          "Choose fewer hospitals, a more even split or another seed."})
        return None
    train = TrainConfig(rounds=s["rounds"], local_epochs=1, batch_size=32, lr=0.02,
                        eval_every=max(s["rounds"] // 15, 1))
    emit({"type": "setup", "settings": s, "faulty": faulty,
          "sites": [{"id": site.site_id, "records": len(site.train), "faulty": site.site_id in faulty}
                    for site in sites]})
    results = {}
    for name in s["rules"]:
        def on_eval(row, name=name):
            emit({"type": "point", "rule": name, "round": row["round"], "auc": _num(row.get("auc")),
                  "diverged": bool(row.get("diverged"))})

        out = run_federated(sites, _make_rule(name, len(faulty)), train, faulty=faulty,
                            update_attack=update_attack, seed=s["seed"], on_eval=on_eval)
        final = out["final"]
        summary = {"type": "rule_done", "rule": name, "label": RULES[name], "auc": _num(final.get("auc")),
                   "f1": _num(final.get("f1")), "days_mae": _num(final.get("days_mae"), 2),
                   "diverged": bool(final.get("diverged"))}
        if name == "fedtrustx":
            summary["trust"] = _trust(out, faulty, sites)
        results[name] = summary
        emit(summary)
    emit({"type": "finished"})
    return results
