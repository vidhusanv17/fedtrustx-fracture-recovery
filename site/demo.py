"""Glue between the project site and the fedtrustx simulator.

The site runs this file in the browser with Pyodide. It turns the settings chosen on the page into one
federated run per aggregation rule and reports everything the pages show through a callback. Nothing in
here depends on the browser, so the normal test suite covers it.

    python site/demo.py site/sample-run.json

writes the events of the default run to a file. The site shows that file until a run in the browser
replaces it.
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np

from fedtrustx import FedTrustXConfig, build_rule
from fedtrustx.attacks import ATTACKS, DATA_ATTACKS
from fedtrustx.data import CLINICAL_FEATURES, TARGETS, bounds, make_synthetic_cohort, unscale
from fedtrustx.simulation import (TrainConfig, build_federation, default_model, pool, run_federated,
                                  trust_report)

RULES = {
    "fedavg": "FedAvg",
    "median": "Coordinate-wise median",
    "multi_krum": "Multi-Krum",
    "fedtrustx": "FedTrustX",
}
PARTITIONS = {"iid": ("iid", 1.0), "dirichlet_0.5": ("dirichlet", 0.5), "dirichlet_0.1": ("dirichlet", 0.1)}
# What the form on the site starts with, and what site/sample-run.json holds.
DEFAULT_SETTINGS = {"sites": 8, "faulty": 3, "attack": "sign_flip", "partition": "iid", "rounds": 30, "seed": 0,
                    "rules": list(RULES)}
COHORT_SIZE = 1500      # made-up records; small enough for a browser
MIN_SITE_SIZE = 20
NUM_PATIENTS = 12       # test patients whose predictions the site shows

# How the site names the model's inputs: name -> (label, unit, digits shown).
INPUTS = {
    "age": ("Age", "years", 0),
    "sex": ("Sex", "", 0),
    "smoking": ("Smoker", "", 0),
    "pain_score": ("Pain score", "of 10", 1),
    "rom_score": ("Range of motion", "% of normal", 0),
    "muscle_strength": ("Muscle strength", "of 5", 1),
    "tug_seconds": ("Timed Up and Go", "s", 1),
    "adherence_pct": ("Physiotherapy attended", "%", 0),
    "protein_g": ("Protein", "g a day", 0),
    "calories_kcal": ("Calories", "kcal a day", 0),
    "weight_kg": ("Weight", "kg", 1),
    "fracture_displacement": ("Fracture displacement", "mm", 1),
}
XRAY_LABEL = "X-ray"    # the image embedding counts as one input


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


def _input_text(name, value):
    """One input of one patient the way the site prints it."""
    _, unit, digits = INPUTS[name]
    if name == "sex":
        return "male" if value >= 0.5 else "female"
    if name == "smoking":
        return "yes" if value >= 0.5 else "no"
    number = f"{value:.{digits}f}"
    return number + unit if unit.startswith("%") else f"{number} {unit}".strip()


def _sample_patients(sites, seed):
    """Pick the test patients the site shows: half of them with delayed recovery when there are enough."""
    test = pool([site.test for site in sites])
    owner = np.concatenate([np.full(len(site.test), site.site_id) for site in sites])
    rng = np.random.default_rng([seed, 7])
    half = NUM_PATIENTS // 2
    picked = (rng.permutation(np.flatnonzero(test.r >= 0.5))[:half].tolist()
              + rng.permutation(np.flatnonzero(test.r < 0.5))[:half].tolist())
    rest = np.setdiff1d(np.arange(len(test)), picked)
    picked += rng.permutation(rest)[:NUM_PATIENTS - len(picked)].tolist()
    return test, np.sort(np.array(picked, dtype=np.int64)), owner


def _describe_patients(test, idx, owner):
    """Inputs in everyday units and the values the generator gave each patient."""
    c_lo, c_hi = bounds(CLINICAL_FEATURES)
    t_lo, t_hi = bounds(TARGETS)
    inputs = unscale(test.clin[idx], c_lo, c_hi)
    truth = unscale(test.y[idx], t_lo, t_hi)
    patients = []
    for number, (i, values, target) in enumerate(zip(idx, inputs, truth), start=1):
        patients.append({
            "id": number,
            "site": int(owner[i]),
            "inputs": [{"name": f.name, "label": INPUTS[f.name][0], "text": _input_text(f.name, float(v))}
                       for f, v in zip(CLINICAL_FEATURES, values)],
            "truth": {"bhs": _num(target[0], 1), "mrs": _num(target[1], 1), "mri": _num(target[2], 1),
                      "days": _num(target[3], 0), "delayed": bool(test.r[i] >= 0.5)},
        })
    return patients


def _predict_patients(net, theta, test, idx, average):
    """One model on the sample patients, and what each input adds to the risk it predicts.

    The share of an input is the predicted risk minus the risk the model predicts when that one input
    is replaced by its average over the training records. The X-ray embedding counts as one input.
    """
    if not np.all(np.isfinite(theta)):
        return None
    emb, clin = test.emb[idx], test.clin[idx]
    reg, risk = net.predict(theta, emb, clin)
    t_lo, t_hi = bounds(TARGETS)
    values = unscale(np.clip(reg, 0.0, 1.0), t_lo, t_hi)
    n, d = clin.shape
    emb_all = np.repeat(emb, d + 1, axis=0)        # d + 1 copies of every patient
    clin_all = np.repeat(clin, d + 1, axis=0)
    for j in range(d):
        clin_all[j::d + 1, j] = average["clin"][j]  # copy j has input j averaged
    emb_all[d::d + 1] = average["emb"]              # the last copy has the X-ray averaged
    _, changed = net.predict(theta, emb_all, clin_all)
    influence = risk[:, None] - changed.reshape(n, d + 1)
    return [{"bhs": _num(v[0], 1), "mrs": _num(v[1], 1), "mri": _num(v[2], 1), "days": _num(v[3], 0),
             "risk": _num(p, 3), "influence": [_num(x, 3) for x in row]}
            for v, p, row in zip(values, risk, influence)]


def _timeline(audit, sites):
    """Reputation of every site after each round, the rounds with evidence, and who was quarantined when."""
    rounds = max((row["round"] for row in audit), default=0)
    position = {site.site_id: k for k, site in enumerate(sites)}
    reputation = [[None] * rounds for _ in sites]
    evidence = [False] * rounds
    events, inside = [], set()
    for row in audit:                               # the audit log is in round order
        t, c = row["round"], row["client"]
        reputation[position[c]][t - 1] = _num(row["reputation"], 3)
        if not row.get("skipped"):
            evidence[t - 1] = True
        if row.get("quarantined") and c not in inside:
            inside.add(c)
            events.append({"round": t, "site": c, "kind": "quarantined"})
        elif not row.get("quarantined") and c in inside:
            inside.discard(c)
            events.append({"round": t, "site": c, "kind": "released"})
    return {"reputation": reputation, "evidence": evidence, "events": events}


def _trust(out, faulty, sites):
    """What the FedTrustX audit log says about each site."""
    audit = out["audit"]
    shares = trust_report(out, faulty, sites)["weight_share"]
    last, first, cosines = {}, {}, {}
    for row in audit:
        last[row["client"]] = row
        if "cosine" in row:
            cosines.setdefault(row["client"], []).append(row["cosine"])
        if row.get("quarantined") and not row.get("skipped") and row["client"] not in first:
            first[row["client"]] = row["round"]
    rows = []
    for site, metrics in zip(sites, out["per_site"]):
        c = site.site_id
        share = shares.get(c)
        rows.append({
            "id": c,
            "faulty": c in faulty,
            "reputation": _num(last[c]["reputation"], 3) if c in last else None,
            "agreement": _num(np.mean(cosines[c]), 3) if c in cosines else None,
            "quarantined_at": first.get(c),
            "quarantined_now": c in out["quarantined"],
            "weight_share": _num(share["weight_share"], 3) if share else None,
            "sample_share": _num(share["sample_share"], 3) if share else None,
            "auc": _num(metrics.get("auc"), 3),
        })
    return {
        "rounds": max((row["round"] for row in audit), default=0),
        "rounds_with_evidence": len({row["round"] for row in audit if not row.get("skipped")}),
        "faulty_quarantined": sum(1 for c in first if c in faulty),
        "honest_quarantined": sum(1 for c in first if c not in faulty),
        "sites": rows,
        "timeline": _timeline(audit, sites),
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
    net = default_model(sites)
    test, idx, owner = _sample_patients(sites, s["seed"])
    pooled = pool([site.train for site in sites])
    average = {"clin": pooled.clin.mean(axis=0), "emb": pooled.emb.mean(axis=0)}
    limits = FedTrustXConfig()
    emit({"type": "setup", "settings": s, "faulty": faulty,
          "sites": [{"id": site.site_id, "records": len(site.train), "faulty": site.site_id in faulty}
                    for site in sites],
          "thresholds": {"quarantine": limits.theta_q, "release": limits.theta_r},
          "patients": _describe_patients(test, idx, owner),
          "influence_labels": [INPUTS[f.name][0] for f in CLINICAL_FEATURES] + [XRAY_LABEL]})
    results = {}
    for name in s["rules"]:
        def on_eval(row, name=name):
            emit({"type": "point", "rule": name, "round": row["round"], "auc": _num(row.get("auc")),
                  "diverged": bool(row.get("diverged"))})

        out = run_federated(sites, _make_rule(name, len(faulty)), train, net=net, faulty=faulty,
                            update_attack=update_attack, seed=s["seed"], on_eval=on_eval)
        final = out["final"]
        summary = {"type": "rule_done", "rule": name, "label": RULES[name], "auc": _num(final.get("auc")),
                   "f1": _num(final.get("f1")), "days_mae": _num(final.get("days_mae"), 2),
                   "diverged": bool(final.get("diverged")),
                   "patients": _predict_patients(net, out["theta"], test, idx, average)}
        if name == "fedtrustx":
            summary["trust"] = _trust(out, faulty, sites)
        results[name] = summary
        emit(summary)
    emit({"type": "finished"})
    return results


def default_events():
    """The events of the run the site shows before anything has been run in the browser."""
    events = []
    run(dict(DEFAULT_SETTINGS), events.append)
    return events


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "site/sample-run.json"
    with open(target, "w", encoding="utf-8") as handle:
        json.dump({"note": "Events of the default run, written by: python site/demo.py site/sample-run.json",
                   "events": default_events()}, handle, allow_nan=False, separators=(",", ":"))
        handle.write("\n")
    print("wrote", target)
