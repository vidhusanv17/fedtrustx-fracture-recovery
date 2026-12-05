"""Run the experiment tables of the paper on a cohort.

    python experiments/run_tables.py --quick            # two-minute check on a small synthetic cohort
    python experiments/run_tables.py                    # full protocol on the synthetic cohort
    python experiments/run_tables.py --cohort my.npz    # the same on your own data (see README)

Three tables are produced:
  clean   no faulty sites: centralized, local only, FedAvg, FedProx, FedTrustX (IID and Dirichlet 0.1)
  attack  delayed-recovery AUC of six rules under six faults
  trust   what FedTrustX quarantined in the attack runs
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from fedtrustx import build_rule
from fedtrustx.attacks import ATTACKS, DATA_ATTACKS
from fedtrustx.data import load_cohort, make_synthetic_cohort
from fedtrustx.simulation import (TrainConfig, build_federation, pool, run_centralized, run_federated,
                                  run_local_only, sample_split, trust_report)

RULES = ("fedavg", "median", "trimmed_mean", "multi_krum", "fltrust", "fedtrustx")
KEEP = ("auc", "f1", "accuracy", "precision", "recall", "miss_rate", "days_mae", "days_rmse", "days_r2",
        "bhs_mae", "mrs_mae", "mri_mae", "diverged")


def make_rule(name, num_faulty, num_sites):
    if name == "trimmed_mean":
        return build_rule(name, trim_ratio=min(num_faulty / num_sites, 0.49))
    if name == "multi_krum":
        return build_rule(name, num_byzantine=num_faulty)
    return build_rule(name)


def keep(metrics):
    return {k: metrics.get(k, float("nan")) for k in KEEP}


def clean_table(cohort, args, cfg, log):
    rows = []
    for partition, alpha in (("iid", None), ("dirichlet", 0.1)):
        for seed in range(args.seeds):
            sites = build_federation(cohort, args.sites, partition, alpha or 1.0, seed)
            runs = {
                "centralized": lambda: run_centralized(sites, cfg, seed=seed),
                "local_only": lambda: run_local_only(sites, cfg, seed=seed),
                "fedavg": lambda: run_federated(sites, build_rule("fedavg"), cfg, seed=seed),
                "fedprox": lambda: run_federated(sites, build_rule("fedavg"), replace(cfg, prox_mu=args.prox_mu), seed=seed),
                "fedtrustx": lambda: run_federated(sites, build_rule("fedtrustx"), cfg, seed=seed),
            }
            for method, start in runs.items():
                out = start()
                row = {"partition": partition if alpha is None else f"dirichlet_{alpha}", "method": method,
                       "seed": seed, **keep(out["final"])}
                if method == "fedtrustx":
                    row["honest_ever_quarantined"] = trust_report(out, [], sites)["ever"]["honest_quarantined_rate"]
                rows.append(row)
            log(f"clean {partition} seed {seed} done")
    return rows


def attack_table(cohort, args, cfg, log):
    rows = []
    num_faulty = int(round(args.faulty_frac * args.sites))
    for attack in ATTACKS:
        for seed in range(args.seeds):
            rng = np.random.default_rng([seed, 99])
            faulty = sorted(rng.choice(args.sites, num_faulty, replace=False).tolist())
            data_attack = attack if attack in DATA_ATTACKS else None
            sites = build_federation(cohort, args.sites, "dirichlet", args.alpha, seed, faulty=faulty,
                                     data_attack=data_attack)
            root = sample_split(pool([s.val for s in sites]), args.root_size, rng)
            for name in RULES:
                out = run_federated(sites, make_rule(name, num_faulty, args.sites), cfg, faulty=faulty,
                                    update_attack=None if data_attack else attack, seed=seed,
                                    root=root if name == "fltrust" else None)
                row = {"attack": attack, "rule": name, "seed": seed, "faulty": faulty, **keep(out["final"])}
                if name == "fedtrustx":
                    report = trust_report(out, faulty, sites)
                    honest = [s.site_id for s in sites if s.site_id not in faulty]
                    shares = report["weight_share"]
                    row["trust"] = {
                        "precision": report["ever"]["precision"], "recall": report["ever"]["recall"],
                        "honest_ever_quarantined": report["ever"]["honest_quarantined_rate"],
                        "mean_rounds_to_quarantine": report["mean_rounds_to_quarantine"],
                        "rounds_with_evidence": float(np.mean([not r["skipped"] for r in out["audit"]])),
                        "honest_weight_over_sample_share": float(np.mean(
                            [shares[c]["weight_share"] / shares[c]["sample_share"] for c in honest if c in shares])),
                    }
                rows.append(row)
        log(f"attack {attack} done")
    return rows


def cell(values, digits=3):
    values = np.asarray(values, dtype=np.float64)
    good = values[np.isfinite(values)]
    if len(good) == 0:
        return "no value"
    text = f"{good.mean():.{digits}f} ± {good.std():.{digits}f}"
    return text if len(good) == len(values) else f"{text} ({len(values) - len(good)} of {len(values)} runs without a value)"


def table(header, body):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in body])


def summarise(results, cohort_note, args):
    parts = [f"# Results\n\n{cohort_note}\n\nSettings: {args.sites} sites, {args.rounds} rounds, "
             f"{args.local_epochs} local epochs, batch {args.batch_size}, learning rate {args.lr}, "
             f"{args.seeds} seeds. Cells are mean ± standard deviation over the seeds."]
    clean = results.get("clean")
    if clean:
        body = []
        for method in ("centralized", "local_only", "fedavg", "fedprox", "fedtrustx"):
            row = [method]
            for partition in ("iid", "dirichlet_0.1"):
                picked = [r for r in clean if r["method"] == method and r["partition"] == partition]
                row += [cell([r["auc"] for r in picked]), cell([r["f1"] for r in picked]),
                        cell([r["days_mae"] for r in picked], 2)]
            body.append(row)
        parts.append("## No faulty sites\n\n" + table(
            ["method", "IID AUC", "IID F1", "IID MAE days", "Dir 0.1 AUC", "Dir 0.1 F1", "Dir 0.1 MAE days"], body))
    attack = results.get("attack")
    if attack:
        body = [[rule] + [cell([r["auc"] for r in attack if r["rule"] == rule and r["attack"] == a]) for a in ATTACKS]
                for rule in RULES]
        parts.append(f"## Delayed-recovery AUC with {args.faulty_frac:.0%} faulty sites, Dirichlet {args.alpha}\n\n"
                     + table(["rule"] + list(ATTACKS), body))
        body = []
        for a in ATTACKS:
            trust = [r["trust"] for r in attack if r["rule"] == "fedtrustx" and r["attack"] == a]
            body.append([a] + [cell([t[k] for t in trust], 2) for k in
                               ("rounds_with_evidence", "precision", "recall", "honest_ever_quarantined",
                                "mean_rounds_to_quarantine", "honest_weight_over_sample_share")])
        parts.append("## What FedTrustX did in those runs\n\n"
                     "Rounds with evidence are the rounds in which at least half of the sites agreed with the"
                     " others, so trust was used; in the other rounds the server took a median step."
                     " No value means nothing was quarantined.\n\n" + table(
            ["fault", "rounds with evidence", "quarantine precision", "quarantine recall",
             "honest sites ever quarantined", "rounds to quarantine", "honest weight share / sample share"], body))
    return "\n\n".join(parts) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cohort", help="npz file written by fedtrustx.data.save_cohort; default is the synthetic cohort")
    p.add_argument("--n", type=int, default=4000, help="size of the synthetic cohort")
    p.add_argument("--sites", type=int, default=10)
    p.add_argument("--rounds", type=int, default=100)
    p.add_argument("--local-epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--prox-mu", type=float, default=0.01)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--faulty-frac", type=float, default=0.3)
    p.add_argument("--alpha", type=float, default=0.5, help="Dirichlet concentration of the attack runs")
    p.add_argument("--root-size", type=int, default=500, help="records in the FLTrust root set")
    p.add_argument("--tables", nargs="+", default=["clean", "attack"], choices=["clean", "attack"])
    p.add_argument("--out", default="results/run")
    p.add_argument("--quick", action="store_true", help="small cohort, 20 rounds, 2 seeds")
    args = p.parse_args()
    if args.quick:
        args.n, args.rounds, args.seeds = min(args.n, 1500), 20, 2

    if args.cohort:
        cohort = load_cohort(args.cohort)
        note = f"Cohort: {args.cohort} ({len(cohort)} records)."
    else:
        cohort = make_synthetic_cohort(n=args.n, seed=0)
        note = f"Cohort: synthetic, {len(cohort)} made-up records."
    if cohort.synthetic:
        note += (" The data are generated by invented rules, so these numbers say how the aggregation rules"
                 " behave in a simulation and nothing about real patients.")
    cfg = TrainConfig(rounds=args.rounds, local_epochs=args.local_epochs, batch_size=args.batch_size, lr=args.lr,
                      eval_every=max(args.rounds // 10, 1))
    started = time.time()

    def log(message):
        print(f"[{time.time() - started:6.0f}s] {message}", flush=True)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    if "clean" in args.tables:
        results["clean"] = clean_table(cohort, args, cfg, log)
    if "attack" in args.tables:
        results["attack"] = attack_table(cohort, args, cfg, log)
    (out_dir / "runs.json").write_text(json.dumps({"args": vars(args), "results": results}, indent=1))
    summary = summarise(results, note, args)
    (out_dir / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
