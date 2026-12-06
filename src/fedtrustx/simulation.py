"""Single-process federated simulation on the NumPy model.

One Python process plays the server and every site in turn. That is enough to
study aggregation rules and it runs on a laptop.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .aggregation import FedTrustX, FLTrust
from .attacks import apply_update_attack, flip_labels, shift_targets
from .data import (CLINICAL_FEATURES, DURATION, TARGETS, apply_shift, bounds, partition_dirichlet,
                   partition_iid, partition_quantity_skew, scale_with_bounds, site_shifts,
                   split_by_patient, unscale)
from .metrics import binary_metrics, quarantine_metrics, regression_metrics, rounds_to_quarantine, weight_share
from .numpy_model import FusionConfig, FusionNet, sgd_train

SHORT_TARGETS = ("bhs", "mrs", "mri", "days")


@dataclass
class Split:
    emb: np.ndarray
    clin: np.ndarray    # clinical inputs scaled to 0-1 with the agreed bounds
    y: np.ndarray       # targets scaled to 0-1
    r: np.ndarray       # delayed-recovery label

    def __len__(self):
        return len(self.r)


@dataclass
class Site:
    site_id: int
    train: Split
    val: Split
    test: Split


@dataclass(frozen=True)
class TrainConfig:
    rounds: int = 100
    local_epochs: int = 2
    batch_size: int = 32
    lr: float = 0.01
    momentum: float = 0.9
    prox_mu: float = 0.0     # > 0 turns local training into FedProx
    eval_every: int = 5


def pool(splits):
    return Split(np.concatenate([s.emb for s in splits]), np.concatenate([s.clin for s in splits]),
                 np.concatenate([s.y for s in splits]), np.concatenate([s.r for s in splits]))


def sample_split(split, size, rng):
    idx = rng.choice(len(split), size=min(size, len(split)), replace=False)
    return Split(split.emb[idx], split.clin[idx], split.y[idx], split.r[idx])


def build_federation(cohort, num_sites=10, partition="iid", alpha=0.5, seed=0, *, faulty=(),
                     data_attack=None, feature_shift=0.0, min_site_size=30):
    """Divide a cohort among sites and split each site by patient into train, validation and test.

    partition: iid, dirichlet (label skew over severity x delayed class) or quantity.
    faulty + data_attack (label_flip or target_shift) poison the training split of those sites.
    feature_shift > 0 gives every site its own gain and bias on the image embedding.
    """
    rng = np.random.default_rng(seed)
    if partition == "iid":
        parts = partition_iid(len(cohort), num_sites, rng)
    elif partition == "dirichlet":
        parts = partition_dirichlet(cohort.strata(), num_sites, alpha, rng, min_site_size)
    elif partition == "quantity":
        parts = partition_quantity_skew(len(cohort), num_sites, alpha, rng, min_site_size)
    else:
        raise ValueError(f"unknown partition: {partition}")
    c_lo, c_hi = bounds(CLINICAL_FEATURES)
    t_lo, t_hi = bounds(TARGETS)
    # The shifts come from their own generator so that the partition and the
    # splits are the same with and without them.
    shifts = site_shifts(num_sites, np.random.default_rng([seed, 7]), feature_shift) if feature_shift > 0 else None
    faulty = set(faulty)
    sites = []
    for k, idx in enumerate(parts):
        part = cohort.subset(idx)

        def make(rows, poison, part=part, k=k):
            targets, delayed = part.targets[rows], part.delayed[rows]
            if poison == "label_flip":
                delayed = flip_labels(delayed)
            elif poison == "target_shift":
                targets = shift_targets(targets, DURATION, 0.5)
            emb = part.embedding[rows]
            if shifts is not None:
                emb = apply_shift(emb, *shifts[k])
            return Split(np.asarray(emb, dtype=np.float64), scale_with_bounds(part.clinical[rows], c_lo, c_hi),
                         scale_with_bounds(targets, t_lo, t_hi), delayed.astype(np.float64))

        train, val, test = split_by_patient(part.patient_id, rng)
        sites.append(Site(k, make(train, data_attack if k in faulty else None), make(val, None), make(test, None)))
    return sites


def default_model(sites, **overrides):
    first = sites[0].train
    return FusionNet(FusionConfig(embedding_dim=first.emb.shape[1], clinical_dim=first.clin.shape[1], **overrides))


def evaluate(net, theta, split):
    """Delayed-recovery metrics plus regression metrics in raw units (scores, days)."""
    if not np.all(np.isfinite(theta)):
        return {"diverged": True}
    reg, prob = net.predict(theta, split.emb, split.clin)
    out = binary_metrics(split.r, prob)
    lo, hi = bounds(TARGETS)
    truth, pred = unscale(split.y, lo, hi), unscale(np.clip(reg, 0.0, 1.0), lo, hi)
    for j, name in enumerate(SHORT_TARGETS):
        for key, value in regression_metrics(truth[:, j], pred[:, j]).items():
            out[f"{name}_{key}"] = value
    out["diverged"] = False
    return out


def local_update(net, theta, split, cfg, rng):
    new = sgd_train(net, theta, split.emb, split.clin, split.y, split.r, epochs=cfg.local_epochs,
                    batch_size=cfg.batch_size, lr=cfg.lr, momentum=cfg.momentum, rng=rng,
                    prox_mu=cfg.prox_mu, anchor=theta)
    return new - theta


def run_federated(sites, rule, cfg=TrainConfig(), *, net=None, faulty=(), update_attack=None, seed=0,
                  root=None, evidence_groups=None, on_eval=None):
    """Train with the given aggregation rule and return the history and the audit log.

    faulty + update_attack (noise, sign_flip, scaling, alie) corrupt what those sites send.
    root is the clean split FLTrust trains its reference update on.
    evidence_groups restricts the FedTrustX evidence, for example ("trunk", "heads").
    on_eval, if given, is called with every evaluation row as soon as it is computed.
    """
    net = net or default_model(sites)
    theta = net.init(seed)
    rng = np.random.default_rng([seed, 1])
    ids = [s.site_id for s in sites]
    counts = [len(s.train) for s in sites]
    faulty_rows = [i for i, s in enumerate(sites) if s.site_id in set(faulty)]
    test = pool([s.test for s in sites])
    context = {}
    if isinstance(rule, FedTrustX) and evidence_groups:
        context["evidence_mask"] = net.mask(evidence_groups)
    history, server_seconds = [], 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        for t in range(1, cfg.rounds + 1):
            deltas = np.stack([local_update(net, theta, s.train, cfg, rng) for s in sites])
            deltas = apply_update_attack(update_attack, deltas, faulty_rows, rng)
            if isinstance(rule, FLTrust):
                if root is None:
                    raise ValueError("FLTrust needs a root split")
                context["root_update"] = local_update(net, theta, root, cfg, rng)
            started = time.perf_counter()
            result = rule.aggregate(deltas, counts, ids, **context)
            server_seconds += time.perf_counter() - started
            theta = theta + result.delta
            diverged = not np.all(np.isfinite(theta))
            if t % cfg.eval_every == 0 or t == cfg.rounds or diverged:
                row = evaluate(net, theta, test)
                row.update(round=t, skipped=result.skipped,
                           quarantined=sorted(getattr(rule, "quarantined", ())))
                history.append(row)
                if on_eval is not None:
                    on_eval(row)
            if diverged:
                break
    audit = list(getattr(rule, "audit", []))
    return {
        "theta": theta,
        "history": history,
        "final": history[-1],
        "per_site": [evaluate(net, theta, s.test) for s in sites],
        "audit": audit,
        "quarantined": sorted(getattr(rule, "quarantined", ())),
        "num_params": net.num_params,
        "mb_per_site_per_round": 2 * net.num_params * 4 / 1e6,   # model down + update up, 32-bit
        "server_seconds_per_round": server_seconds / max(len(history) and history[-1]["round"], 1),
    }


def trust_report(result, faulty, sites):
    """Quarantine quality and weight shares of a FedTrustX run."""
    ids = [s.site_id for s in sites]
    audit = result["audit"]
    ever = {row["client"] for row in audit if row.get("quarantined")}
    first = rounds_to_quarantine(audit, faulty)
    reached = [r for r in first.values() if r is not None]
    return {
        "final": quarantine_metrics(result["quarantined"], faulty, ids),
        "ever": quarantine_metrics(ever, faulty, ids),
        "rounds_to_quarantine": first,
        "mean_rounds_to_quarantine": float(np.mean(reached)) if reached else float("nan"),
        "weight_share": weight_share(audit, {s.site_id: len(s.train) for s in sites}),
    }


def run_centralized(sites, cfg=TrainConfig(), *, net=None, seed=0, epochs=None):
    """Pool every site's training data and train one model: the upper reference."""
    net = net or default_model(sites)
    train = pool([s.train for s in sites])
    theta = sgd_train(net, net.init(seed), train.emb, train.clin, train.y, train.r,
                      epochs=epochs or cfg.rounds * cfg.local_epochs, batch_size=cfg.batch_size,
                      lr=cfg.lr, momentum=cfg.momentum, rng=np.random.default_rng([seed, 2]))
    return {"theta": theta, "final": evaluate(net, theta, pool([s.test for s in sites]))}


def run_local_only(sites, cfg=TrainConfig(), *, net=None, seed=0, epochs=None):
    """Every site trains alone on its own data and is tested on its own patients."""
    net = net or default_model(sites)
    per_site, sizes = [], []
    for s in sites:
        theta = sgd_train(net, net.init(seed), s.train.emb, s.train.clin, s.train.y, s.train.r,
                          epochs=epochs or cfg.rounds * cfg.local_epochs, batch_size=cfg.batch_size,
                          lr=cfg.lr, momentum=cfg.momentum, rng=np.random.default_rng([seed, 3, s.site_id]))
        per_site.append(evaluate(net, theta, s.test))
        sizes.append(len(s.test))
    sizes = np.asarray(sizes, dtype=np.float64)
    final = {}
    for key in per_site[0]:
        if key == "diverged":
            continue
        values = np.array([m[key] for m in per_site], dtype=np.float64)
        seen = np.isfinite(values)
        final[key] = float((values[seen] * sizes[seen]).sum() / sizes[seen].sum()) if seen.any() else float("nan")
    final["diverged"] = False
    return {"final": final, "per_site": per_site}
