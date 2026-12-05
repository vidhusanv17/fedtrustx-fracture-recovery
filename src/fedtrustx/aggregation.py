"""Server-side aggregation rules.

Every rule receives the updates of one round as a (clients, parameters) array.
Row k is theta_k - theta_global for client k. The rule returns the step the
server adds to the global model.

FedTrustX is the rule this project is about. The others are the baselines it
is compared against.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np


@dataclass
class RoundResult:
    """What a rule returns for one round."""

    delta: np.ndarray                 # step added to the global model
    weights: np.ndarray               # share of each client in the step
    skipped: bool = False             # True when the server kept the current model
    records: list = field(default_factory=list)   # per-client audit rows (FedTrustX)
    info: dict = field(default_factory=dict)


def sanitize(updates):
    """Return the updates as a float matrix and a mask of rows that are finite.

    A row with NaN or infinity is replaced by zeros, so one broken or hostile
    client cannot turn the whole aggregate into NaN.
    """
    u = np.asarray(updates)
    if not np.issubdtype(u.dtype, np.floating):
        u = u.astype(np.float64)
    if u.ndim != 2 or u.shape[0] == 0 or u.shape[1] == 0:
        raise ValueError("updates must be a non-empty (clients, parameters) array")
    finite = np.isfinite(u).all(axis=1)
    if not finite.all():
        u = u.copy()
        u[~finite] = 0.0
    return u, finite


def row_norms(u):
    return np.sqrt(np.einsum("ij,ij->i", u, u, dtype=np.float64))


def leave_one_out_cosines(u):
    """Cosine of every row with the coordinate-wise median of the other rows.

    Comparing a client with a median that contains its own update flatters it:
    even pure noise correlates with a median it helped to form. Leaving the
    client out removes that. One sort per coordinate gives all the medians.
    """
    k = len(u)
    norms = row_norms(u)
    cosine = np.zeros(k)
    if k < 2:
        return cosine + 1.0
    order = np.argsort(u, axis=0, kind="stable")
    ordered = np.take_along_axis(u, order, axis=0)
    ranks = np.empty(order.shape, dtype=np.int32)
    np.put_along_axis(ranks, order, np.arange(k, dtype=np.int32)[:, None], axis=0)
    del order
    h = k // 2
    for i in range(k):
        r = ranks[i]
        if k % 2 == 0:       # k - 1 values remain: the middle one
            ref = np.where(r < h, ordered[h], ordered[h - 1])
        else:                # an even number remains: mean of the two middle ones
            ref = np.where(r < h, ordered[h] + ordered[h + 1],
                           np.where(r == h, ordered[h - 1] + ordered[h + 1], ordered[h - 1] + ordered[h])) * 0.5
        ref_norm = float(np.sqrt(np.dot(ref, ref)))
        if norms[i] > 0 and ref_norm > 0:
            cosine[i] = float(np.dot(u[i], ref)) / (norms[i] * ref_norm)
    return np.clip(cosine, -1.0, 1.0)


def peer_cosines(u):
    """For every row, the median of its cosine similarities with the other rows.

    No client is compared with itself, the size of an update does not matter,
    and a group of colluding clients cannot lift its own value: as long as the
    group is a minority, the median is set by the other clients.
    Only the K x K matrix of inner products is needed.
    """
    k = len(u)
    if k < 2:
        return np.ones(k)
    gram = (u @ u.T).astype(np.float64)
    norms = np.sqrt(np.maximum(np.diag(gram), 0.0))
    ok = norms > 0
    scale = np.where(ok, norms, 1.0)
    pairwise = np.clip(gram / np.outer(scale, scale), -1.0, 1.0)
    pairwise[~ok, :] = 0.0
    pairwise[:, ~ok] = 0.0
    others = pairwise[~np.eye(k, dtype=bool)].reshape(k, k - 1)
    return np.median(others, axis=1)


def _sample_weights(num_examples, k, n_max=None):
    if num_examples is None:
        n = np.ones(k, dtype=np.float64)
    else:
        n = np.asarray(num_examples, dtype=np.float64)
        if n.shape != (k,) or np.any(n <= 0) or not np.all(np.isfinite(n)):
            raise ValueError("num_examples must hold one positive count per client")
    if n_max is not None:
        n = np.minimum(n, float(n_max))
    return n


class FedAvg:
    """Sample-weighted mean (McMahan et al., 2017)."""

    name = "fedavg"

    def aggregate(self, updates, num_examples=None, client_ids=None, **context):
        u, _ = sanitize(updates)
        w = _sample_weights(num_examples, len(u))
        w = w / w.sum()
        return RoundResult(delta=w @ u, weights=w)


class CoordinateMedian:
    """Coordinate-wise median (Yin et al., 2018)."""

    name = "median"

    def aggregate(self, updates, num_examples=None, client_ids=None, **context):
        u, _ = sanitize(updates)
        return RoundResult(delta=np.median(u, axis=0), weights=np.zeros(len(u)))


class TrimmedMean:
    """Coordinate-wise trimmed mean (Yin et al., 2018).

    trim_ratio is the share of clients dropped at each end of every coordinate.
    """

    name = "trimmed_mean"

    def __init__(self, trim_ratio=0.2):
        if not 0.0 <= trim_ratio < 0.5:
            raise ValueError("trim_ratio must be in [0, 0.5)")
        self.trim_ratio = float(trim_ratio)

    def aggregate(self, updates, num_examples=None, client_ids=None, **context):
        u, _ = sanitize(updates)
        n = len(u)
        k = int(np.floor(self.trim_ratio * n))
        if 2 * k >= n:
            raise ValueError("trim_ratio removes every client")
        ordered = np.sort(u, axis=0)
        return RoundResult(delta=ordered[k:n - k].mean(axis=0), weights=np.zeros(n),
                           info={"trimmed_each_side": k})


class MultiKrum:
    """Krum and Multi-Krum (Blanchard et al., 2017).

    Each update is scored by the summed squared distance to its
    n - f - 2 nearest neighbours. The num_selected updates with the lowest
    score are averaged; num_selected = 1 gives plain Krum.
    """

    name = "multi_krum"

    def __init__(self, num_byzantine, num_selected=None):
        if num_byzantine < 0:
            raise ValueError("num_byzantine must be non-negative")
        self.num_byzantine = int(num_byzantine)
        self.num_selected = num_selected

    def aggregate(self, updates, num_examples=None, client_ids=None, **context):
        u, _ = sanitize(updates)
        n, f = len(u), self.num_byzantine
        sq = np.einsum("ij,ij->i", u, u, dtype=np.float64)
        d2 = sq[:, None] + sq[None, :] - 2.0 * (u @ u.T)
        d2 = np.maximum(d2, 0.0)
        np.fill_diagonal(d2, np.inf)
        neighbours = min(max(n - f - 2, 1), n - 1) if n > 1 else 0
        scores = np.sort(d2, axis=1)[:, :neighbours].sum(axis=1) if neighbours else np.zeros(n)
        m = self.num_selected if self.num_selected is not None else max(n - f, 1)
        m = int(min(max(m, 1), n))
        chosen = np.argsort(scores, kind="stable")[:m]
        w = np.zeros(n)
        w[chosen] = 1.0 / m
        # Krum's guarantee needs n >= 2f + 3; the rule still runs without it.
        return RoundResult(delta=u[chosen].mean(axis=0), weights=w,
                           info={"selected": chosen.tolist(), "guarantee_holds": n >= 2 * f + 3})


class FLTrust:
    """FLTrust (Cao et al., 2021).

    Needs root_update: the update the server computes itself on a small clean
    dataset. Each client is weighted by the ReLU of its cosine similarity to
    that update, and its update is rescaled to the root update's norm.
    """

    name = "fltrust"

    def aggregate(self, updates, num_examples=None, client_ids=None, *, root_update=None, **context):
        if root_update is None:
            raise ValueError("FLTrust needs root_update")
        u, _ = sanitize(updates)
        g0 = np.asarray(root_update, dtype=np.float64)
        n0 = float(np.linalg.norm(g0))
        norms = row_norms(u)
        ok = norms > 0
        if n0 == 0.0 or not ok.any():
            return RoundResult(delta=np.zeros(u.shape[1]), weights=np.zeros(len(u)), skipped=True)
        cos = np.zeros(len(u))
        cos[ok] = (u[ok] @ g0) / (norms[ok] * n0)
        trust = np.maximum(cos, 0.0)
        total = trust.sum()
        if total <= 0.0:
            return RoundResult(delta=np.zeros(u.shape[1]), weights=np.zeros(len(u)), skipped=True)
        scale = np.zeros(len(u))
        scale[ok] = n0 / norms[ok]
        w = trust / total
        return RoundResult(delta=(w * scale) @ u, weights=w, info={"trust": trust.tolist()})


@dataclass(frozen=True)
class FedTrustXConfig:
    """Settings of FedTrustX.

    The defaults were chosen in simulation on the synthetic cohort, where the
    first draft of the rule (reference="median", beta_down=0.6, w_mag=0.4)
    quarantined most honest sites. See the README for what was measured.
    """

    w_dir: float = 1.0            # weight of the direction evidence
    w_mag: float = 0.0            # weight of the magnitude evidence (0 = off; clipping handles size)
    eps: float = 1e-3             # floor of every evidence term
    beta_up: float = 0.9          # memory when the score is at or above the reputation
    beta_down: float = 0.9        # memory when the score is below it (lower = falls faster)
    theta_q: float = 0.3          # quarantine below this reputation
    theta_r: float = 0.6          # release at or above this reputation
    server_lr: float = 1.0
    n_max: float | None = None    # cap on the sample count a client can claim
    clip: bool = True             # clip update norms to the round median
    reference: str = "peers"      # what a client is compared with: peers, loo_median or median
    fallback: str = "median"      # round without a shared direction: median (robust step) or skip
    extra_weights: Mapping[str, float] = field(default_factory=dict)   # optional evidence terms

    def __post_init__(self):
        if self.w_dir <= 0 or self.w_mag < 0:
            raise ValueError("w_dir must be positive and w_mag non-negative")
        if not 0.0 < self.eps < 1.0:
            raise ValueError("eps must be in (0, 1)")
        if not 0.0 <= self.beta_down <= self.beta_up < 1.0:
            raise ValueError("need 0 <= beta_down <= beta_up < 1")
        if not 0.0 < self.theta_q < self.theta_r <= 1.0:
            raise ValueError("need 0 < theta_q < theta_r <= 1")
        if self.reference not in ("peers", "loo_median", "median"):
            raise ValueError("reference must be peers, loo_median or median")
        if self.fallback not in ("median", "skip"):
            raise ValueError("fallback must be median or skip")
        if any(v < 0 for v in self.extra_weights.values()):
            raise ValueError("extra evidence weights must be non-negative")


class FedTrustX:
    """Trust-aware aggregation.

    Per round: score every update by how well its direction agrees with the
    other clients (and optionally by its size), fold the score into a
    reputation, quarantine clients whose reputation is low, clip the remaining
    updates to the median norm and average them in proportion to trust.
    When fewer than half of the clients agree with the rest there is nothing
    to base trust on; the server then takes a coordinate-wise median step and
    leaves the reputations alone. Every decision is written to self.audit.
    """

    name = "fedtrustx"

    def __init__(self, config: FedTrustXConfig | None = None):
        self.config = config or FedTrustXConfig()
        self.reputation: dict = {}
        self.quarantined: set = set()
        self.audit: list = []
        self.round = 0

    def _weights(self, terms):
        cfg = self.config
        raw = {"dir": cfg.w_dir, "mag": cfg.w_mag}
        raw.update({k: float(v) for k, v in cfg.extra_weights.items()})
        used = {k: raw[k] for k in terms if raw.get(k, 0.0) > 0.0}
        total = sum(used.values())
        return {k: v / total for k, v in used.items()}

    def aggregate(self, updates, num_examples=None, client_ids: Sequence | None = None, *,
                  evidence_mask=None, extra_evidence: Mapping[str, Sequence[float]] | None = None,
                  **context):
        cfg = self.config
        self.round += 1
        u, finite = sanitize(updates)
        k = len(u)
        ids = list(client_ids) if client_ids is not None else list(range(k))
        if len(ids) != k or len(set(ids)) != k:
            raise ValueError("client_ids must be unique, one per update")
        n = _sample_weights(num_examples, k, cfg.n_max)

        # Evidence can be restricted to part of the parameter vector.
        ev = u if evidence_mask is None else u[:, evidence_mask]
        ev_norms = row_norms(ev)
        full_norms = row_norms(u)
        if cfg.reference == "peers":
            cosine = peer_cosines(ev)
        elif cfg.reference == "loo_median":
            cosine = leave_one_out_cosines(ev)
        else:
            median = np.median(ev, axis=0)
            m_norm = float(np.linalg.norm(median))
            cosine = np.zeros(k)
            ok = ev_norms > 0
            if m_norm > 0 and ok.any():
                cosine[ok] = np.clip((ev[ok] @ median) / (ev_norms[ok] * m_norm), -1.0, 1.0)
        agree = np.maximum(cosine, 0.0)
        med_agree = float(np.median(agree))
        c_ev = float(np.median(ev_norms))
        c_full = float(np.median(full_norms))

        if med_agree <= 0.0 or c_ev <= 0.0 or c_full <= 0.0:
            # The clients share no direction this round, so there is no
            # evidence to trust anyone on. Reputations and the quarantine set
            # stay as they are. The model either stays too (fallback="skip")
            # or takes a coordinate-wise median step over the clipped updates
            # of the clients that are not quarantined.
            active = np.array([cid not in self.quarantined for cid in ids])
            delta = np.zeros(u.shape[1])
            moved = False
            if cfg.fallback == "median" and active.any():
                kept = u[active]
                if cfg.clip and c_full > 0.0:
                    kept = kept * np.minimum(1.0, c_full / np.maximum(full_norms[active], 1e-300))[:, None]
                delta = cfg.server_lr * np.median(kept, axis=0)
                moved = True
            records = [{"round": self.round, "client": ids[i], "skipped": True, "finite": bool(finite[i]),
                        "cosine": float(cosine[i]), "reputation": self.reputation.get(ids[i], 1.0),
                        "weight": 0.0, "quarantined": ids[i] in self.quarantined} for i in range(k)]
            self.audit.extend(records)
            return RoundResult(delta=delta, weights=np.zeros(k), skipped=not moved, records=records,
                               info={"fallback": cfg.fallback, "clip_norm": c_full, "median_agreement": med_agree})

        rho = ev_norms / c_ev
        s_mag = np.zeros(k)
        pos = rho > 0
        s_mag[pos] = np.minimum(rho[pos], 1.0 / rho[pos])
        evidence = {"dir": np.minimum(1.0, agree / med_agree), "mag": s_mag}
        for name, values in (extra_evidence or {}).items():
            if cfg.extra_weights.get(name, 0.0) <= 0.0:
                raise ValueError(f"extra evidence {name!r} has no weight in extra_weights")
            v = np.asarray(values, dtype=np.float64)
            if v.shape != (k,):
                raise ValueError(f"extra evidence {name!r} needs one value per client")
            evidence[name] = np.clip(v, 0.0, 1.0)

        w_e = self._weights(evidence.keys())
        logs = {e: np.log(np.maximum(evidence[e], cfg.eps)) for e in w_e}
        log_score = sum(w_e[e] * logs[e] for e in w_e)
        score = np.exp(log_score)
        # log(score) is linear in the log-evidence, so its Shapley attribution
        # is exact: weight times the distance from the round average.
        attribution = {e: w_e[e] * (logs[e] - logs[e].mean()) for e in w_e}

        rep = np.empty(k)
        active = np.empty(k, dtype=bool)
        for i, cid in enumerate(ids):
            previous = self.reputation.get(cid, 1.0)
            beta = cfg.beta_up if score[i] >= previous else cfg.beta_down
            rep[i] = beta * previous + (1.0 - beta) * score[i]
            self.reputation[cid] = float(rep[i])
            if cid in self.quarantined:
                if rep[i] >= cfg.theta_r:
                    self.quarantined.discard(cid)
            elif rep[i] < cfg.theta_q:
                self.quarantined.add(cid)
            active[i] = cid not in self.quarantined

        trust = np.minimum(rep, score)
        clip = np.ones(k)
        if cfg.clip:
            big = full_norms > c_full
            clip[big] = c_full / full_norms[big]
        raw = np.where(active, n * trust, 0.0)
        total = raw.sum()
        if total > 0.0:
            weights = raw / total
            delta = cfg.server_lr * ((weights * clip) @ u)
            skipped = False
        else:
            weights = np.zeros(k)
            delta = np.zeros(u.shape[1])
            skipped = True

        records = []
        for i, cid in enumerate(ids):
            records.append({
                "round": self.round, "client": cid, "skipped": False, "finite": bool(finite[i]),
                "cosine": float(cosine[i]), "norm_ratio": float(rho[i]),
                "evidence": {e: float(evidence[e][i]) for e in w_e},
                "score": float(score[i]), "reputation": float(rep[i]), "trust": float(trust[i]),
                "weight": float(weights[i]), "quarantined": not bool(active[i]),
                "attribution": {e: float(attribution[e][i]) for e in w_e},
            })
        self.audit.extend(records)
        return RoundResult(delta=delta, weights=weights, skipped=skipped, records=records,
                           info={"clip_norm": c_full, "median_agreement": med_agree})


def build_rule(name: str, **params):
    """Create a rule by name: fedavg, median, trimmed_mean, krum, multi_krum, fltrust, fedtrustx."""
    key = name.lower().replace("-", "_")
    if key == "fedavg":
        return FedAvg()
    if key == "median":
        return CoordinateMedian()
    if key == "trimmed_mean":
        return TrimmedMean(**params)
    if key == "krum":
        return MultiKrum(num_selected=1, **params)
    if key == "multi_krum":
        return MultiKrum(**params)
    if key == "fltrust":
        return FLTrust()
    if key == "fedtrustx":
        return FedTrustX(FedTrustXConfig(**params))
    raise ValueError(f"unknown aggregation rule: {name}")
