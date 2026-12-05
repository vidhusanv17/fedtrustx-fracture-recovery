"""Data handling: feature bounds, a synthetic cohort, site partitions and splits."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Feature:
    name: str
    lower: float
    upper: float
    unit: str = ""


# Clinical inputs with the bounds every site scales against. The bounds are
# fixed when the federation is set up, so no site has to reveal its own
# minimum or maximum. These are working values, to be agreed with clinicians.
CLINICAL_FEATURES = (
    Feature("age", 18, 90, "years"),
    Feature("sex", 0, 1, "0 female, 1 male"),
    Feature("smoking", 0, 1, "0 no, 1 yes"),
    Feature("pain_score", 0, 10, "visual analogue scale"),
    Feature("rom_score", 0, 100, "range of motion, percent of normal"),
    Feature("muscle_strength", 0, 5, "MRC grade"),
    Feature("tug_seconds", 5, 60, "Timed Up and Go"),
    Feature("adherence_pct", 0, 100, "physiotherapy sessions attended"),
    Feature("protein_g", 20, 150, "per day"),
    Feature("calories_kcal", 1000, 3500, "per day"),
    Feature("weight_kg", 35, 130),
    Feature("fracture_displacement", 0, 30, "mm"),
)

TARGETS = (
    Feature("bone_healing_score", 0, 100),
    Feature("muscle_recovery_score", 0, 100),
    Feature("mobility_recovery_index", 0, 100),
    Feature("days_to_independent_mobility", 20, 180, "days"),
)
DURATION = 3   # column of the recovery duration in the targets


def bounds(features):
    return (np.array([f.lower for f in features], dtype=np.float64),
            np.array([f.upper for f in features], dtype=np.float64))


def scale_with_bounds(x, lower, upper):
    """Min-Max scaling against agreed bounds; values outside are clipped."""
    x = np.asarray(x, dtype=np.float64)
    return (np.clip(x, lower, upper) - lower) / (upper - lower)


def unscale(x01, lower, upper):
    return np.asarray(x01, dtype=np.float64) * (upper - lower) + lower


@dataclass
class Cohort:
    """Patient records in raw units."""

    patient_id: np.ndarray   # (n,)
    clinical: np.ndarray     # (n, d) in the order of CLINICAL_FEATURES
    embedding: np.ndarray    # (n, p) output of the image branch, or a stand-in for it
    targets: np.ndarray      # (n, 4) in the order of TARGETS
    delayed: np.ndarray      # (n,) 1 = delayed recovery
    severity: np.ndarray     # (n,) 0 mild, 1 moderate, 2 severe
    synthetic: bool = False

    def __len__(self):
        return len(self.patient_id)

    def subset(self, idx):
        return Cohort(self.patient_id[idx], self.clinical[idx], self.embedding[idx], self.targets[idx],
                      self.delayed[idx], self.severity[idx], self.synthetic)

    def strata(self):
        """Fracture severity crossed with the delayed-recovery class (six groups)."""
        return self.severity.astype(int) * 2 + self.delayed.astype(int)


def save_cohort(cohort, path):
    np.savez_compressed(path, patient_id=cohort.patient_id, clinical=cohort.clinical,
                        embedding=cohort.embedding, targets=cohort.targets, delayed=cohort.delayed,
                        severity=cohort.severity, synthetic=np.array(cohort.synthetic))


def load_cohort(path):
    with np.load(path) as z:
        return Cohort(z["patient_id"], z["clinical"], z["embedding"], z["targets"], z["delayed"],
                      z["severity"], bool(z["synthetic"]) if "synthetic" in z else False)


def make_synthetic_cohort(n=4000, embedding_dim=32, seed=0, delayed_after_days=75.0):
    """Generate a made-up cohort so the pipeline can run without patient data.

    Every relationship below is invented. The cohort has no clinical validity
    and results on it are not results about patients.
    """
    rng = np.random.default_rng(seed)
    severity = rng.choice(3, size=n, p=[0.45, 0.35, 0.20])
    sev = severity / 2.0
    age = np.clip(rng.normal(48, 17, n), 18, 90)
    age_n = (age - 18) / 72
    sex = rng.integers(0, 2, n).astype(np.float64)
    smoking = (rng.random(n) < 0.2).astype(np.float64)
    pain = np.clip(2.5 + 2.5 * severity + rng.normal(0, 1.2, n), 0, 10)
    rom = np.clip(85 - 20 * severity + rng.normal(0, 10, n), 0, 100)
    strength = np.clip(4.4 - 0.6 * severity - 1.2 * age_n + rng.normal(0, 0.6, n), 0, 5)
    tug = np.clip(9 + 6 * severity + 10 * age_n + 2.5 * (5 - strength) + rng.normal(0, 2.5, n), 5, 60)
    adherence = np.clip(100 * rng.beta(5, 2, n), 0, 100)
    weight = np.clip(rng.normal(68, 13, n), 35, 130)
    protein = np.clip(rng.normal(0.95, 0.25, n) * weight, 20, 150)
    calories = np.clip(rng.normal(2100, 350, n), 1000, 3500)
    displacement = np.clip(rng.gamma(2.0, 1.5 + 2.5 * severity), 0, 30)
    clinical = np.column_stack([age, sex, smoking, pain, rom, strength, tug, adherence, protein,
                                calories, weight, displacement])

    ms_n, adh_n = strength / 5, adherence / 100
    tug_n, prot_n = (tug - 5) / 55, (protein - 20) / 130
    days = (40 + 8 * severity + 30 * (1 - adh_n) + 28 * (1 - ms_n) + 16 * tug_n + 8 * age_n
            + 5 * smoking + 12 * sev * (1 - adh_n) + rng.normal(0, 6, n))
    days = np.clip(days, 20, 180)
    bhs = np.clip(96 - 14 * severity - 10 * age_n - 7 * smoking - 8 * (1 - prot_n)
                  - 0.4 * displacement + rng.normal(0, 3, n), 0, 100)
    mrs = np.clip(22 + 48 * ms_n + 22 * adh_n - 5 * severity + rng.normal(0, 3, n), 0, 100)
    mri = np.clip(28 + 28 * (1 - tug_n) + 24 * ms_n + 16 * adh_n - 6 * severity
                  + rng.normal(0, 3, n), 0, 100)
    targets = np.column_stack([bhs, mrs, mri, days])
    delayed = (days > delayed_after_days).astype(np.int64)

    # Stand-in for the image branch: a noisy view of severity and displacement.
    directions = rng.normal(size=(2, embedding_dim))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    seen = np.column_stack([sev + rng.normal(0, 0.15, n), displacement / 30 + rng.normal(0, 0.1, n)])
    embedding = 2.0 * seen @ directions + rng.normal(0, 0.5, (n, embedding_dim))
    return Cohort(np.arange(n), clinical, embedding, targets, delayed, severity, synthetic=True)


def synthetic_radiographs(severity, size=64, seed=0):
    """Toy images for smoke tests: a bright shaft with a dark line that widens with severity."""
    rng = np.random.default_rng(seed)
    n = len(severity)
    img = rng.normal(0.2, 0.05, (n, size, size))
    lo, hi = size // 3, 2 * size // 3
    img[:, :, lo:hi] += 0.5
    for i, s in enumerate(severity):
        row = int(rng.integers(size // 4, 3 * size // 4))
        img[i, row:row + 1 + 2 * int(s), lo:hi] -= 0.45
    img = np.clip(img, 0.0, 1.0).astype(np.float32)
    return np.repeat(img[:, None], 3, axis=1)


def partition_iid(n, k, rng):
    """Split n records evenly and at random among k sites."""
    return [np.sort(p) for p in np.array_split(rng.permutation(n), k)]


def _check_sizes(parts, min_size):
    return min(len(p) for p in parts) >= min_size


def partition_dirichlet(strata, k, alpha, rng, min_size=30, max_tries=500):
    """Label skew: each stratum is spread over the sites with Dirichlet(alpha) shares.

    Small alpha gives sites that hold mostly one or two strata. The draw is
    repeated until every site has at least min_size records.
    """
    strata = np.asarray(strata)
    for _ in range(max_tries):
        parts = [[] for _ in range(k)]
        for s in np.unique(strata):
            idx = rng.permutation(np.flatnonzero(strata == s))
            cuts = (np.cumsum(rng.dirichlet(np.full(k, float(alpha))))[:-1] * len(idx)).astype(int)
            for site, chunk in enumerate(np.split(idx, cuts)):
                parts[site].extend(chunk.tolist())
        if _check_sizes(parts, min_size):
            return [np.sort(np.array(p, dtype=np.int64)) for p in parts]
    raise RuntimeError("no Dirichlet partition with min_size records per site; lower min_size or raise alpha")


def partition_quantity_skew(n, k, alpha, rng, min_size=30, max_tries=500):
    """Quantity skew: same distribution everywhere, site sizes drawn from Dirichlet(alpha)."""
    for _ in range(max_tries):
        cuts = (np.cumsum(rng.dirichlet(np.full(k, float(alpha))))[:-1] * n).astype(int)
        parts = np.split(rng.permutation(n), cuts)
        if _check_sizes(parts, min_size):
            return [np.sort(p) for p in parts]
    raise RuntimeError("no quantity-skew partition with min_size records per site")


def site_shifts(k, rng, strength=0.3):
    """One (gain, bias) pair per site, to imitate scanner differences."""
    gains = 1.0 + strength * rng.uniform(-1, 1, k)
    biases = 0.5 * strength * rng.uniform(-1, 1, k)
    return list(zip(gains.tolist(), biases.tolist()))


def apply_shift(x, gain, bias):
    return gain * np.asarray(x) + bias


def split_by_patient(patient_id, rng, fractions=(0.7, 0.1, 0.2)):
    """Train, validation and test indices; all records of a patient stay in one set."""
    if len(fractions) != 3 or abs(sum(fractions) - 1.0) > 1e-9 or min(fractions) < 0:
        raise ValueError("fractions must be three non-negative numbers that sum to 1")
    patient_id = np.asarray(patient_id)
    ids = rng.permutation(np.unique(patient_id))
    n_train = int(round(fractions[0] * len(ids)))
    n_val = int(round(fractions[1] * len(ids)))
    groups = (ids[:n_train], ids[n_train:n_train + n_val], ids[n_train + n_val:])
    return tuple(np.flatnonzero(np.isin(patient_id, g)) for g in groups)
