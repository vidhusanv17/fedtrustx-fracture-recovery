"""Faults a site can show.

Update-level faults change what a site sends. Data-level faults change the
site's training data, and the site then trains honestly on the bad data.
"""
from __future__ import annotations

from statistics import NormalDist

import numpy as np

UPDATE_ATTACKS = ("noise", "sign_flip", "scaling", "alie")
DATA_ATTACKS = ("label_flip", "target_shift")
ATTACKS = DATA_ATTACKS + UPDATE_ATTACKS


def add_noise(update, rng, scale=5.0):
    """Add Gaussian noise whose expected norm is scale times the update's norm."""
    u = np.asarray(update, dtype=np.float64)
    norm = float(np.linalg.norm(u)) or 1.0
    return u + rng.normal(0.0, scale * norm / np.sqrt(u.size), size=u.shape)


def sign_flip(update):
    return -np.asarray(update)


def scale_update(update, factor=10.0):
    return factor * np.asarray(update)


def alie(colluder_updates, num_clients):
    """A-little-is-enough attack (Baruch et al., 2019).

    The colluding sites look at the updates they would have sent honestly and
    all send mean - z * std per coordinate. z is chosen so that the shifted
    value still looks like a majority value to the server. With one colluder
    the std is zero and the attack changes nothing.
    Returns the malicious update and z.
    """
    u = np.asarray(colluder_updates, dtype=np.float64)
    m, n = len(u), int(num_clients)
    if m == 0 or m >= n:
        raise ValueError("need at least one colluder and one honest client")
    supporters = n // 2 + 1 - m
    p = (n - m - supporters) / (n - m)
    z = NormalDist().inv_cdf(min(max(p, 1e-6), 1.0 - 1e-6))
    return u.mean(axis=0) - z * u.std(axis=0), z


def apply_update_attack(name, updates, faulty, rng, *, noise_scale=5.0, scale_factor=10.0):
    """Return a copy of updates in which the rows listed in faulty are attacked.

    Data-level attack names and None leave the updates unchanged, because those
    faults were already applied to the training data.
    """
    u = np.array(updates, copy=True)
    if not np.issubdtype(u.dtype, np.floating):
        u = u.astype(np.float64)
    faulty = [int(i) for i in faulty]
    if name in (None, "none") or name in DATA_ATTACKS or not faulty:
        return u
    if name == "noise":
        for i in faulty:
            u[i] = add_noise(u[i], rng, noise_scale)
    elif name == "sign_flip":
        u[faulty] = -u[faulty]
    elif name == "scaling":
        u[faulty] = scale_factor * u[faulty]
    elif name == "alie":
        bad, _ = alie(u[faulty], len(u))
        u[faulty] = bad
    else:
        raise ValueError(f"unknown attack: {name}")
    return u


def flip_labels(delayed):
    """Label flip on the binary delayed-recovery label."""
    return 1 - np.asarray(delayed)


def shift_targets(targets, column, factor=0.5):
    """Multiply one regression target (for example recovery duration) by factor."""
    t = np.array(targets, dtype=np.float64, copy=True)
    t[:, column] *= factor
    return t
