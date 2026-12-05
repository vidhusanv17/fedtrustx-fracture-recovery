from statistics import NormalDist

import numpy as np
import pytest

from fedtrustx.attacks import add_noise, alie, apply_update_attack, flip_labels, shift_targets


def updates(k=10, d=300, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=d) + 0.3 * rng.normal(size=(k, d))


def test_honest_rows_are_never_touched():
    u = updates()
    for name in ("noise", "sign_flip", "scaling", "alie"):
        out = apply_update_attack(name, u, [1, 4], np.random.default_rng(1))
        honest = [i for i in range(10) if i not in (1, 4)]
        assert np.array_equal(out[honest], u[honest]), name
        assert not np.allclose(out[[1, 4]], u[[1, 4]]), name


def test_sign_flip_and_scaling():
    u = updates()
    assert np.allclose(apply_update_attack("sign_flip", u, [0], None)[0], -u[0])
    assert np.allclose(apply_update_attack("scaling", u, [0], None, scale_factor=10)[0], 10 * u[0])


def test_noise_has_the_requested_size():
    u = updates(d=20000)[0]
    noisy = add_noise(u, np.random.default_rng(2), scale=5.0)
    assert np.linalg.norm(noisy - u) / np.linalg.norm(u) == pytest.approx(5.0, rel=0.05)


def test_alie_matches_the_published_formula():
    u = updates()
    bad, z = alie(u[:3], num_clients=10)
    assert z == pytest.approx(NormalDist().inv_cdf(4 / 7))
    assert np.allclose(bad, u[:3].mean(axis=0) - z * u[:3].std(axis=0))
    out = apply_update_attack("alie", u, [0, 1, 2], None)
    assert np.allclose(out[0], out[1]) and np.allclose(out[1], out[2])
    alone, _ = alie(u[:1], num_clients=10)
    assert np.allclose(alone, u[0])


def test_data_attacks_and_none_leave_updates_alone():
    u = updates()
    for name in (None, "none", "label_flip", "target_shift"):
        assert np.array_equal(apply_update_attack(name, u, [0], None), u)
    with pytest.raises(ValueError):
        apply_update_attack("unknown", u, [0], None)


def test_label_flip_and_target_shift():
    assert flip_labels(np.array([0, 1, 1])).tolist() == [1, 0, 0]
    t = np.array([[1.0, 2.0, 3.0, 80.0]])
    assert shift_targets(t, 3).tolist() == [[1.0, 2.0, 3.0, 40.0]]
    assert t[0, 3] == 80.0
