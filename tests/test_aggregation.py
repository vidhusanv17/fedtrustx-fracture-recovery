import numpy as np
import pytest

from fedtrustx.aggregation import (CoordinateMedian, FedAvg, FedTrustX, FedTrustXConfig, FLTrust,
                                   MultiKrum, TrimmedMean, build_rule, leave_one_out_cosines, peer_cosines,
                                   sanitize)

D = 200
# The settings of the first draft of the rule: direction and magnitude evidence,
# and a reputation that falls faster than it recovers.
DRAFT = FedTrustXConfig(w_dir=0.6, w_mag=0.4, beta_down=0.6)


def honest_updates(rng, k=10, spread=0.3):
    return rng.normal(size=D) + spread * rng.normal(size=(k, D))


def same_updates(k=10, flipped=()):
    u = np.tile(np.linspace(1.0, 2.0, D), (k, 1))
    u[list(flipped)] *= -1.0
    return u


def test_fedavg_is_the_sample_weighted_mean():
    out = FedAvg().aggregate(np.array([[1.0, 0.0], [3.0, 2.0]]), [1, 3])
    assert np.allclose(out.delta, [2.5, 1.5])
    assert np.allclose(out.weights, [0.25, 0.75])


def test_median_ignores_one_huge_update():
    u = honest_updates(np.random.default_rng(0))
    u[0] = 1e6
    assert np.abs(CoordinateMedian().aggregate(u).delta).max() < 10


def test_trimmed_mean_drops_the_extremes():
    u = np.array([[0.0], [1.0], [2.0], [3.0], [100.0]])
    assert TrimmedMean(0.2).aggregate(u).delta[0] == pytest.approx(2.0)
    with pytest.raises(ValueError):
        TrimmedMean(0.5)


def test_multi_krum_leaves_out_far_updates():
    rng = np.random.default_rng(1)
    u = honest_updates(rng)
    u[:2] = 50 + 0.1 * rng.normal(size=(2, D))
    out = MultiKrum(num_byzantine=2).aggregate(u)
    assert len(out.info["selected"]) == 8
    assert {0, 1}.isdisjoint(out.info["selected"])
    krum = build_rule("krum", num_byzantine=2).aggregate(u)
    assert len(krum.info["selected"]) == 1 and krum.info["selected"][0] not in (0, 1)


def test_fltrust_follows_the_root_update():
    root = np.random.default_rng(2).normal(size=50)
    u = np.stack([2 * root, -3 * root, 0.5 * root])
    out = FLTrust().aggregate(u, root_update=root)
    assert np.allclose(out.delta, root)
    assert np.allclose(out.weights, [0.5, 0.0, 0.5])
    with pytest.raises(ValueError):
        FLTrust().aggregate(u)


def test_non_finite_rows_are_zeroed_for_every_rule():
    u = np.ones((5, 4))
    u[1, 2] = np.nan
    u[3, 0] = np.inf
    clean, finite = sanitize(u)
    assert finite.tolist() == [True, False, True, False, True]
    assert np.all(clean[[1, 3]] == 0)
    for rule in (FedAvg(), CoordinateMedian(), TrimmedMean(0.2), MultiKrum(1), FedTrustX()):
        assert np.all(np.isfinite(rule.aggregate(u).delta)), rule.name
    assert np.all(np.isfinite(FLTrust().aggregate(u, root_update=np.ones(4)).delta))


def test_fedtrustx_honest_round():
    rule = FedTrustX()
    out = rule.aggregate(honest_updates(np.random.default_rng(3)), [100] * 10)
    assert not out.skipped and rule.quarantined == set()
    assert out.weights.sum() == pytest.approx(1.0)
    assert all(0.0 < row["score"] <= 1.0 for row in out.records)
    assert len(rule.audit) == 10


def test_identical_updates_get_full_score_and_equal_weight():
    out = FedTrustX().aggregate(same_updates(), [50] * 10)
    assert all(row["score"] == pytest.approx(1.0) for row in out.records)
    assert np.allclose(out.weights, 0.1)
    assert np.allclose(out.delta, same_updates()[0])


def test_peer_cosines_match_the_definition():
    rng = np.random.default_rng(0)
    for k in (2, 3, 7, 10):
        u = rng.normal(size=(k, 50)) * rng.uniform(0.1, 30, size=(k, 1))
        u[0] = 0.0 if k == 7 else u[0]
        norms = np.linalg.norm(u, axis=1)
        unit = u / np.where(norms > 0, norms, 1)[:, None]
        for i, got in enumerate(peer_cosines(u)):
            want = np.median([unit[i] @ unit[j] for j in range(k) if j != i])
            assert got == pytest.approx(want, abs=1e-12)
    assert abs(peer_cosines(rng.normal(size=(10, 5000))).mean()) < 0.02      # noise agrees with nobody
    colluders = np.concatenate([np.tile(rng.normal(size=50), (3, 1)), rng.normal(size=(7, 50))])
    assert peer_cosines(colluders)[:3].max() < 0.5                           # three identical updates gain nothing


def test_leave_one_out_cosines_match_the_definition():
    rng = np.random.default_rng(1)
    for k in (2, 3, 4, 5, 10, 11):
        u = np.round(rng.normal(size=(k, 40)), 1)                             # rounding creates ties
        for i, got in enumerate(leave_one_out_cosines(u)):
            m = np.median(np.delete(u, i, axis=0), axis=0)
            assert got == pytest.approx(u[i] @ m / (np.linalg.norm(u[i]) * np.linalg.norm(m)), abs=1e-12)


def test_default_reputation_needs_twelve_bad_rounds():
    rule, bad = FedTrustX(), [0, 1, 2]
    for t in range(1, 13):
        out = rule.aggregate(same_updates(flipped=bad), [100] * 10)
        assert out.weights[bad].max() < 0.01              # no weight from the first bad round on
        if t == 1:
            assert rule.reputation[0] == pytest.approx(0.9 + 0.1 * 1e-3)
        if t < 12:
            assert rule.quarantined == set()
    assert rule.quarantined == set(bad)


def test_sign_flippers_are_quarantined_in_the_third_round_with_the_draft_reputation():
    rule, bad = FedTrustX(DRAFT), [0, 1, 2]
    for t in (1, 2, 3):
        out = rule.aggregate(same_updates(flipped=bad), [100] * 10)
        if t < 3:
            assert rule.quarantined == set()
            assert out.weights[bad].max() < 0.01          # already almost no weight
    assert rule.quarantined == set(bad)
    assert np.all(out.weights[bad] == 0)
    assert rule.reputation[0] == pytest.approx(0.6 ** 3 + 0.4 * 1e-3 ** 0.6 * (1 + 0.6 + 0.36))


def test_one_bad_round_is_forgiven_and_trust_returns_after_14_rounds():
    rule = FedTrustX(DRAFT)
    rule.aggregate(same_updates(flipped=[0]))
    assert rule.reputation[0] == pytest.approx(0.6 + 0.4 * 1e-3 ** 0.6)
    assert 0 not in rule.quarantined
    history = []
    for _ in range(14):
        rule.aggregate(same_updates())
        history.append(rule.reputation[0])
    assert history[12] < 0.9 <= history[13]


def test_quarantined_client_is_released_only_above_the_release_threshold():
    rule = FedTrustX(DRAFT)
    for _ in range(3):
        rule.aggregate(same_updates(flipped=[0]))
    assert rule.quarantined == {0}
    released_at = None
    for t in range(1, 12):
        out = rule.aggregate(same_updates())
        if 0 not in rule.quarantined:
            released_at = t
            break
        assert out.weights[0] == 0 and out.records[0]["quarantined"]
    assert released_at == 7
    assert rule.reputation[0] >= rule.config.theta_r


@pytest.mark.parametrize("seed", range(6))
def test_bounded_influence_of_a_faulty_minority(seed):
    rng = np.random.default_rng(seed)
    k, bad = 11, [0, 1, 2, 3, 4]
    u = honest_updates(rng, k=k)
    u[bad] = 1e3 * rng.normal(size=(len(bad), D))
    out = FedTrustX().aggregate(u, rng.integers(50, 500, k))
    assert not out.skipped
    norms = np.linalg.norm(u, axis=1)
    c = out.info["clip_norm"]
    honest = [i for i in range(k) if i not in bad]
    assert c <= norms[honest].max() + 1e-9
    clipped = u * np.minimum(1.0, c / norms)[:, None]
    pull = np.linalg.norm((out.weights[bad][:, None] * clipped[bad]).sum(axis=0))
    assert pull <= c * out.weights[bad].sum() + 1e-9
    assert np.linalg.norm(out.delta) <= c + 1e-9


def test_attribution_adds_up_to_the_gap_from_the_round_average():
    rng = np.random.default_rng(4)
    u = honest_updates(rng)
    u[0] *= -1
    u[1] *= 8
    out = FedTrustX(DRAFT).aggregate(u)
    logs = np.log([row["score"] for row in out.records])
    for row, log_score in zip(out.records, logs):
        assert sum(row["attribution"].values()) == pytest.approx(log_score - logs.mean())
    assert out.records[0]["attribution"]["dir"] < 0 and out.records[1]["attribution"]["mag"] < 0


def test_scaled_update_is_clipped_and_trusted_less():
    u = same_updates()
    u[0] *= 10
    out = FedTrustX(DRAFT).aggregate(u)
    assert out.records[0]["evidence"]["mag"] == pytest.approx(0.1)
    assert out.records[0]["score"] == pytest.approx(0.1 ** 0.4)
    assert out.weights[0] < out.weights[1]
    assert np.linalg.norm(out.delta) <= out.info["clip_norm"] + 1e-9


def test_round_can_be_skipped_when_clients_share_no_direction():
    rule = FedTrustX(FedTrustXConfig(fallback="skip"))
    rule.reputation[0] = 0.8
    out = rule.aggregate(np.array([[1.0, 2.0], [-1.0, -2.0]]))
    assert out.skipped and np.all(out.delta == 0)
    assert rule.reputation == {0: 0.8} and rule.quarantined == set()


def test_without_a_shared_direction_the_server_takes_a_median_step():
    rng = np.random.default_rng(6)
    base = rng.normal(size=(3, D))
    u = np.concatenate([base, -2.0 * base])              # every client is opposed by another one
    rule = FedTrustX()
    rule.reputation[1] = 0.5
    rule.quarantined.add(4)
    out = rule.aggregate(u)
    norms = np.linalg.norm(u, axis=1)
    c = np.median(norms)
    clipped = u * np.minimum(1.0, c / norms)[:, None]
    assert not out.skipped and out.info["fallback"] == "median"
    assert np.allclose(out.delta, np.median(np.delete(clipped, 4, axis=0), axis=0))
    assert rule.reputation == {1: 0.5} and rule.quarantined == {4}      # no evidence, no change
    assert all(row["skipped"] and row["weight"] == 0.0 for row in out.records)


def test_evidence_can_be_limited_to_part_of_the_vector():
    u = same_updates()
    u[0, :100] *= -1                       # client 0 disagrees only in the first half
    draft_median = FedTrustXConfig(w_dir=0.6, w_mag=0.4, reference="median")
    full = FedTrustX(draft_median).aggregate(u)
    part = FedTrustX(draft_median).aggregate(u, evidence_mask=np.arange(D) >= 100)
    v = same_updates()[0]
    cosine = (v[100:] @ v[100:] - v[:100] @ v[:100]) / (v @ v)
    assert full.records[0]["score"] == pytest.approx(cosine ** 0.6)
    assert part.records[0]["score"] == pytest.approx(1.0)


def test_extra_evidence_needs_a_weight_and_lowers_the_score():
    rule = FedTrustX(FedTrustXConfig(extra_weights={"val": 0.5}))
    out = rule.aggregate(same_updates(), extra_evidence={"val": [0.2] + [1.0] * 9})
    assert out.records[0]["score"] == pytest.approx(0.2 ** (0.5 / 1.5))
    assert "val" in out.records[0]["attribution"]
    with pytest.raises(ValueError):
        FedTrustX().aggregate(same_updates(), extra_evidence={"val": [1.0] * 10})


def test_claimed_sample_count_is_capped():
    out = FedTrustX(FedTrustXConfig(n_max=100)).aggregate(same_updates(), [1e9] + [100] * 9)
    assert np.allclose(out.weights, 0.1)


def test_ablation_settings():
    no_memory = FedTrustX(FedTrustXConfig(beta_up=0.0, beta_down=0.0))
    no_memory.aggregate(same_updates(flipped=[0]))
    assert no_memory.quarantined == {0}                      # judged on this round alone
    u = same_updates()
    u[0] *= 10
    out = FedTrustX().aggregate(u)                           # default: size is left to the clipping
    assert set(out.records[0]["evidence"]) == {"dir"} and out.records[0]["score"] == pytest.approx(1.0)
    assert set(FedTrustX(DRAFT).aggregate(u).records[0]["evidence"]) == {"dir", "mag"}
    unclipped = FedTrustX(FedTrustXConfig(clip=False)).aggregate(u)
    assert np.linalg.norm(unclipped.delta) > unclipped.info["clip_norm"]


def test_bad_settings_and_inputs_are_rejected():
    for kwargs in ({"eps": 0.0}, {"beta_up": 0.5, "beta_down": 0.7}, {"theta_q": 0.7}, {"w_dir": 0.0},
                   {"reference": "mean"}, {"fallback": "stop"}):
        with pytest.raises(ValueError):
            FedTrustXConfig(**kwargs)
    with pytest.raises(ValueError):
        FedTrustX().aggregate(same_updates(), client_ids=[0] * 10)
    with pytest.raises(ValueError):
        FedAvg().aggregate(np.ones((2, 3)), [1, 0])
    with pytest.raises(ValueError):
        build_rule("nope")


def test_float32_updates_are_accepted():
    u = honest_updates(np.random.default_rng(5)).astype(np.float32)
    for name in ("fedavg", "median", "trimmed_mean", "fedtrustx"):
        assert np.all(np.isfinite(build_rule(name).aggregate(u).delta))
