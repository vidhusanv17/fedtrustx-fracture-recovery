import numpy as np
import pytest

from fedtrustx import build_rule
from fedtrustx.data import make_synthetic_cohort
from fedtrustx.simulation import (TrainConfig, build_federation, default_model, evaluate, pool,
                                  run_centralized, run_federated, run_local_only, sample_split, trust_report)

COHORT = make_synthetic_cohort(n=1500, seed=11)
FAST = TrainConfig(rounds=8, local_epochs=1, batch_size=32, lr=0.02, eval_every=4)


def test_federation_layout_and_scaling():
    sites = build_federation(COHORT, num_sites=5, seed=0)
    assert [s.site_id for s in sites] == [0, 1, 2, 3, 4]
    assert sum(len(s.train) + len(s.val) + len(s.test) for s in sites) == 1500
    for s in sites:
        assert len(s.train) == 210 and len(s.val) == 30 and len(s.test) == 60
        for values in (s.train.clin, s.train.y):
            assert values.min() >= 0.0 and values.max() <= 1.0


def test_data_poisoning_touches_only_the_training_split_of_faulty_sites():
    clean = build_federation(COHORT, num_sites=5, seed=0)
    flipped = build_federation(COHORT, num_sites=5, seed=0, faulty=[2], data_attack="label_flip")
    shifted = build_federation(COHORT, num_sites=5, seed=0, faulty=[2], data_attack="target_shift")
    assert np.array_equal(flipped[2].train.r, 1 - clean[2].train.r)
    assert np.array_equal(flipped[2].test.r, clean[2].test.r) and np.array_equal(flipped[1].train.r, clean[1].train.r)
    assert shifted[2].train.y[:, 3].mean() < clean[2].train.y[:, 3].mean()
    assert np.array_equal(shifted[2].train.y[:, :3], clean[2].train.y[:, :3])


def test_feature_shift_changes_embeddings_per_site():
    plain = build_federation(COHORT, num_sites=4, seed=0)
    moved = build_federation(COHORT, num_sites=4, seed=0, feature_shift=0.3)
    assert not np.allclose(plain[0].train.emb, moved[0].train.emb)
    assert np.array_equal(plain[0].train.clin, moved[0].train.clin)


def test_fedavg_learns_on_the_synthetic_cohort():
    sites = build_federation(COHORT, num_sites=5, seed=0)
    out = run_federated(sites, build_rule("fedavg"), FAST, seed=0)
    assert [row["round"] for row in out["history"]] == [4, 8]
    assert out["final"]["auc"] > 0.8 and not out["final"]["diverged"]
    assert len(out["per_site"]) == 5 and out["mb_per_site_per_round"] > 0


def test_on_eval_receives_every_evaluation_row_in_order():
    sites = build_federation(COHORT, num_sites=4, seed=0)
    seen = []
    out = run_federated(sites, build_rule("fedavg"), FAST, seed=0, on_eval=seen.append)
    assert seen == out["history"] and [row["round"] for row in seen] == [4, 8]


def test_fedtrustx_quarantines_exactly_the_sign_flipping_sites():
    sites = build_federation(COHORT, num_sites=6, seed=1)
    rule = build_rule("fedtrustx")
    longer = TrainConfig(rounds=40, local_epochs=1, batch_size=32, lr=0.02, eval_every=40)
    out = run_federated(sites, rule, longer, faulty=[0, 3], update_attack="sign_flip", seed=1)
    report = trust_report(out, [0, 3], sites)
    assert out["quarantined"] == [0, 3]
    assert report["final"] == {"precision": 1.0, "recall": 1.0, "honest_quarantined_rate": 0.0}
    assert report["ever"]["honest_quarantined_rate"] == 0.0
    # Twelve rounds with evidence is the fastest the default reputation can fall below the threshold.
    assert all(12 <= r <= 40 for r in report["rounds_to_quarantine"].values())
    assert set(report["weight_share"]) == set(range(6))
    assert out["final"]["auc"] > 0.8


def test_fltrust_needs_and_uses_a_root_split():
    sites = build_federation(COHORT, num_sites=4, seed=2)
    with pytest.raises(ValueError):
        run_federated(sites, build_rule("fltrust"), FAST, seed=0)
    root = sample_split(pool([s.val for s in sites]), 100, np.random.default_rng(0))
    assert len(root) == 100
    out = run_federated(sites, build_rule("fltrust"), FAST, seed=0, root=root)
    assert out["final"]["auc"] > 0.7


def test_other_rules_and_options_run():
    sites = build_federation(COHORT, num_sites=6, partition="dirichlet", alpha=0.5, seed=3)
    for rule in (build_rule("median"), build_rule("trimmed_mean", trim_ratio=0.2), build_rule("multi_krum", num_byzantine=1)):
        out = run_federated(sites, rule, FAST, faulty=[1], update_attack="scaling", seed=0)
        assert np.isfinite(out["final"]["auc"]), rule.name
    prox = TrainConfig(rounds=4, local_epochs=1, lr=0.02, prox_mu=0.1, eval_every=4)
    assert np.isfinite(run_federated(sites, build_rule("fedavg"), prox, seed=0)["final"]["auc"])
    heads = run_federated(sites, build_rule("fedtrustx"), FAST, seed=0, evidence_groups=("trunk", "heads"))
    assert np.isfinite(heads["final"]["auc"])


def test_reference_runs_and_divergence_flag():
    sites = build_federation(COHORT, num_sites=4, seed=4)
    central = run_centralized(sites, FAST, seed=0, epochs=5)
    alone = run_local_only(sites, FAST, seed=0, epochs=5)
    assert central["final"]["auc"] > 0.8 and len(alone["per_site"]) == 4
    assert 0.5 < alone["final"]["auc"] <= 1.0
    net = default_model(sites)
    assert evaluate(net, np.full(net.num_params, np.nan), sites[0].test) == {"diverged": True}
