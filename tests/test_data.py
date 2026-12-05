import numpy as np
import pytest

from fedtrustx.data import (CLINICAL_FEATURES, TARGETS, bounds, load_cohort, make_synthetic_cohort,
                            partition_dirichlet, partition_iid, partition_quantity_skew, save_cohort,
                            scale_with_bounds, split_by_patient, synthetic_radiographs, unscale)


def test_scaling_uses_fixed_bounds_and_clips():
    lo, hi = np.array([0.0, 5.0]), np.array([5.0, 60.0])
    x = np.array([[2.5, 5.0], [9.0, 0.0]])
    assert scale_with_bounds(x, lo, hi).tolist() == [[0.5, 0.0], [1.0, 0.0]]
    assert np.allclose(unscale(scale_with_bounds(x[:1], lo, hi), lo, hi), x[:1])


def test_synthetic_cohort_is_labelled_bounded_and_repeatable():
    cohort = make_synthetic_cohort(n=2000, seed=7)
    assert cohort.synthetic and len(cohort) == 2000
    assert cohort.clinical.shape == (2000, len(CLINICAL_FEATURES)) and cohort.targets.shape == (2000, 4)
    for values, features in ((cohort.clinical, CLINICAL_FEATURES), (cohort.targets, TARGETS)):
        lo, hi = bounds(features)
        assert np.all(values >= lo) and np.all(values <= hi)
    assert 0.2 < cohort.delayed.mean() < 0.8
    assert set(np.unique(cohort.strata())) == set(range(6))
    again = make_synthetic_cohort(n=2000, seed=7)
    assert np.array_equal(cohort.clinical, again.clinical) and np.array_equal(cohort.embedding, again.embedding)


def test_cohort_round_trips_through_a_file(tmp_path):
    cohort = make_synthetic_cohort(n=50, seed=1)
    path = tmp_path / "cohort.npz"
    save_cohort(cohort, path)
    loaded = load_cohort(path)
    assert loaded.synthetic and np.array_equal(loaded.targets, cohort.targets)
    assert np.array_equal(loaded.subset([0, 3]).patient_id, cohort.patient_id[[0, 3]])


@pytest.mark.parametrize("make", [
    lambda c, rng: partition_iid(len(c), 8, rng),
    lambda c, rng: partition_dirichlet(c.strata(), 8, 0.3, rng),
    lambda c, rng: partition_quantity_skew(len(c), 8, 0.5, rng),
])
def test_partitions_use_every_record_once(make):
    cohort = make_synthetic_cohort(n=3000, seed=2)
    parts = make(cohort, np.random.default_rng(0))
    assert len(parts) == 8 and min(len(p) for p in parts) >= 30
    assert np.array_equal(np.sort(np.concatenate(parts)), np.arange(3000))


def test_small_alpha_means_more_label_skew():
    cohort = make_synthetic_cohort(n=6000, seed=3)

    def skew(alpha):
        parts = partition_dirichlet(cohort.strata(), 8, alpha, np.random.default_rng(1))
        return np.mean([np.bincount(cohort.strata()[p], minlength=6).max() / len(p) for p in parts])

    assert skew(0.1) > skew(100.0) + 0.1


def test_split_keeps_each_patient_in_one_set():
    patient = np.repeat(np.arange(100), 3)               # three visits per patient
    train, val, test = split_by_patient(patient, np.random.default_rng(0))
    sets = [set(patient[i]) for i in (train, val, test)]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert [len(s) for s in sets] == [70, 10, 20]
    assert len(train) + len(val) + len(test) == 300
    with pytest.raises(ValueError):
        split_by_patient(patient, np.random.default_rng(0), fractions=(0.5, 0.1, 0.1))


def test_toy_radiographs():
    img = synthetic_radiographs(np.array([0, 1, 2]), size=32)
    assert img.shape == (3, 3, 32, 32) and img.dtype == np.float32
    assert img.min() >= 0.0 and img.max() <= 1.0
