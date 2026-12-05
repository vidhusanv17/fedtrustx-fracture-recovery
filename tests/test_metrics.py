import numpy as np
import pytest

from fedtrustx.metrics import (binary_metrics, kendall_tau, quarantine_metrics, regression_metrics,
                               roc_auc, rounds_to_quarantine, weight_share)


def test_auc_matches_pair_counting():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    s = np.round(rng.normal(size=300) + y, 1)          # rounding creates ties
    pos, neg = s[y == 1], s[y == 0]
    pairs = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    assert roc_auc(y, s) == pytest.approx(pairs / (len(pos) * len(neg)))
    assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert roc_auc([0, 1, 0, 1], [0.5] * 4) == 0.5
    assert np.isnan(roc_auc([1, 1], [0.1, 0.2]))


def test_binary_metrics_on_a_known_table():
    m = binary_metrics([1, 1, 1, 0, 0, 0, 0, 1], [0.9, 0.8, 0.2, 0.7, 0.1, 0.2, 0.3, 0.6])
    assert m["precision"] == pytest.approx(3 / 4)
    assert m["recall"] == pytest.approx(3 / 4)
    assert m["f1"] == pytest.approx(3 / 4)
    assert m["accuracy"] == pytest.approx(6 / 8)
    assert m["miss_rate"] == pytest.approx(1 / 4)


def test_regression_metrics():
    y = np.array([10.0, 20.0, 30.0])
    perfect = regression_metrics(y, y)
    assert perfect["mae"] == 0 and perfect["r2"] == 1.0
    m = regression_metrics(y, y + 2)
    assert m["mae"] == pytest.approx(2) and m["rmse"] == pytest.approx(2)
    assert m["mape"] == pytest.approx(100 * np.mean(2 / y))
    assert m["r2"] == pytest.approx(1 - 12 / 200)


def test_kendall_tau():
    a = [5, 4, 3, 2, 1]
    assert kendall_tau(a, a) == pytest.approx(1.0)
    assert kendall_tau(a, a[::-1]) == pytest.approx(-1.0)
    assert kendall_tau([1, 2, 3, 4], [1, 2, 4, 3]) == pytest.approx(4 / 6)
    assert np.isnan(kendall_tau([1, 1, 1], [1, 2, 3]))


def test_quarantine_summaries():
    q = quarantine_metrics({0, 1, 5}, {0, 1, 2}, range(10))
    assert q["precision"] == pytest.approx(2 / 3) and q["recall"] == pytest.approx(2 / 3)
    assert q["honest_quarantined_rate"] == pytest.approx(1 / 7)
    audit = [
        {"round": 1, "client": 0, "quarantined": False, "weight": 0.2},
        {"round": 1, "client": 1, "quarantined": False, "weight": 0.8},
        {"round": 2, "client": 0, "quarantined": True, "weight": 0.0},
        {"round": 2, "client": 1, "quarantined": False, "weight": 1.0},
    ]
    assert rounds_to_quarantine(audit, [0, 3]) == {0: 2, 3: None}
    shares = weight_share(audit, {0: 100, 1: 300})
    assert shares[0] == {"weight_share": pytest.approx(0.1), "sample_share": pytest.approx(0.25)}
