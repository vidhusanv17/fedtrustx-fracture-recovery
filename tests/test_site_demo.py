import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fedtrustx import build_rule
from fedtrustx.data import CLINICAL_FEATURES, TARGETS, bounds, make_synthetic_cohort
from fedtrustx.simulation import TrainConfig, build_federation, default_model, pool, run_federated

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("fedtrustx_site_demo", ROOT / "site" / "demo.py")
demo = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(demo)

SMALL = {"sites": 5, "faulty": 1, "attack": "sign_flip", "rounds": 10, "seed": 3, "rules": ["fedavg", "fedtrustx"]}


@pytest.fixture(scope="module")
def small_run():
    events = []
    results = demo.run(SMALL, events.append)
    return events, results


def test_settings_are_kept_inside_the_limits():
    s = demo.settings({"sites": 100, "faulty": 99, "attack": "sign_flip", "rounds": 1, "seed": -5, "partition": "odd",
                       "rules": ["fedtrustx", "unknown", "fedavg"]})
    assert s == {"sites": 12, "faulty": 5, "attack": "sign_flip", "partition": "iid", "rounds": 10, "seed": 0,
                 "rules": ["fedavg", "fedtrustx"]}
    assert demo.settings({})["rules"] == list(demo.RULES)
    assert demo.settings({"sites": 4, "faulty": 3, "attack": "noise"})["faulty"] == 1
    for cfg in ({"attack": "made_up", "faulty": 3}, {"attack": "scaling", "faulty": 0}, {"attack": "none", "faulty": 2}):
        s = demo.settings(cfg)
        assert s["attack"] == "none" and s["faulty"] == 0
    assert demo.settings(demo.DEFAULT_SETTINGS) == demo.DEFAULT_SETTINGS


def test_run_reports_progress_that_json_can_carry(small_run):
    events, results = small_run
    for event in events:
        json.dumps(event, allow_nan=False)
    kinds = [e["type"] for e in events]
    assert kinds[0] == "setup" and kinds[-1] == "finished" and kinds.count("rule_done") == 2
    setup = events[0]
    assert len(setup["sites"]) == 5 and len(setup["faulty"]) == 1
    assert [s["id"] for s in setup["sites"] if s["faulty"]] == setup["faulty"]
    assert setup["thresholds"] == {"quarantine": 0.3, "release": 0.6}
    for name in ("fedavg", "fedtrustx"):
        points = [e for e in events if e["type"] == "point" and e["rule"] == name]
        assert [p["round"] for p in points] == list(range(1, 11))
        assert all(0.0 <= p["auc"] <= 1.0 for p in points)
    trust = results["fedtrustx"]["trust"]
    assert "trust" not in results["fedavg"]
    assert trust["rounds"] == 10 and 0 <= trust["rounds_with_evidence"] <= 10
    assert [row["id"] for row in trust["sites"]] == [0, 1, 2, 3, 4]
    assert sum(row["faulty"] for row in trust["sites"]) == 1
    for row in trust["sites"]:
        assert -1.0 <= row["agreement"] <= 1.0 and 0.0 <= row["auc"] <= 1.0
    faulty = next(row for row in trust["sites"] if row["faulty"])
    assert faulty["agreement"] < min(row["agreement"] for row in trust["sites"] if not row["faulty"])


def test_sample_patients_are_described_in_everyday_units(small_run):
    setup = small_run[0][0]
    patients = setup["patients"]
    assert [p["id"] for p in patients] == list(range(1, demo.NUM_PATIENTS + 1))
    assert sum(p["truth"]["delayed"] for p in patients) == demo.NUM_PATIENTS // 2
    assert all(0 <= p["site"] < 5 for p in patients)
    labels = [demo.INPUTS[f.name][0] for f in CLINICAL_FEATURES]
    assert setup["influence_labels"] == labels + ["X-ray"]
    low, high = bounds(TARGETS)
    for p in patients:
        assert [i["name"] for i in p["inputs"]] == [f.name for f in CLINICAL_FEATURES]
        assert [i["label"] for i in p["inputs"]] == labels
        text = {i["name"]: i["text"] for i in p["inputs"]}
        assert text["sex"] in ("female", "male") and text["smoking"] in ("yes", "no")
        assert text["age"].endswith(" years") and 18 <= int(text["age"].split()[0]) <= 90
        truth = [p["truth"][k] for k in ("bhs", "mrs", "mri", "days")]
        assert all(lo <= value <= hi for value, lo, hi in zip(truth, low, high))
        assert p["truth"]["delayed"] == (p["truth"]["days"] > 75)       # how the generator defines delayed


def test_every_rule_reports_its_predictions_for_the_same_patients(small_run):
    events, results = small_run
    low, high = bounds(TARGETS)
    for name in ("fedavg", "fedtrustx"):
        rows = results[name]["patients"]
        assert len(rows) == demo.NUM_PATIENTS
        for row in rows:
            assert 0.0 <= row["risk"] <= 1.0 and len(row["influence"]) == len(CLINICAL_FEATURES) + 1
            assert all(lo <= row[k] <= hi for k, lo, hi in zip(("bhs", "mrs", "mri", "days"), low, high))
    assert results["fedavg"]["patients"] != results["fedtrustx"]["patients"]


def test_influence_is_the_change_in_risk_when_one_input_is_averaged():
    sites = build_federation(make_synthetic_cohort(n=600, seed=5), num_sites=3, seed=5)
    net = default_model(sites)
    cfg = TrainConfig(rounds=6, local_epochs=1, lr=0.02, eval_every=6)
    theta = run_federated(sites, build_rule("fedavg"), cfg, net=net, seed=5)["theta"]
    test = pool([s.test for s in sites])
    train = pool([s.train for s in sites])
    average = {"clin": train.clin.mean(axis=0), "emb": train.emb.mean(axis=0)}
    idx = np.array([2, 7, 11])
    rows = demo._predict_patients(net, theta, test, idx, average)
    _, risk = net.predict(theta, test.emb[idx], test.clin[idx])
    for row, i, p in zip(rows, idx, risk):
        assert row["risk"] == pytest.approx(p, abs=1e-3)
        for j in (0, 5, 11):                                           # three clinical inputs
            clin = test.clin[[i]].copy()
            clin[0, j] = average["clin"][j]
            assert row["influence"][j] == pytest.approx(p - net.predict(theta, test.emb[[i]], clin)[1][0], abs=1e-3)
        without_xray = net.predict(theta, average["emb"][None, :], test.clin[[i]])[1][0]
        assert row["influence"][-1] == pytest.approx(p - without_xray, abs=1e-3)
    # A patient who is the average in every input has nothing to explain.
    own = {"clin": test.clin[4], "emb": test.emb[4]}
    assert demo._predict_patients(net, theta, test, np.array([4]), own)[0]["influence"] == [0.0] * 13
    assert demo._predict_patients(net, np.full(net.num_params, np.nan), test, idx, average) is None


def test_timeline_follows_the_audit_log(small_run):
    sites = [SimpleNamespace(site_id=0), SimpleNamespace(site_id=5)]
    audit = [
        {"round": 1, "client": 0, "reputation": 1.0, "quarantined": False},
        {"round": 1, "client": 5, "reputation": 0.5, "quarantined": False},
        {"round": 2, "client": 0, "reputation": 0.95, "quarantined": False},
        {"round": 2, "client": 5, "reputation": 0.25, "quarantined": True},
        {"round": 3, "client": 0, "reputation": 0.95, "quarantined": False, "skipped": True},
        {"round": 3, "client": 5, "reputation": 0.25, "quarantined": True, "skipped": True},
        {"round": 4, "client": 0, "reputation": 0.96, "quarantined": False},
        {"round": 4, "client": 5, "reputation": 0.61, "quarantined": False},
    ]
    assert demo._timeline(audit, sites) == {
        "reputation": [[1.0, 0.95, 0.95, 0.96], [0.5, 0.25, 0.25, 0.61]],
        "evidence": [True, True, False, True],
        "events": [{"round": 2, "site": 5, "kind": "quarantined"}, {"round": 4, "site": 5, "kind": "released"}],
    }
    trust = small_run[1]["fedtrustx"]["trust"]
    timeline = trust["timeline"]
    assert len(timeline["reputation"]) == 5 and all(len(row) == 10 for row in timeline["reputation"])
    assert all(0.0 <= value <= 1.0 for row in timeline["reputation"] for value in row)
    assert sum(timeline["evidence"]) == trust["rounds_with_evidence"]
    assert [row[-1] for row in timeline["reputation"]] == [row["reputation"] for row in trust["sites"]]


def test_data_faults_and_every_rule_run():
    events = []
    results = demo.run({"sites": 6, "faulty": 2, "attack": "label_flip", "partition": "dirichlet_0.5", "rounds": 10}, events.append)
    assert list(results) == list(demo.RULES)
    assert all(r["auc"] is not None and not r["diverged"] for r in results.values())


def test_an_impossible_split_is_reported_instead_of_raised(monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("no partition")

    monkeypatch.setattr(demo, "build_federation", refuse)
    events = []
    assert demo.run({"partition": "dirichlet_0.1"}, events.append) is None
    assert [e["type"] for e in events] == ["error"]


def test_run_json_speaks_json_in_both_directions():
    sent = []
    demo.run_json(json.dumps({"sites": 4, "faulty": 1, "attack": "scaling", "rounds": 10, "rules": ["fedavg"]}), sent.append)
    events = [json.loads(text) for text in sent]
    assert events[0]["type"] == "setup" and events[-1]["type"] == "finished"
    assert events[0]["settings"]["rules"] == ["fedavg"] and events[0]["settings"]["faulty"] == 1


def test_numbers_that_json_cannot_carry_become_none():
    assert demo._num(float("nan")) is None and demo._num(float("inf")) is None and demo._num(None) is None
    assert demo._num(0.123456789) == pytest.approx(0.1235)


def test_inputs_are_named_for_every_clinical_feature():
    assert list(demo.INPUTS) == [f.name for f in CLINICAL_FEATURES]
    assert demo._input_text("sex", 1.0) == "male" and demo._input_text("smoking", 0.0) == "no"
    assert demo._input_text("tug_seconds", 24.24) == "24.2 s" and demo._input_text("age", 56.6) == "57 years"
    assert demo._input_text("adherence_pct", 68.2) == "68%" and demo._input_text("rom_score", 81.6) == "82% of normal"


def close(a, b):
    """Same structure, numbers equal up to what another NumPy build may change."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return (isinstance(a, (int, float)) and isinstance(b, (int, float))
                and abs(a - b) <= 0.02 + 0.02 * max(abs(a), abs(b)))
    return a == b


def test_sample_run_on_the_site_is_what_the_code_produces():
    stored = json.loads((ROOT / "site" / "sample-run.json").read_text(encoding="utf-8"))["events"]
    fresh = json.loads(json.dumps(demo.default_events()))
    assert [e["type"] for e in stored] == [e["type"] for e in fresh]
    assert stored[0]["settings"] == demo.DEFAULT_SETTINGS
    for old, new in zip(stored, fresh):
        assert close(old, new), old["type"]
    assert not close({"a": [1.0, 2]}, {"a": [1.2, 2]}) and not close({"a": 1}, {"b": 1}) and close([0.5], [0.505])
