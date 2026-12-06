import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("fedtrustx_site_demo", Path(__file__).resolve().parents[1] / "site" / "demo.py")
demo = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(demo)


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


def test_run_reports_progress_that_json_can_carry():
    events = []
    cfg = {"sites": 5, "faulty": 1, "attack": "sign_flip", "rounds": 10, "seed": 3, "rules": ["fedavg", "fedtrustx"]}
    results = demo.run(cfg, events.append)
    for event in events:
        json.dumps(event, allow_nan=False)
    kinds = [e["type"] for e in events]
    assert kinds[0] == "setup" and kinds[-1] == "finished" and kinds.count("rule_done") == 2
    setup = events[0]
    assert len(setup["sites"]) == 5 and len(setup["faulty"]) == 1
    assert [s["id"] for s in setup["sites"] if s["faulty"]] == setup["faulty"]
    for name in ("fedavg", "fedtrustx"):
        points = [e for e in events if e["type"] == "point" and e["rule"] == name]
        assert [p["round"] for p in points] == list(range(1, 11))
        assert all(0.0 <= p["auc"] <= 1.0 for p in points)
    trust = results["fedtrustx"]["trust"]
    assert "trust" not in results["fedavg"]
    assert trust["rounds"] == 10 and 0 <= trust["rounds_with_evidence"] <= 10
    assert [row["id"] for row in trust["sites"]] == [0, 1, 2, 3, 4]
    assert sum(row["faulty"] for row in trust["sites"]) == 1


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
