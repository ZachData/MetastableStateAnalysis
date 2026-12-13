"""C5 M1e (`design-C5m1e.md`): the arm builders, the reading rules."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.deps

from trackC_writeup import c5_m1e as e


def test_planted_checks_pass():
    r = e.planted_checks()
    assert all(r["checks"].values())


def test_arm_reading_rules_and_sentence():
    ded = {"0": 0.12, "1": 0.16, "4": 0.18}
    assert e.arm_reading("sub", {"0": 0.8, "1": 0.9, "4": 0.7}, ded).startswith("holds")
    assert e.arm_reading("head", {"0": 0.05, "1": 0.1, "4": 0.9}, ded).startswith("removes it")
    assert e.arm_reading("head", {"0": 0.3, "1": 0.4, "4": 0.9}, ded) == "partly"
    assert e.arm_reading("dedup_fc", {"0": 0.02, "1": 0.03, "4": 0.5}, ded) == "re-centring makes the 0.15"
    assert e.arm_reading("dedup_fc", {"0": 0.2, "1": 0.3, "4": 0.1}, ded) == "not the centring"
    assert e.arm_reading("sub", {"0": None, "1": 0.9, "4": None}, ded) == "not read"
    assert e.sufficient({"sub": "holds (size / position alone leaves the excess)", "dedup_fc": "not the centring"}) == "none alone"
    assert e.sufficient({"sub": "partly", "dedup_fc": "re-centring makes the 0.15"}) == "dedup_fc"
