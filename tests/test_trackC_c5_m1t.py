"""C5 M1t (`design-C5m1t.md`): the table, the sentence rule, and `cell_of` on planted records."""
import numpy as np
import pytest

pytest.importorskip("torch")
pytestmark = pytest.mark.deps

from trackC_writeup import c5_m1t as t


def test_models_and_seeds():
    assert t.MODELS["pythia-70m"]["T"] == 7 and t.MODELS["pythia-160m"]["T"] == 13
    assert t.SEEDS == {"pythia-160m": (0,), "pythia-70m": (0, 1, 4)} and t.STEPS == (256, 512, 1000, 2000)


def test_sentence_all_not_read_is_not_mixed():
    assert t.sentence_of(["not read"] * 3) == "not read"
    assert t.sentence_of(["repeated tokens", "repeated tokens", "tight pairs"]) == "repeated tokens"
    assert t.sentence_of(["repeated tokens", "tight pairs", "not read"]) == "mixed"


def test_cell_of_reads_a_planted_same_id_drop_and_refuses_thin():
    def rec(drop: bool):
        m = np.zeros((7, t.K))
        m[:, 0] = 1.0
        m[:, 2] = np.array([0.5, 0.5, 0.5, 0.2, 0.2, 0.2, 0.2]) if drop else 0.5
        st = {"thin": False, "total": -0.1, "top5": 0.1, "neff_over_n": 0.5, "first": 0.0, "same": 1.0, "tight": 0.0, "rest": 0.0}
        nl = {**st, "same": 0.02, "rest": 0.98}
        return {"m_raw": m.tolist(), "cloud_raw": [st] * 6, "null_raw": [nl] * 6}
    M = {(0, s, p): rec(True) for s in t.STEPS for p in t.V1}
    c = t.cell_of(M, 0, "raw")
    assert c["drops_paired"] == len(t.STEPS) * len(t.V1) and not c["thin"] and c["label"] == "repeated tokens"
    M0 = {(0, s, p): rec(False) for s in t.STEPS for p in t.V1}
    assert t.cell_of(M0, 0, "raw")["thin"]
