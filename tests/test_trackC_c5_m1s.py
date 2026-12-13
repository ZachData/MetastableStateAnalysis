"""C5 M1s (`design-C5m1s.md`): the model table, the S3 label rule, the pooled-cell plumbing on planted records."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.deps

from trackC_writeup import c5_m1s as s


def test_model_table_matches_the_grid_and_states():
    assert s.MODELS["pythia-70m"]["T"] == 7 and s.MODELS["pythia-160m"]["T"] == 13
    assert s.MODELS["pythia-70m"]["repo"](0) == "EleutherAI/pythia-70m" and s.MODELS["pythia-70m"]["repo"](4) == "EleutherAI/pythia-70m-seed4"
    assert set(s.Q_SEEDS["pythia-70m"]) <= set(s.MODELS["pythia-70m"]["seeds"])


def test_s3_label_rule():
    big = {"thin": False, "E_D": 0.9, "D": 0.9, "D_surrogate": 0.0, "rho": 0.1, "rho_surrogate": 0.8, "drops_real": 40, "drops_surrogate": 200, "s3p": 1, "e3p": 0}
    small = {**big, "E_D": 0.02}
    thin = {"thin": True, "drops_real": 3, "drops_surrogate": 100}
    assert s.s3_label(big, small) == "same-id pairs are all of it"
    assert s.s3_label(big, {**big, "E_D": 0.4}) == "a residual in other pairs"
    assert s.s3_label(small, small) == "no excess to remove"
    assert s.s3_label(big, thin) == "not read" and s.s3_label(thin, small) == "not read"


def test_check_populated_refuses_wrong_state_count():
    rec = {"m": {a: {fr: np.zeros((25, s.K)) + 0.1 for fr in s.FRAMES} for a in s.ARMS},
           "m_masked": {fr: np.zeros((25, s.K)) for fr in s.FRAMES}, "rows": {"dedup": [0, 1], **{f"sub{i}": [0, 2] for i in range(3)}},
           "n_masked_pairs": 0, "ids": [1, 2, 3]}
    with pytest.raises(s.Refused):
        s.check_populated(rec, 7)


def test_sentence_of_does_not_call_all_not_read_mixed():
    assert s.sentence_of(["not read"] * 3) == "not read"
    assert s.sentence_of(["same-id pairs are all of it"] * 3) == "same-id pairs are all of it"
    assert s.sentence_of(["same-id pairs are all of it", "not read", "a residual in other pairs"]) == "mixed"
