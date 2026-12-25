"""X20d (`trackC_writeup/x20d.py`): the two blocks' edits and their known answers, on S2-shaped frames."""
import numpy as np
import pytest

pytestmark = pytest.mark.deps  # imports C10 U3/U4 and S2

from trackC_writeup import x20d as x  # noqa: E402
from trackS_subspace.s2 import head_frame  # noqa: E402


def _frame(seed=0, d=96, k=8, overlap=0.0):
    rng = np.random.default_rng(seed)
    O, V = rng.standard_normal((d, k)), rng.standard_normal((k, d))
    if overlap:
        O = O + overlap * V.T
    return head_frame(O, V, np.ones(d))


def test_split_adds_up_and_projects_onto_the_read_space():
    f = _frame()
    K_in, K_out = x.split(f)
    assert np.allclose(K_in + K_out, f["K"])
    Ur, _ = np.linalg.qr(f["Cq"])
    assert np.allclose(Ur.T @ K_out, 0, atol=1e-12)
    assert np.allclose(K_in, Ur @ Ur.T @ K_in)


@pytest.mark.parametrize("overlap", [0.0, 2.0])
def test_in_keeps_the_spectrum_and_out_has_none(overlap):
    f = _frame(1, overlap=overlap)
    a_in, a_out = x.arm_head(f, "in"), x.arm_head(f, "out")
    assert a_in["pass"] and a_in["eig_err"] < 1e-10
    assert a_out["pass"] and a_out["eig_err"] < 1e-10
    lam = np.linalg.eigvals(a_in["Kp"])
    lam0 = np.linalg.eigvals(f["K"])
    big = lambda v: np.sort_complex(v[np.argsort(-np.abs(v))][:f["Cq"].shape[1]])
    assert np.allclose(big(lam), big(lam0), atol=1e-8)
    assert np.linalg.norm(a_out["Kp"] @ a_out["Kp"]) < 1e-10 * np.linalg.norm(f["K"]) ** 2   # nilpotent
    assert a_in["edit"] ** 2 + a_out["edit"] ** 2 == pytest.approx(1.0, abs=1e-10)   # the two blocks are orthogonal
    assert a_in["omega"] == pytest.approx(1 - a_in["edit"] ** 2, abs=1e-10)


def test_a_wrong_edit_fails_its_known_answer(monkeypatch):
    f = _frame(2)
    monkeypatch.setattr(x, "split", lambda f: (f["K"] * 0.5, f["K"] * 0.5))
    assert not x.arm_head(f, "in")["pass"]


def test_reading_table():
    assert x.reading_of("lower", "as its controls") == "copying needs the transport block"
    assert x.reading_of("as its controls", "lower") == "copying needs the re-read block"
    assert x.reading_of("lower", "lower") == "both"
    assert x.reading_of("higher", "as its controls") == "neither, beyond damage"
    with pytest.raises(x.X20dError):
        x.arm_head(_frame(), "flip")
