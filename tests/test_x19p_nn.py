"""X19a″'s statistics on constructed maps (no model, no data)."""
import numpy as np
import pytest

from trackC_writeup import x19p_nn as nn

pytestmark = pytest.mark.pure


def _Q(d=96, k=12, seed=0):
    return np.linalg.qr(np.random.default_rng(seed).standard_normal((d, k)))[0]


def test_fro2_and_sym_eigs_match_dense():
    rng = np.random.default_rng(1)
    O, V = rng.standard_normal((80, 8)), rng.standard_normal((8, 80))
    M = O @ V
    assert abs(nn.fro2(O, V) - np.sum(M ** 2)) < 1e-9 * np.sum(M ** 2)
    dense = np.linalg.eigvalsh(0.5 * (M + M.T))
    fast = np.sort(nn.sym_eigs(O, V))
    top = np.sort(dense[np.argsort(-np.abs(dense))[:16]])
    assert np.max(np.abs(top - fast)) < 1e-9 * np.abs(dense).max()


def test_normal_repulsion_and_nilpotent():
    rng = np.random.default_rng(2)
    Q = _Q()
    s = nn.stats(*nn.planted(Q, rng, 0.0)[:2])
    assert s["eta"] < 1e-12 and s["e2_sym"] <= 1e-12 and s["e2"] == 0.0 and s["num_absc"] <= 1e-12
    s = nn.stats(*nn.planted(Q, rng, 1.0)[:2])
    assert s["eta"] > nn.ETA_NIL and 0.3 < s["e2_sym"] < 0.7


def test_planted_share_and_dense_schur():
    rng = np.random.default_rng(3)
    Q = _Q()
    O, V, X = nn.planted(Q, rng, 0.6)
    s = nn.stats(O, V)
    assert abs(s["eta"] - 0.6) < 1e-9
    assert abs(nn.eta_dense_schur(O @ V) - s["eta"]) < nn.SCHUR_TOL
    assert s["e2"] == 0.0                     # the spectrum is -D's whatever N is


def test_general_map_eta_against_schur():
    rng = np.random.default_rng(4)
    O, V = rng.standard_normal((60, 10)), rng.standard_normal((10, 60))
    assert abs(nn.eta_dense_schur(O @ V) - nn.stats(O, V)["eta"]) < nn.SCHUR_TOL


def test_labels():
    assert nn.label_eta(0.55, 0.7) == "strongly non-normal"
    assert nn.label_eta(0.05, 0.2) == "near-normal"
    assert nn.label_eta(0.3, 0.6) == "partial"
    assert nn.label_sym(0.1, 0.35) == "repulsive as a quadratic form"
    assert nn.label_sym(0.4, 0.6) == "indefinite"
    assert nn.label_sym(0.65, 0.9) == "attractive as a quadratic form"
    assert nn.label_sym(0.3, 0.5) == "not separated"
    assert nn.reading_of("indefinite") == "spectral only"
    assert nn.reading_of("repulsive as a quadratic form") == "a repulsive field"
    assert nn.reading_of("not separated") == "not separated"


def test_weights_sha_reads_contents_not_names(tmp_path):
    """CodeRabbit on #486, round 2: the gate binds to the checkpoint's bytes, not only to equal E2."""
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"\x00" * 64)
    a = nn.weights_sha(tmp_path)
    (tmp_path / "model.safetensors").write_bytes(b"\x00" * 63 + b"\x01")
    assert nn.weights_sha(tmp_path) != a
    (tmp_path / "model.safetensors").unlink()
    with pytest.raises(nn.Refused):
        nn.weights_sha(tmp_path)
