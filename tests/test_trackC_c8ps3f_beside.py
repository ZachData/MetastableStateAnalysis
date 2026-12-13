"""C8′ (s3f) post hoc beside (`c8ps3f_beside.py`): the state comparison on planted tensors."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.deps

from trackC_writeup import c8ps3f_beside as b


def _state(m, v, step=256):
    return {0: {"step": step, "exp_avg": torch.tensor(m), "exp_avg_sq": torch.tensor(v)}}


def test_identical_states_read_one():
    rng = np.random.default_rng(0)
    m, v = rng.normal(size=200), rng.uniform(1e-6, 1e-4, 200)
    r = b.compare(_state(m, v), _state(m, v), lambda i: "mlp")["mlp"]
    assert r["sqrt_v_corr"] == pytest.approx(1.0) and r["dir_cos"] == pytest.approx(1.0)
    assert r["dir_norm_ratio"] == pytest.approx(1.0) and r["n_tensors"] == 1


def test_scaled_m_keeps_direction_and_scales_norm():
    rng = np.random.default_rng(1)
    m, v = rng.normal(size=100), rng.uniform(1e-6, 1e-4, 100)
    r = b.compare(_state(m, v), _state(2 * m, v), lambda i: "attn")["attn"]
    assert r["dir_cos"] == pytest.approx(1.0) and r["dir_norm_ratio"] == pytest.approx(2.0)


def test_unrelated_m_has_low_cosine_and_mismatched_params_refuse():
    rng = np.random.default_rng(2)
    v = rng.uniform(1e-6, 1e-4, 4000)
    r = b.compare(_state(rng.normal(size=4000), v), _state(rng.normal(size=4000), v), lambda i: "x")["x"]
    assert abs(r["dir_cos"]) < 0.1 and r["sqrt_v_corr"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        b.compare({0: {}}, {1: {}}, lambda i: "x")
