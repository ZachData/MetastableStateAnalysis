"""trackC_writeup/x22_stagec1.py: the sign-keeping edit adds alpha times each head's own OV map.
Needs the real torch/transformers: ``SMOKE_REAL_DEPS=1 pytest -m smoke``."""
import numpy as np
import pytest

from trackC_writeup import x22_stagec1 as s

pytestmark = pytest.mark.smoke

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")


def test_keep_adds_alpha_times_the_heads_own_map():
    plain, model = s.x19t.build(s.x19t.cfg("H8"), 1), s.x19t.build(s.x19t.cfg("H8"), 1)
    if not hasattr(model.config, "num_attention_heads"):
        pytest.skip("no head count on this transformers' config")
    s.edit(model, "keep", 1.0)
    for (_, h, q, o, dh, d), (_, _, q1, o1, _, _) in zip(s.c0.heads_of(plain), s.c0.heads_of(model)):
        _, _, V, O = s.c0.parts(q, o, h, dh, d)
        _, _, V1, O1 = s.c0.parts(q1, o1, h, dh, d)
        M0, M1 = (O @ V).numpy(), (O1 @ V1).numpy()
        assert np.allclose(M1 - M0, M0, atol=1e-5 * np.linalg.norm(M0))
