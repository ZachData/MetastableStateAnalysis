"""C8′'s parameterised foreign-state trainer (`trackC_writeup/c8pforeign_train.py`, X1c): state H against (s3g)'s."""
import json

import numpy as np
import pytest

from trackC_writeup import c4_train as ct
from trackC_writeup import c8pforeign_train as tf
from trackC_writeup import c8ps3g_train as tg3
from trackC_writeup import c8ps3v_train as tv

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO


@pytest.fixture(autouse=True)
def _h():
    tf.use("H")


def test_state_h_is_g_with_its_own_seed_names_and_root():
    assert tf.SEED_F == 5 and tf.SEED_F not in (1, 2, 3, 4) and tf.RUNS == ("H256", "XH_3", "XH0_3")
    assert tf.ROOT != tg3.ROOT and tf.ROOT.name == "s3h"
    for a, b in (("H256", "G256"), ("XH_3", "XG_3"), ("XH0_3", "XG0_3")):
        assert (tf.START[a], tf.UNTIL[a], tf.SAVES[a], tf.HIGH[a]) == (tg3.START[b], tg3.UNTIL[b], tg3.SAVES[b], tg3.HIGH[b])
    for s in range(257, 353):
        assert tf.rate("XH_3", s) == tv.rate("XA_3", s) and tf.rate("XH0_3", s) == 1.0
    assert tf.lr_of("H256", 100) == ct.lr_pythia(99) and tf.lr_of("XH_3", 257) == pytest.approx(1.58e-3)


def test_seeds_already_run_are_refused():
    for bad in ("F", "G", "Z"):
        with pytest.raises(tf.C8pForeignRefused):
            tf.use(bad)


def test_h_order_is_a_foreign_bijection_unlike_f_and_g():
    from trackC_writeup import c8ps3f_train as tf3
    perm = tf.f_order()
    assert len(perm) == 256 * 1024 and np.array_equal(np.sort(perm), np.arange(256 * 1024))
    assert not np.array_equal(perm, tg3.f_order()) and not np.array_equal(perm, tf3.f_order())


def test_gate_logic_is_s3gs():
    import torch
    rng = np.random.default_rng(0)
    names = ["gpt_neox.layers.0.mlp.dense_h_to_4h.weight", "gpt_neox.layers.0.attention.query_key_value.weight",
             "gpt_neox.layers.0.input_layernorm.weight"]
    st = {i: {"step": torch.tensor(256.), "exp_avg": torch.tensor(rng.normal(size=20)),
              "exp_avg_sq": torch.tensor(rng.random(20))} for i in range(3)}
    args = ({"state": st}, {"state": st}, names, [6.5] * 12, [6.5] * 12)
    assert tf.gate_of(*args) == tg3.gate_of(*args) and tf.gate_of(*args)["passed"]


def test_file_sha256_and_write_once_gate(tmp_path):
    import inspect
    p = tmp_path / "x.bin"
    p.write_bytes(b"abc")
    assert tf.file_sha256(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    src = inspect.getsource(tf.gate)
    assert "write-once" in src and "state256.sha256" in src
    assert "state256_sha256" in inspect.getsource(tf._start_state)
