"""C8′ (s1′b) (`design-C8ps1b.md`): the wrapper points (s1)'s code at BKM_3 and adds the MLP partition."""
import pytest

from trackC_writeup import c8ps1 as s1
from trackC_writeup import c8ps1b as sb

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO

KEYS = [f"gpt_neox.layers.{b}.{x}" for b in range(6) for x in
        ("mlp.dense_h_to_4h.weight", "mlp.dense_4h_to_h.bias", "attention.query_key_value.weight",
         "attention.dense.weight", "input_layernorm.weight")]
KEYS += ["gpt_neox.embed_in.weight", "gpt_neox.final_layer_norm.weight", "embed_out.weight"]


@pytest.fixture
def installed(monkeypatch):
    for name in ("ARM", "A_ROOT", "code_sha", "spec", "stored", "PARTITIONS"):
        monkeypatch.setattr(s1, name, getattr(s1, name))     # restored after the test
    orig_sha = s1.code_sha()
    sb.install()
    return orig_sha


def test_install_swaps_only_the_arm(installed):
    assert s1.ARM == "BKM_3" and s1.A_ROOT.parts[-2:] == ("n2", "BKM_3")
    assert s1.TWIN == "BK_3" and s1.STATES == (288, 304, 320, 352) and s1.THRESH == 0.5
    assert s1.P_READING_SHA == "39d72f9dc72f"                # BKM_3's S is pinned in (p); its records are (n2)'s
    assert s1.code_sha() == sb.code_sha() != installed       # (s1)'s records never pass these checks
    assert s1.PARTITIONS == ("L", "M", "P")
    assert s1.stored is sb.stored
    with pytest.raises(s1.C8ps1Refused):
        s1.stored("BKd158_3", 288, "val_0000")


def test_spec_p_and_the_others(installed):
    sp = s1.spec("P", KEYS)
    assert sorted(sp) == [f"M{b}" for b in range(6)] and all(len(g) == 2 for g in sp.values())
    assert sorted(s1.spec("M", KEYS)) == sorted(sb._spec_s1("M", KEYS)) == ["E", "LN", "MLP", "OV", "QK"]
    assert sorted(s1.spec("L", KEYS)) == [f"B{b}" for b in range(6)] + ["E"]
