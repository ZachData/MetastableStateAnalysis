"""C8′ (warm′): the anchor's record guard."""
import pytest

from trackC_writeup import c8pwarm_anchor as an

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO


def test_check_rec_refuses_another_arm_or_step(tmp_path):
    good = {"code": an.op.code_sha(), "deps": an.op.deps(), "arm": "S256", "step": 256, "source": str(an.CK),
            "item_sha": "x"}
    an._check_rec(good, "x", tmp_path / "f")
    for k, v in (("arm", "BK"), ("step", 288), ("item_sha", "y"), ("source", "/elsewhere")):
        with pytest.raises(an.C8pwarmAnchorRefused):
            an._check_rec({**good, k: v}, "x", tmp_path / "f")
