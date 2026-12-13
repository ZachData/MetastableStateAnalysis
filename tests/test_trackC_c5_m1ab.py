"""C5 M1ab (`design-C5m1ab.md`): the labels and the sentence rule on planted cells."""
import pytest

pytest.importorskip("torch")
pytestmark = pytest.mark.deps

from trackC_writeup import c5_m1ab as m


def test_labels():
    assert m.label(0.7) == "mostly present at init" and m.label(0.1) == "mostly learned" and m.label(0.3) == "partly" and m.label(None) == "not read"


def test_sentence_needs_two_of_three():
    assert m.sentence(["partly", "partly", "mostly learned"]) == "partly"
    assert m.sentence(["partly", "mostly learned", "mostly present at init"]) == "mixed"
    assert m.sentence(["not read", "not read", "not read"]) == "not read"


def test_cell_q_is_the_share_present_at_init():
    import numpy as np
    G0 = np.ones((m.T, 3)); G0[24] = 0.9                       # init: final cosine 0.9 -> fall 0.1
    Gs = np.ones((m.T, 3)); Gs[24] = 0.6                       # later: fall 0.4
    new = {(0, s, p): {"G_raw": G0.tolist(), "G_cen": G0.tolist()} for s in m.STEPS for p in m.V1}
    later = {(0, s, p): {"G_raw": Gs.tolist(), "G_cen": Gs.tolist()} for s in m.LATER for p in m.V1}
    c = m.cell(new, later, 0, "raw")
    assert abs(c["Q"]["4000"] - 0.25) < 1e-12 and c["early"]["0"] is None and c["early"]["4000"] == 24
