"""C5 M1ac (`design-C5m1ac.md`): the label and sentence rules on planted values."""
import numpy as np
import pytest

pytest.importorskip("torch")
pytestmark = pytest.mark.deps

from trackC_writeup import c5_m1ac as m


def test_labels_and_sentence():
    assert m.label(0.6) == "before the break" and m.label(0.05) == "with or after the break" and m.label(0.3) == "part way" and m.label(None) == "not read"
    assert m.sentence(["part way", "part way", "before the break"]) == "part way"
    assert m.sentence(["part way", "before the break", "with or after the break"]) == "mixed"


def test_cell_f_is_the_share_of_512s_fall_at_256():
    def G(fin):
        g = np.ones((m.T if hasattr(m, "T") else 25, 4)); g[24] = fin
        return g.tolist()
    new = {(0, p): {"G_raw": G(0.9), "G_cen": G(0.9)} for p in m.V1}
    ref = {(0, s, p): {"G_raw": G(f), "G_cen": G(f)} for s, f in ((128, 0.99), (512, 0.6)) for p in m.V1}
    c = m.cell(new, ref, 0, "raw")
    assert abs(c["F"] - 0.25) < 1e-12 and c["label"] == "part way" and c["early_256"] is None
