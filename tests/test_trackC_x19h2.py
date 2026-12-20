"""X19h″ (`trackC_writeup/x19h2.py`): the half flip's spectrum, the cell and pair rules, the headline."""
import numpy as np
import pytest

from trackC_writeup import x19h2 as x

pytestmark = pytest.mark.deps  # imports c10_u3_run (torch-free at import) and S2's helpers


def _frame(seed=0, d=12, k=4):
    rng = np.random.default_rng(seed)
    Bq, Cq = rng.standard_normal((d, k)), rng.standard_normal((d, k))
    return {"Bq": Bq, "Cq": Cq, "K": Bq @ Cq.T}


@pytest.mark.parametrize("seed", range(5))
def test_half_flip_zeroes_negative_real_parts_and_keeps_the_rest(seed):
    from trackC_writeup import c10_u3_run as u3
    f = _frame(seed)
    a = u3.arm_head(f)
    U = a["Ub"]
    ev = np.linalg.eigvals(U.T @ f["K"] @ U)
    evz = np.linalg.eigvals(U.T @ x.half_core(f, a["Kp"]) @ U)
    want = np.where(ev.real < 0, 1j * ev.imag, ev)
    key = lambda z: (round(z.real, 6), round(z.imag, 6))
    assert np.allclose(sorted(evz, key=key), sorted(want, key=key), atol=1e-8)
    zk = x.z_known(f, a)
    assert zk["min_re"] >= -x.Z_RE_TOL and zk["imag_err"] <= 1e-8
    # half the flip's edit, exactly
    assert np.isclose(np.linalg.norm(x.half_core(f, a["Kp"]) - f["K"]), 0.5 * np.linalg.norm(a["Kp"] - f["K"]))


def test_cell_label_against_both_nulls():
    n1, n2 = [-0.1, 0.0, 0.1], [-0.2, 0.05]
    assert x.cell_label(0.11, n1, n2) == "raises"
    assert x.cell_label(-0.21, n1, n2) == "lowers"
    assert x.cell_label(0.09, n1, n2) == "inside"
    assert x.cell_label(0.1, n1, n2) == "inside"            # ties are inside


def test_pair_reading():
    assert x.pair_reading({1000: "raises", 2000: "raises"}) == "raises"
    assert x.pair_reading({1000: "inside", 2000: "inside"}) == "inside"
    assert x.pair_reading({1000: "lowers", 2000: "inside"}) == "partial (lowers at 1000)"
    assert x.pair_reading({1000: "raises", 2000: "lowers"}) == "partial (raises at 1000; lowers at 2000)"


def test_headline():
    cells_in = {f"{s}/{n}/{e}": "inside" for s in x.STEPS for n in x.SETS for e in x.EDITS}
    rd = {f"{n}/{e}": "inside" for n in x.SETS for e in x.EDITS}
    assert x.headline(rd, cells_in) == "not shown"
    one = dict(cells_in, **{"1000/paper/t": "raises"})
    assert x.headline(dict(rd, **{"paper/t": "partial (raises at 1000)"}), one) == "single cells"
    assert x.headline(dict(rd, **{"floor/z": "lowers"}), one) == "reaches IOI (floor/z lowers)"


def test_alpha_for():
    assert x.alpha_for(6.0, 12.0) == 0.5
    with pytest.raises(x.X19h2Error):
        x.alpha_for(1.0, 0.0)


def test_steps_sets_and_draws_are_the_design_s():
    assert x.STEPS == (1000, 2000) and x.SETS == ("paper", "floor") and x.EDITS == ("t", "z") and x.N_DRAW == 40
