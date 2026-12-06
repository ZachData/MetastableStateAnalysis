"""Figure 13's record (`trackC_writeup/c2_grid.py`) as the tracked table holds it: one value per
step and depth, on A5's grid, after the check against A5's seed 0. The producer itself reads
`data/phase12`, which CI does not have."""
import json

import pytest

pytestmark = pytest.mark.deps  # a1a's imports, torch
from trackA_force.a1a import RUNS, STEPS
from trackC_writeup import c2_grid as g
from trackC_writeup import numbers as n


def test_the_phase2_map_covers_the_grid():
    assert tuple(g.P2_RUNS) == STEPS == tuple(RUNS)


def test_the_table_holds_a_value_per_step_and_depth():
    k = {name: v["value"] for name, v in json.loads(n.TABLE.read_text())["keys"].items()}
    assert tuple(k["lxs.steps"]) == n.GRID
    for key, depth in (("lxs.eff_rank", g.STATES), ("lxs.mass", g.STATES), ("lxs.de", g.STATES - 1),
                       ("lxs.schur", g.BLOCKS), ("lxs.schur_sc", g.BLOCKS), ("lxs.frac_rep", g.BLOCKS)):
        assert len(k[key]) == len(n.GRID) and all(len(row) == depth for row in k[key]), key
    assert k["lxs.a5_pass"] and k["lxs.a5_rel"] <= k["lxs.a5_tol"] and k["lxs.a5_V"] == k["s0.V"]
    assert all(0 <= m <= 1 for row in k["lxs.mass"] for m in row)
    assert all(0 <= f <= 1 and (f * 1024).is_integer() for row in k["lxs.frac_rep"] for f in row)


def test_the_size_correction_as_drawn():
    """Blocked 116 (i) (b), checked against the record's own block sizes (/challenge-pr on #444):
    the drawn ratio is log₁₀ schur_cond − ½ log₁₀(d₊/d₋); 46 cells flip sign, all within ±0.04;
    blocks 1–23 at 256–2000 are negative; and the ½ leaves the size ratio in it (r > 0.95)."""
    import numpy as np
    rec = json.loads((g.OUT / "grid.json").read_text()) if (g.OUT / "grid.json").is_file() else None
    if rec is None:
        pytest.skip("the grid record is in the main tree's data/ only")
    st = rec["steps"]
    raw = np.array([rec["log10_schur"][str(s)] for s in st])
    sc = np.array([rec["schur_size_corrected"][str(s)] for s in st])
    L = np.log10(np.array([rec["schur_dims"][str(s)]["attract"] for s in st], float)
                 / np.array([rec["schur_dims"][str(s)]["repulse"] for s in st], float))
    assert np.allclose(sc, raw - 0.5 * L, rtol=0, atol=1e-12)
    flips = np.sign(sc) != np.sign(raw)
    assert flips.sum() == 46 and np.abs(raw[flips]).max() < 0.04
    rows = [st.index(s) for s in (256, 512, 1000, 2000)]
    assert np.all(sc[rows][:, 1:24] < 0)
    assert np.corrcoef(sc.ravel(), L.ravel())[0, 1] > 0.95


def test_the_share_of_repulsive_directions_as_drawn():
    """Blocked 116′ (b): the panel's share is the Schur split's d₋ / (d₊ + d₋); flat at ½ (within
    0.012) through step 128; above ½ in every block 1–23 at 256–2000; it correlates −0.979 with
    log₁₀ schur_cond."""
    import numpy as np
    rec = json.loads((g.OUT / "grid.json").read_text()) if (g.OUT / "grid.json").is_file() else None
    if rec is None:
        pytest.skip("the grid record is in the main tree's data/ only")
    st = rec["steps"]
    F = np.array([rec["frac_repulsive"][str(s)] for s in st])
    da = np.array([rec["schur_dims"][str(s)]["attract"] for s in st], float)
    dr = np.array([rec["schur_dims"][str(s)]["repulse"] for s in st], float)
    assert np.allclose(F, dr / (da + dr), rtol=0, atol=1e-12)
    assert np.abs(F[: st.index(128) + 1] - 0.5).max() < 0.012
    rows = [st.index(s) for s in (256, 512, 1000, 2000)]
    assert np.all(F[rows][:, 1:24] > 0.5)
    raw = np.array([rec["log10_schur"][str(s)] for s in st])
    assert abs(np.corrcoef(raw.ravel(), F.ravel())[0, 1] + 0.979) < 0.001


def _plant(tmp, monkeypatch, bump=0.0, v_known=None):
    """A fake A5 seed 0 and Phase 1 tree: two tokens, E₁ rising over 25 states, so V = 0."""
    recs = tmp / "recs"
    recs.mkdir()
    e = [0.5 + 0.01 * i for i in range(g.STATES)]
    for s in STEPS:
        for p in g.V1:
            d = tmp / "p1" / f"{s}_{p}"
            d.mkdir(parents=True)
            (d / "tokens.txt").write_text("  0  a\n  1  b\n")
            mine = [x * (1 + bump) if (s, p) == (STEPS[3], g.V1[0]) else x for x in e]
            (d / "energies.json").write_text(json.dumps({"layers": [{"energies": {"1.0": x}} for x in mine]}))
            (d / "layer_metrics.csv").write_text("layer,energy_beta1.0\n" + "".join(f"{i},{x!r}\n" for i, x in enumerate(mine)))
            (recs / f"step{s}_{p}.json").write_text(json.dumps({"tokens": ["a", "b"], "e1": e}))
    (tmp / "gate.json").write_text(json.dumps({"known_answer": {"V": v_known or [0] * len(STEPS)}}))
    monkeypatch.setattr(g, "RECS", recs)
    monkeypatch.setattr(g, "GATE0", tmp / "gate.json")
    monkeypatch.setattr(g, "run_dir", lambda s, p: tmp / "p1" / f"{s}_{p}")


def test_the_check_passes_on_a5s_own_numbers(tmp_path, monkeypatch):
    _plant(tmp_path, monkeypatch)
    assert g.check_a5()["pass"]


@pytest.mark.parametrize("bump, v_known", [(1e-3, None), (0.0, [1] + [0] * (len(STEPS) - 1))])
def test_the_check_refuses_an_energy_off_tolerance_or_another_v(tmp_path, monkeypatch, bump, v_known):
    _plant(tmp_path, monkeypatch, bump, v_known)
    with pytest.raises(g.GridRefused):
        g.check_a5()
