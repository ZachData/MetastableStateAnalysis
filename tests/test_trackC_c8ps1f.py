"""C8′ (s1′f) (`design-C8ps1f.md`): the gate, the second arm's span, R_size (with the design's planted
dose/size calibration on the real order-R shares), the cache guard, the install and the CLI."""
import json
import math
import random

import pytest

from trackC_writeup import c8ps1 as s1
from trackC_writeup import c8ps1c as sc
from trackC_writeup import c8ps1f as sf

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO

NAMES = ("ARM", "TWIN", "A_ROOT", "B_ROOT", "code_sha", "spec", "stored", "PARTITIONS", "P_OUT",
         "P_READING_SHA", "builder_check")

#: (s1′e)'s per-group ν and 95 % CI at τ 9.61e-05 (rounded to 4 places), from
#: `2026-12-08-s1e/BKM_R/reading.json` (sha256 9f98d3434afe) and `BKd158_R/reading.json` (ab0c393fe464)
NU_M = {'B0': (0.4412, [0.3651, 0.5116]), 'B1': (0.4963, [0.4158, 0.5887]), 'B2': (-0.0588, [-0.162, 0.0307]),
        'B3': (-0.1507, [-0.252, -0.0648]), 'B4': (0.1654, [0.0418, 0.2653]), 'B5': (0.5441, [0.4692, 0.6358]),
        'E': (0.4559, [0.3867, 0.5385]), 'M0': (0.4779, [0.4, 0.5485]), 'M1': (0.5772, [0.4949, 0.673]),
        'M2': (0.4632, [0.3797, 0.5543]), 'M3': (0.0699, [0.0071, 0.1379]), 'M4': (0.2647, [0.1754, 0.3435]),
        'M5': (0.4779, [0.4022, 0.5768])}
NU_D = {'B0': (0.5185, [0.4838, 0.5528]), 'B1': (0.3728, [0.3385, 0.4085]), 'B2': (-0.17, [-0.2055, -0.1405]),
        'B3': (0.2272, [0.1969, 0.2553]), 'B4': (0.3666, [0.3461, 0.3865]), 'B5': (0.2453, [0.2241, 0.2675]),
        'E': (0.3951, [0.3627, 0.4311]), 'M0': (0.5561, [0.5221, 0.5908]), 'M1': (0.5094, [0.4716, 0.5461]),
        'M2': (0.1282, [0.1053, 0.1533]), 'M3': (0.1923, [0.1663, 0.2166]), 'M4': (0.3554, [0.3333, 0.3766]),
        'M5': (0.1645, [0.1457, 0.184])}
D_R = {'B0': -1, 'B1': 1, 'B2': 1, 'B3': -1, 'B4': -1, 'B5': 1, 'M0': -1, 'M2': 1, 'M3': -1, 'M4': -1, 'M5': 1}
S_M, S_D = 1.0625, 5.60546875


def _planted(S_x, at, jitter=None):
    """X's shares: each group at the dose point (ν_D) or the size point (ν_S), CI as wide as BKM_R's
    on each side; off D_R, at BKM_R's. ``jitter`` (a Random) moves each point by N(0, CI width / 3.92)."""
    w = sf.weight(S_x, S_M, S_D)
    out = {}
    for g, (nm, ci) in NU_M.items():
        nd = NU_D[g][0]
        c = nd if at == "dose" else nm + w * (nd - nm)
        if jitter is not None:
            c += jitter.gauss(0, (ci[1] - ci[0]) / 3.92)
        out[g] = (c, [c - (nm - ci[0]), c + (ci[1] - nm)])
    return out


def test_d_r_is_s1e_s():
    r = sf.r_size(True, True, NU_M, NU_D, NU_M, S_M, S_M, S_D)
    assert r["D_R"] == D_R and len(r["D_R"]) == 11 and r["w"] == 0.0


@pytest.mark.parametrize("S_x", [0.8, 1.06, 1.59])
def test_calibration_planted_dose_and_size(S_x):
    """The design's gate (CLAUDE.md calibration): on the real ν_M, ν_D and BKM_R's CI widths, X planted
    at ν_D reads "the dose's" and at ν_S "the size's or the window's", at both ends of the gate and at S_M."""
    d = sf.r_size(True, True, NU_M, NU_D, _planted(S_x, "dose"), S_x, S_M, S_D)
    s = sf.r_size(True, True, NU_M, NU_D, _planted(S_x, "size"), S_x, S_M, S_D)
    assert d["R_size"] == sf.DOSE_S and d["k_size"] == 0
    assert s["R_size"] == sf.SIZE_S and s["k_dose"] == 0


def test_calibration_with_noise_is_recorded():
    """Beside the gate: with each planted point jittered by its CI's sd, the right label at S_X 0.8 and
    1.06 ≥ 95 % of 500 draws, at 1.59 ≥ 70 % (measured 2026-12-09 before any of X's records: 0.99/1.00,
    0.97/0.99, 0.75/0.83 over 2000; the gate's top end is where the rule is weakest)."""
    rng = random.Random(0)
    for S_x, bar in ((0.8, 0.95), (1.06, 0.95), (1.59, 0.7)):
        for at, want in (("dose", sf.DOSE_S), ("size", sf.SIZE_S)):
            n = sum(sf.r_size(True, True, NU_M, NU_D, _planted(S_x, at, rng), S_x, S_M, S_D)["R_size"] == want
                    for _ in range(500))
            assert n / 500 >= bar, (S_x, at, n)


def test_place_four_cases_both_sides():
    # side +1: ν_D 0.0 below ν_S 0.5
    assert sf.place(1, [-0.1, 0.1], 0.0, 0.5) == "dose"
    assert sf.place(1, [-0.5, -0.3], 0.0, 0.5) == "dose"       # beyond the dose point counts as the dose's
    assert sf.place(1, [0.4, 0.6], 0.0, 0.5) == "size"
    assert sf.place(1, [0.1, 0.4], 0.0, 0.5) == "between"
    assert sf.place(1, [-0.1, 0.6], 0.0, 0.5) == "neither"
    # side −1: the mirror (ν_D 0.0 above ν_S −0.5)
    assert sf.place(-1, [-0.1, 0.1], 0.0, -0.5) == "dose"
    assert sf.place(-1, [-0.6, -0.4], 0.0, -0.5) == "size"
    assert sf.place(-1, [-0.4, -0.1], 0.0, -0.5) == "between"
    assert sf.place(-1, [-0.6, 0.1], 0.0, -0.5) == "neither"


def _toy(n_dose, n_size, n_between=0):
    """10 groups, ν_M 0.5 (CI ± 0.1), ν_D 0.0 (side +1), S_X = S_M (ν_S = ν_M)."""
    g = [f"G{i}" for i in range(10)]
    nm = {x: (0.5, [0.4, 0.6]) for x in g}
    nd = {x: (0.0, [-0.05, 0.05]) for x in g}
    kinds = ["dose"] * n_dose + ["size"] * n_size + ["between"] * n_between
    kinds += ["neither"] * (10 - len(kinds))
    ci = {"dose": [-0.05, 0.05], "size": [0.45, 0.55], "between": [0.2, 0.3], "neither": [-0.1, 0.6]}
    nx = {x: (sum(ci[k]) / 2, ci[k]) for x, k in zip(g, kinds)}
    return nm, nd, nx


@pytest.mark.parametrize("nd,ns,nb,label", [
    (6, 0, 0, sf.DOSE_S), (6, 2, 0, sf.DOSE_S), (6, 3, 0, sf.NOT_SEP), (5, 0, 0, sf.NOT_SEP),
    (0, 6, 0, sf.SIZE_S), (2, 6, 0, sf.SIZE_S), (3, 6, 0, sf.NOT_SEP), (0, 0, 10, sf.NOT_SEP),
    (4, 4, 2, sf.NOT_SEP)])
def test_r_size_cuts(nd, ns, nb, label):
    r = sf.r_size(True, True, *_toy(nd, ns, nb), S_M, S_M, S_D)
    assert r["R_size"] == label and (r["k_dose"], r["k_size"], r["k_between"]) == (nd, ns, nb)
    assert r["k_neither"] == 10 - nd - ns - nb


def test_r_size_failed_unmatched_mismatch():
    t = _toy(10, 0)
    assert sf.r_size(False, True, *t, S_M, S_M, S_D)["R_size"] == s1.CHECK_FAILED
    assert sf.r_size(True, False, *t, S_M, S_M, S_D)["R_size"] == sf.NOT_MATCHED
    nm, nd, nx = t
    nx.pop("G3")
    with pytest.raises(sf.C8ps1fRefused):
        sf.r_size(True, True, nm, nd, nx, S_M, S_M, S_D)


def test_size_point_moves_with_w():
    """ν_S is interpolated in ln S: at S_X = S_D it is ν_D, at S_M it is ν_M; inside the gate |w| ≤ 0.24."""
    assert sf.weight(S_D, S_M, S_D) == pytest.approx(1.0) and sf.weight(S_M, S_M, S_D) == 0.0
    lo, hi = sf.GATE[0] * S_M, sf.GATE[1] * S_M
    assert max(abs(sf.weight(x, S_M, S_D)) for x in (lo, hi)) < 0.25
    r = sf.r_size(True, True, NU_M, NU_D, NU_M, S_D, S_M, S_D)
    assert all(r["nu_S"][g] == pytest.approx(NU_D[g][0]) for g in D_R)


def test_gate_bounds():
    assert sf.gate(0.797, S_M)["matched"] and sf.gate(1.59, S_M)["matched"]
    assert not sf.gate(0.79, S_M)["matched"] and not sf.gate(1.6, S_M)["matched"]
    g = sf.gate(1.0, S_M)
    assert g["lo"] == pytest.approx(0.796875) and g["hi"] == pytest.approx(1.59375)


def test_second_span():
    # too large an excess → a shorter window; too small → longer
    a = sf.second_span(1.8, S_M, S_D)
    assert a["span"] is not None and a["span"] < 8
    exact = 8 + (math.log(S_M) - math.log(1.8)) * 8 / (math.log(S_D) - math.log(1.8))
    assert a["exact"] == pytest.approx(exact) and a["span"] == round(exact)
    b = sf.second_span(0.5, S_M, S_D)
    assert b["span"] is not None and b["span"] > 8
    assert sf.second_span(S_D, S_M, S_D)["span"] is None
    assert sf.second_span(0.0, S_M, S_D)["span"] is None
    assert sf.second_span(1e-12, S_M, S_D)["span"] is None         # span past 15 (it nears 16 only as S_X → 0)
    assert sf.second_span(2.5, S_M, S_D)["span"] is None           # span below 1: from S_X ≈ 2.2 no second arm
    assert sf.second_span(5.5, S_M, S_D)["span"] is None


def test_guard_cache(tmp_path):
    out = tmp_path / "BKd158h_R"
    assert sf.guard_cache(out, "BKd158h_R") == 0
    f = out / "records" / "L" / "in_B0" / "step288.json"
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps({"arm": "BKd158h_R", "twin": "BK_R"}))
    assert sf.guard_cache(out, "BKd158h_R") == 1
    g = out / "records" / "L" / "in_B1" / "step288.json"
    g.parent.mkdir(parents=True)
    g.write_text(json.dumps({"arm": "BKd158_R", "twin": "BK_R"}))
    with pytest.raises(sf.C8ps1fRefused):
        sf.guard_cache(out, "BKd158h_R")
    with pytest.raises(sf.C8ps1fRefused):
        sf.guard_cache(tmp_path / "BKM_R", "BKd158h_R")


def test_install_refuses_before_pin_and_points_at_x(monkeypatch):
    for name in NAMES:
        monkeypatch.setattr(s1, name, getattr(s1, name))
    pins = {"BKd158h_R": None}
    monkeypatch.setattr(sf, "s_sha", lambda: dict(pins))
    with pytest.raises(sf.C8ps1fRefused):
        sf.install("BKd158h_R")
    with pytest.raises(sf.C8ps1fRefused):
        sf.install("BKd158_R")
    pins["BKd158h_R"] = "0" * 12
    sf.install("BKd158h_R")
    assert s1.ARM == "BKd158h_R" and s1.TWIN == "BK_R" and s1.B_ROOT.parts[-2:] == ("opp", "BK_R")
    assert s1.A_ROOT.parts[-2:] == ("s1f", "BKd158h_R") and s1.builder_check is sc.builder_check
    assert s1.P_READING_SHA == "0" * 12 and s1.P_OUT.name == "BKd158h_R"
    assert s1.code_sha() == sf.code_sha() != sc.code_sha() and s1.stored is sf.stored
    with pytest.raises(s1.C8ps1Refused):
        s1.stored("BKd158_R", 288, "val_0000")


def test_cli_routes_and_refuses_unmatched(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(sf, "arm_records", lambda a: seen.append(("u1", a.out)) or 0)
    monkeypatch.setattr(sf, "size", lambda a: seen.append(("u3", a.out)) or 0)
    monkeypatch.setattr(sf, "install", lambda arm: seen.append(("install", arm)))
    monkeypatch.setattr(s1, "main", lambda argv: seen.append(("u2", tuple(argv))) or 0)
    gate = {"ok": False}
    monkeypatch.setattr(sf, "gate_passed", lambda arm: gate["ok"])
    out = str(tmp_path / "BKd158h_R")
    assert sf.main(["arm-records", "--out", "x"]) == 0
    with pytest.raises(sf.C8ps1fRefused):
        sf.main(["--arm", "BKd158h_R", "ka", "--out", out])
    gate["ok"] = True
    assert sf.main(["--arm", "BKd158h_R", "records", "--out", out, "--partition", "M"]) == 0
    with pytest.raises(sf.C8ps1fRefused):
        sf.main(["--arm", "BKd158h_R", "ka", "--out", str(tmp_path / "other")])
    assert sf.main(["size", "--out", "z"]) == 0
    assert seen[0] == ("u1", "x") and ("u2", ("records", "--out", out, "--partition", "M")) in seen
    assert seen[-1] == ("u3", "z")


def test_pins_outside_the_hash_and_c8ps1_untouched():
    import inspect
    assert sf.PINS.exists() and set(sf.s_sha()) == set(sf.ARMS)
    assert "c8ps1f_pins" not in inspect.getsource(sf.code_sha)
    assert sf.SAME_META == tuple(f for f in __import__("trackC_writeup.c8ps1e", fromlist=["x"]).SAME_META
                                 if f != "window")


def test_second_arm_tables():
    """(s1′g)'s X′ has its own trainer, root, records, S directory and design; X's stay as they were."""
    from trackC_writeup import c8ps1f_train as tf
    from trackC_writeup import c8ps1g_train as tg
    assert sf.ARMS[:2] == ("BKd158h_R", "BKd158q_R")
    assert sf._trainer("BKd158h_R") is tf and sf._trainer("BKd158q_R") is tg
    assert sf.ROOTS["BKd158q_R"] == tg.ROOT / "BKd158q_R" and sf.ROOTS["BKd158h_R"] == tf.ROOT / "BKd158h_R"
    assert sf.RECS["BKd158h_R"] == "trackC/c8p/2026-12-09-s1f/arm" and sf.RECS["BKd158q_R"].endswith("s1g/arm")
    assert sf.s_out("BKd158h_R") == "trackC/c8p/2026-12-09-s1f/s/BKd158h_R"
    assert sf.DESIGNS["BKd158q_R"].endswith("design-C8ps1g.md")
    with pytest.raises(sf.C8ps1fRefused):
        sf._trainer("BKd158_R")


def test_install_second_arm(monkeypatch):
    for name in NAMES:
        monkeypatch.setattr(s1, name, getattr(s1, name))
    monkeypatch.setattr(sf, "s_sha", lambda: {"BKd158h_R": "a" * 12, "BKd158q_R": "b" * 12})
    sf.install("BKd158q_R")
    assert s1.ARM == "BKd158q_R" and s1.A_ROOT.parts[-2:] == ("s1g", "BKd158q_R")
    assert s1.P_OUT.parts[-3:] == ("2026-12-09-s1g", "s", "BKd158q_R") and s1.P_READING_SHA == "b" * 12


def test_s1h_arms_tables():
    from trackC_writeup import c8ps1h_train as th
    assert sf.H3 == th.ARMS and all(sf._trainer(a) is th for a in sf.H3)
    for a in sf.H3:
        assert sf.ROOTS[a] == th.ROOT / a and sf.s_out(a) == f"trackC/c8p/2026-12-09-s1h/s/{a}"
        assert sf.RECS[a] == "trackC/c8p/2026-12-09-s1h/arm" and sf.DESIGNS[a].endswith("design-C8ps1h.md")


def test_skip_arm_tables():
    from trackC_writeup import c8ps2h_train as tk
    assert sf.SK == "BKd158sk_R" and sf._trainer(sf.SK) is tk and sf.ROOTS[sf.SK] == tk.ROOT / sf.SK
    assert sf.s_out(sf.SK) == "trackC/c8p/2026-12-09-s2h/s/BKd158sk_R" and sf.DESIGNS[sf.SK].endswith("C8ps2h.md")


def test_guard_cache_refuses_a_foreign_known_answer(tmp_path):
    out = tmp_path / "BKd158h_R"
    out.mkdir()
    (out / "ka.json").write_text(json.dumps({"rows": [{"arm": "BKd158_R"}, {"arm": "BK_R"}]}))
    with pytest.raises(sf.C8ps1fRefused):
        sf.guard_cache(out, "BKd158h_R")
    (out / "ka.json").write_text(json.dumps({"rows": [{"arm": "BKd158h_R"}, {"arm": "BK_R"}]}))
    assert sf.guard_cache(out, "BKd158h_R") == 0


def test_cli_refuses_two_outs(monkeypatch, tmp_path):
    monkeypatch.setattr(sf, "install", lambda arm: None)
    monkeypatch.setattr(sf, "gate_passed", lambda arm: True)
    monkeypatch.setattr(s1, "main", lambda argv: 0)
    a, b = str(tmp_path / "BKd158h_R"), str(tmp_path / "BKM_R")
    with pytest.raises(sf.C8ps1fRefused):
        sf.main(["--arm", "BKd158h_R", "records", "--out", a, "--out", b, "--partition", "M"])
    with pytest.raises(sf.C8ps1fRefused):
        sf.main(["--arm", "BKd158h_R", "records", f"--out={a}", "--partition", "M"])
