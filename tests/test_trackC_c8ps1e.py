"""C8′ (s1′e) (`design-C8ps1e.md`): the rule R_home_e, the install, the CLI, the order-R trainer's recipe."""
import json

import pytest

from trackC_writeup import c8ps1 as s1
from trackC_writeup import c8ps1c as sc
from trackC_writeup import c8ps1e as se
from trackC_writeup import c8ps1e_train as te

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO

NAMES = ("ARM", "TWIN", "A_ROOT", "B_ROOT", "code_sha", "spec", "stored", "PARTITIONS", "P_OUT",
         "P_READING_SHA", "builder_check")


def _ci(nu, w=0.1):
    return (nu, [nu - w, nu + w])


def _case(mr, dr=0.0):
    """Order 3: BKM_3 at 0.5 (CI ± 0.1), BKd158_3 at 0.0, so D3 = all ten, side +. Order R: BKd158_R at
    ``dr``; BKM_R at the values ``mr``."""
    nu_d3 = {f"G{i}": 0.0 for i in range(10)}
    nu_m3 = {g: _ci(0.5) for g in nu_d3}
    nu_dr = {g: _ci(dr, 0.05) for g in nu_d3}
    nu_mr = {g: _ci(x) for g, x in zip(nu_d3, mr)}
    return nu_mr, nu_dr, nu_m3, nu_d3


@pytest.mark.parametrize("n_rep,label", [(10, se.DOSE_E), (8, se.DOSE_E), (7, se.PARTLY_E), (3, se.PARTLY_E),
                                         (2, se.ORDER_E), (0, se.ORDER_E)])
def test_r_home_e_cuts(n_rep, label):
    # a replicate: BKM_R at 0.5, its CI above BKd158_R's 0.0; a non-replicate: BKM_R at 0.05, CI covering 0.0
    r = se.r_home_e(True, *_case([0.5] * n_rep + [0.05] * (10 - n_rep)))
    assert r["R_home_e"] == label and r["k"] == n_rep and r["f"] == n_rep / 10


def test_r_home_e_reads_order_r_against_its_own_new_arm():
    """The bar is BKM_R's CI against BKd158_R's point, not against BKd158_3's: shift both order-R arms
    by the same amount and nothing changes."""
    a = se.r_home_e(True, *_case([0.5] * 6 + [0.05] * 4))
    b = se.r_home_e(True, *_case([0.8] * 6 + [0.35] * 4, dr=0.3))
    assert a["replicate"] == b["replicate"] and a["R_home_e"] == b["R_home_e"] == se.PARTLY_E


def test_r_home_e_reversed_and_mirrored_beside():
    nu_mr, nu_dr, nu_m3, nu_d3 = _case([-0.5] + [0.5] * 9)
    r = se.r_home_e(True, nu_mr, nu_dr, nu_m3, nu_d3)
    assert r["beside"]["reversed"] == ["G0"] and "G0" in r["not_replicate"]
    assert r["beside"]["D_R"]["G0"] == -1 and r["beside"]["new_on_R"] == []
    # BKd158_R's CI [−0.05, 0.05] lies below BKM_R's 0.5 on the nine replicates: mirrored there too
    assert r["beside"]["mirrored_replicate"] == [f"G{i}" for i in range(1, 10)]


def test_r_home_e_negative_side():
    """D3 side −1 (BKM_3 below BKd158_3, as B0, B3, B4, M0, M4): a replicate needs BKM_R's CI wholly
    below BKd158_R's point; mirrored needs BKd158_R's CI wholly above BKM_R's point (#475 review 1, 6)."""
    nu_d3 = {"G0": 0.5, "G1": 0.5, "G2": 0.5}
    nu_m3 = {g: _ci(0.0) for g in nu_d3}                     # CI [−0.1, 0.1] below 0.5: side −1
    nu_dr = {"G0": _ci(0.5, 0.05), "G1": _ci(0.5, 0.05), "G2": _ci(0.0, 0.05)}
    nu_mr = {"G0": _ci(0.0), "G1": _ci(0.45), "G2": _ci(0.5)}
    r = se.r_home_e(True, nu_mr, nu_dr, nu_m3, nu_d3)
    assert r["D3"] == {"G0": -1, "G1": -1, "G2": -1}
    # G0: CI [−0.1, 0.1] below 0.5, replicates; G1: CI [0.35, 0.55] holds 0.5, misses; G2: reversed
    assert r["replicate"] == ["G0"] and r["not_replicate"] == ["G1", "G2"]
    assert r["beside"]["reversed"] == ["G2"] and r["beside"]["D_R"]["G2"] == 1
    # mirrored: BKd158_R's CI [0.45, 0.55] above BKM_R's 0.0 (G0) but not above 0.45 (G1)
    assert r["beside"]["mirrored_replicate"] == ["G0"]
    assert r["R_home_e"] == se.PARTLY_E and r["k"] == 1


def test_r_home_e_check_failed_empty_and_mismatch():
    assert se.r_home_e(False, *_case([0.5] * 10))["R_home_e"] == s1.CHECK_FAILED
    nu_mr, nu_dr, nu_m3, nu_d3 = _case([0.5] * 10)
    same = {g: 0.5 for g in nu_d3}
    assert se.r_home_e(True, nu_mr, nu_dr, nu_m3, same)["R_home_e"] == sc.NONE
    nu_dr.pop("G3")
    with pytest.raises(se.C8ps1eRefused):
        se.r_home_e(True, nu_mr, nu_dr, nu_m3, nu_d3)


def test_install_refuses_before_u1_s_and_points_at_order_r(monkeypatch):
    for name in NAMES:
        monkeypatch.setattr(s1, name, getattr(s1, name))
    pins = {}
    monkeypatch.setattr(se, "s_sha", lambda: dict(pins))
    with pytest.raises(se.C8ps1eRefused):
        se.install("BKM_R")
    pins.update(BKM_R="0" * 12, BKd158_R=None)
    se.install("BKM_R")
    with pytest.raises(se.C8ps1eRefused):
        se.install("BKd158_R")
    pins.update(BKd158_R="1" * 12)
    with pytest.raises(se.C8ps1eRefused):
        se.install("BKM_3")
    for arm in se.ARMS:
        se.install(arm)
        assert s1.ARM == arm and s1.TWIN == "BK_R" and s1.B_ROOT.parts[-2:] == ("opp", "BK_R")
        assert s1.A_ROOT == se.ROOTS[arm] and s1.builder_check is sc.builder_check and s1.stored is se.stored
        assert s1.P_READING_SHA == pins[arm] and s1.P_OUT.name == arm and s1.code_sha() == se.code_sha() != sc.code_sha()
        other = [a for a in se.ARMS if a != arm][0]
        with pytest.raises(s1.C8ps1Refused):
            s1.stored(other, 288, "val_0000")
        with pytest.raises(s1.C8ps1Refused):
            s1.stored("BK_3", 288, "val_0000")


def test_cli_routes_u1_u2_u3(monkeypatch):
    seen = []
    monkeypatch.setattr(se, "arm_records", lambda a: seen.append(("u1", a.out)) or 0)
    monkeypatch.setattr(se, "home", lambda a: seen.append(("u3", a.out)) or 0)
    monkeypatch.setattr(se, "install", lambda arm: seen.append(("u2-install", arm)))
    monkeypatch.setattr(s1, "main", lambda argv: seen.append(("u2", tuple(argv))) or 0)
    assert se.main(["arm-records", "--out", "x"]) == 0
    assert se.main(["--arm", "BKd158_R", "records", "--out", "y", "--partition", "M"]) == 0
    assert se.main(["home", "--out", "z"]) == 0
    assert seen == [("u1", "x"), ("u2-install", "BKd158_R"), ("u2", ("records", "--out", "y", "--partition", "M")),
                    ("u3", "z")]
    with pytest.raises(se.C8ps1eRefused):
        se.main(["records", "--out", "y", "--partition", "M"])


def test_trainer_rate_and_saves():
    assert te.ARMS == ("BKd158_R",) and te.SEED_ORDER == 1 and te.until("BKd158_R") == 352
    assert te.SAVES["BKd158_R"] == (272, 280, 288, 304, 320, 336, 352)
    assert te.rate("BKd158_R", 257) == te.rate("BKd158_R", 272) == 1.58
    assert te.rate("BKd158_R", 273) == te.rate("BKd158_R", 352) == 1.0
    for s in (256, 353):
        with pytest.raises(te.C8ps1eTrainRefused):
            te.rate("BKd158_R", s)
    assert te.EARLY6 == se.STATES6


def _meta(tmp_path, **kw):
    m = {"init": ["A0", 256, "moments as B_K (c4pdf_bk._moments)"], "seed_order": 1, "factor": 1.4227,
         "window": [257, 272], "until": 352, "saves": [272, 280, 288, 304, 320, 336, 352],
         "perm_sha256": "83bd16f5e932", "n_micro": 512, "compile": True}
    m.update(kw)
    d = tmp_path / "c8p" / "n1" / "BKM_R"
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps(m))
    return tmp_path


def test_check_recipe_copies_bkm_r_and_refuses_another(tmp_path):
    rec = te.check_recipe("BKd158_R", _meta(tmp_path))
    assert rec["recipe_of"] == "BKM_R" and rec["factor"] == 1.58 and rec["base_perm_sha256"] == "83bd16f5e932"
    for bad in ({"seed_order": 2}, {"factor": 1.58}, {"saves": [288]}, {"window": [257, 288]}):
        with pytest.raises(te.C8ps1eTrainRefused):
            te.check_recipe("BKd158_R", _meta(tmp_path, **bad))


def test_pins_file_is_outside_the_code_hash():
    """Pinning the second arm's S must not change the hash the first arm's hybrids carry."""
    assert se.PINS.name == "c8ps1e_pins.py" and se.PINS.exists() and set(se.s_sha()) == set(se.ARMS)
    import inspect
    assert "c8ps1e_pins" not in inspect.getsource(se.code_sha)
