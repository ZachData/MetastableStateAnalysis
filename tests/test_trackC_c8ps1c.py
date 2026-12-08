"""C8′ (s1′c) (`design-C8ps1c.md`): the wrapper points (s1)'s code at BKM_3b; R_home counts sides."""
import numpy as np
import pytest

from trackC_writeup import c8ps1 as s1
from trackC_writeup import c8ps1b as sb
from trackC_writeup import c8ps1c as sc

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO

NAMES = ("ARM", "A_ROOT", "code_sha", "spec", "stored", "PARTITIONS", "P_OUT", "P_READING_SHA",
         "builder_check")


@pytest.fixture
def installed(monkeypatch):
    for name in NAMES:
        monkeypatch.setattr(s1, name, getattr(s1, name))     # restored after the test
    orig = s1.code_sha()
    sb.install()
    sb_sha = s1.code_sha()
    sc.install()
    return orig, sb_sha


def test_install_swaps_only_the_arm(installed):
    orig, sb_sha = installed
    assert s1.ARM == "BKM_3b" and s1.A_ROOT.parts[-2:] == ("pearly", "BKM_3")
    assert s1.B_ROOT.parts[-2:] == ("n2", "BK_3") and s1.TWIN == "BK_3"
    assert s1.STATES == (288, 304, 320, 352) and s1.THRESH == 0.5 and s1.BAR_TAU == "9.61e-05"
    assert s1.P_READING_SHA == "d1da4ace88f3" and s1.P_OUT.name == "2026-12-07-pearly"
    assert len({s1.code_sha(), sb_sha, orig}) == 3          # earlier records never pass these checks
    assert s1.PARTITIONS == ("L", "M", "P") and s1.spec is sb.spec
    assert s1.stored is sc.stored and s1.builder_check is sc.builder_check
    for arm in ("BKM_3", "BKd158_3"):
        with pytest.raises(s1.C8ps1Refused):
            s1.stored(arm, 288, "val_0000")


def test_install_is_idempotent(installed):
    sc.install()
    assert s1.ARM == "BKM_3b" and s1.builder_check is sc.builder_check and sc._builder_s1 is not sc.builder_check


def _ci(nu, w=0.1):
    return (nu, [nu - w, nu + w])


def test_differing_and_sides():
    nu_m = {"B0": _ci(0.36), "B1": _ci(0.60), "E": _ci(0.40)}
    nu_d = {"B0": 0.57, "B1": 0.39, "E": 0.40}
    assert sc.differing(nu_m, nu_d) == {"B0": -1, "B1": 1}


def test_replicates_is_one_sided():
    assert sc.replicates(1, [0.45, 0.7], 0.39) and not sc.replicates(1, [0.3, 0.7], 0.39)
    assert sc.replicates(-1, [0.2, 0.5], 0.57) and not sc.replicates(-1, [0.6, 0.8], 0.57)
    assert not sc.replicates(1, [0.1, 0.3], 0.39)           # excluded, but on the other side


def _case(new_nus):
    nu_d = {f"G{i}": 0.0 for i in range(10)}
    nu_m = {g: _ci(0.5) for g in nu_d}                      # D = all ten, side +
    nu_new = {g: _ci(x) for g, x in zip(nu_d, new_nus)}
    return nu_new, nu_m, nu_d


@pytest.mark.parametrize("n_rep,label", [(10, sc.DOSE), (8, sc.DOSE), (7, sc.PARTLY), (3, sc.PARTLY),
                                         (2, sc.ARMS), (0, sc.ARMS)])
def test_r_home_cuts(n_rep, label):
    r = sc.r_home(True, *_case([0.5] * n_rep + [0.05] * (10 - n_rep)))
    assert r["R_home"] == label and r["k"] == n_rep and len(r["D"]) == 10
    assert np.isclose(r["f"], n_rep / 10)


def test_r_home_check_failed_and_empty():
    assert sc.r_home(False, *_case([0.5] * 10))["R_home"] == s1.CHECK_FAILED
    nu = {"G": _ci(0.0)}
    r = sc.r_home(True, nu, nu, {"G": 0.0})
    assert r["R_home"] == sc.NONE and r["f"] is None


def test_r_home_refuses_mismatched_groups():
    nu_new, nu_m, nu_d = _case([0.5] * 10)
    nu_new.pop("G0")
    with pytest.raises(s1.C8ps1Refused):
        sc.r_home(True, nu_new, nu_m, nu_d)


def test_d_from_the_pinned_readings_is_the_designs():
    """The design's hand count: D = B0 … B5, M0, M1, M2, M4, M5 (E and M3 not)."""
    if not (s1.DATA / sc.S1B[0]).exists():
        pytest.skip("pinned readings live in the main tree's data/")
    from trackC_writeup import c8po as co
    rb = co._pinned(*sc.S1B)
    fake = {"pass": True, "partitions": rb["partitions"]}
    nu_new, nu_m, nu_d, ok = sc.home_inputs(fake)
    assert ok and sorted(sc.differing(nu_m, nu_d)) == [f"B{b}" for b in range(6)] + ["M0", "M1", "M2", "M4", "M5"]
    assert sc.r_home(ok, nu_new, nu_m, nu_d)["R_home"] == sc.DOSE   # BKM_3 against itself replicates
