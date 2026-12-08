"""C8′ (s1′d) (`design-C8ps1d.md`): the mirrored rule R_home′, the joint label, the install guard."""
import pytest

from trackC_writeup import c8ps1 as s1
from trackC_writeup import c8ps1c as sc
from trackC_writeup import c8ps1d as sd

pytestmark = pytest.mark.deps  # imports trackA_force.a1a for REPO

NAMES = ("ARM", "A_ROOT", "code_sha", "spec", "stored", "PARTITIONS", "P_OUT", "P_READING_SHA",
         "builder_check")


def _ci(nu, w=0.1):
    return (nu, [nu - w, nu + w])


def test_replicates_d_is_opposite_to_bkm3s_side():
    # side +: BKM_3 above BKd158_3; BKd158_3b replicates if its CI lies below BKM_3's point
    assert sd.replicates_d(1, [0.2, 0.5], 0.60) and not sd.replicates_d(1, [0.5, 0.7], 0.60)
    assert sd.replicates_d(-1, [0.45, 0.7], 0.36) and not sd.replicates_d(-1, [0.2, 0.4], 0.36)


def _case(new_nus):
    nu_d = {f"G{i}": 0.0 for i in range(10)}
    nu_m = {g: _ci(0.5) for g in nu_d}                      # D = all ten, side +
    nu_new = {g: _ci(x) for g, x in zip(nu_d, new_nus)}
    return nu_new, nu_m, nu_d


@pytest.mark.parametrize("n_rep,label", [(10, sc.DOSE), (8, sc.DOSE), (7, sc.PARTLY), (3, sc.PARTLY),
                                         (2, sc.ARMS), (0, sc.ARMS)])
def test_r_home_d_cuts(n_rep, label):
    # a replicate sits at BKd158_3's 0.0 (CI below BKM_3's 0.5); a non-replicate at BKM_3's 0.5
    r = sd.r_home_d(True, *_case([0.0] * n_rep + [0.5] * (10 - n_rep)))
    assert r["R_home_d"] == label and r["k"] == n_rep


def test_r_home_d_check_failed_and_mismatch():
    assert sd.r_home_d(False, *_case([0.0] * 10))["R_home_d"] == s1.CHECK_FAILED
    nu_new, nu_m, nu_d = _case([0.0] * 10)
    nu_new.pop("G3")
    with pytest.raises(sd.C8ps1dRefused):
        sd.r_home_d(True, nu_new, nu_m, nu_d)


def test_bkd158_3_against_itself_replicates():
    """BKd158_3's own ν (a narrow CI at its point) replicates on every D group."""
    nu_m = {"B0": _ci(0.36), "B1": _ci(0.60), "E": _ci(0.40)}
    nu_d = {"B0": 0.57, "B1": 0.39, "E": 0.40}
    nu_new = {g: _ci(x, 0.01) for g, x in nu_d.items()}
    r = sd.r_home_d(True, nu_new, nu_m, nu_d)
    assert r["D"] == {"B0": -1, "B1": 1} and r["R_home_d"] == sc.DOSE


@pytest.mark.parametrize("c,d,j", [(sc.DOSE, sc.DOSE, sd.JOINT_DOSE), (sc.DOSE, sc.ARMS, sd.JOINT_ARM),
                                   (sc.ARMS, sc.PARTLY, sd.JOINT_ARM), (sc.PARTLY, sc.DOSE, sd.JOINT_MIXED),
                                   (s1.CHECK_FAILED, sc.DOSE, s1.CHECK_FAILED)])
def test_joint(c, d, j):
    assert sd.joint(c, d) == j


def test_install_refuses_before_u1_s(monkeypatch):
    for name in NAMES:
        monkeypatch.setattr(s1, name, getattr(s1, name))
    monkeypatch.setattr(sd, "RERUN_SHA", None)
    with pytest.raises(sd.C8ps1dRefused):
        sd.install()
    monkeypatch.setattr(sd, "RERUN_SHA", "0" * 12)
    sd.install()
    assert s1.ARM == "BKd158_3b" and s1.A_ROOT.parts[-2:] == ("s1d", "BKd158_3")
    assert s1.builder_check is sc.builder_check and s1.stored is sd.stored
    assert s1.code_sha() == sd.code_sha() != sc.code_sha()
    with pytest.raises(s1.C8ps1Refused):
        s1.stored("BKd158_3", 288, "val_0000")


def test_cli_keeps_u1_and_u2_records_apart(monkeypatch):
    """U1's `rerun-records` and U2's `records --partition` must not share a name."""
    seen = []
    monkeypatch.setattr(sd, "records", lambda a: seen.append(("u1", a.out)) or 0)
    monkeypatch.setattr(sd, "install", lambda: seen.append(("u2-install",)))
    monkeypatch.setattr(s1, "main", lambda argv: seen.append(("u2", tuple(argv))) or 0)
    assert sd.main(["rerun-records", "--out", "x"]) == 0
    assert sd.main(["records", "--out", "y", "--partition", "M"]) == 0
    assert seen == [("u1", "x"), ("u2-install",), ("u2", ("records", "--out", "y", "--partition", "M"))]
