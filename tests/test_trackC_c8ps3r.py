"""C8′ (s3r)'s reader (`trackC_writeup/c8ps3r.py`): the design's wording tables, the spike check, the summary, and the
meta.json check."""
import pytest

from trackC_writeup import c8ps3r as rr

pytestmark = pytest.mark.pure


@pytest.mark.parametrize("Sf,want", [(2.5, rr.FLIP_KEEPS), (5.0, rr.FLIP_KEEPS), (0.5, rr.FLIP_REMOVES),
                                     (0.0, rr.FLIP_REMOVES), (1.0, rr.GRADED), (2.49, rr.GRADED)])
def test_describe_flip(Sf, want):
    assert rr.describe_flip(Sf) == want


@pytest.mark.parametrize("SF,want", [(0.5, rr.F_REMOVES), (-0.1, rr.F_REMOVES), (2.5, rr.F_KEEPS),
                                     (4.0, rr.F_KEEPS), (0.51, rr.GRADED), (2.0, rr.GRADED)])
def test_describe_F(SF, want):
    assert rr.describe_F(SF) == want


def test_spike_pattern_constants_and_check():
    assert (rr.E_RISE, rr.KEEP, rr.GONE) == (0.852, 0.86, 0.11)
    assert abs(rr.NEAR - 0.802) < 1e-12 and abs(rr.LOW - 0.652) < 1e-12
    assert rr.spike_check(0.85, 1.0) == "holds" and rr.spike_check(0.85, 0.5) == "fails"
    assert rr.spike_check(0.60, 0.05) == "holds" and rr.spike_check(0.60, 0.3) == "fails"
    assert rr.spike_check(0.70, 0.5) == "no prediction"


def test_summarise_corners_ratios_and_pairing():
    n = 64
    sf = [0.0] * (n // 2) + [1.0] * (n // 2)          # mean 0.5, CI straddles the bar
    sF = [3.0] * n
    sE = [5.0] * n
    sl = [0.1] * n
    s = rr.summarise(sf, sF, sE, sl)
    assert s["S_f"] == 0.5 and s["S_F"] == 3.0 and s["S_E"] == 5.0
    assert s["wording_flip"] == rr.FLIP_REMOVES and s["wording_F"] == rr.F_KEEPS
    assert set(s["corners_flip"]) == {rr.FLIP_REMOVES, rr.GRADED} and not s["same_at_every_corner"]
    assert abs(s["S_f_over_S_E"] - 0.1) < 1e-12 and abs(s["paired"]["f_minus_l"]["mean"] - 0.4) < 1e-12
    assert abs(s["paired"]["F_minus_l"]["mean"] - 2.9) < 1e-12
    with pytest.raises(rr.C8ps3rRefused):
        rr.summarise(sf, sF[:-1], sE, sl)


def _meta(run):
    grp, mode = rr.tr.RUNS[run]
    n = rr.tr.GROUP_COUNTS[grp]
    fsha = "9ba935b612d2ff" if mode == "flip" else "1b50632026ffaa"
    mx = {"weights_bit_equal": True, "moments_bit_equal": True, "opt_step": [256], "foreign_group": grp,
          "mode": mode, "n_swapped": n}
    if mode == "flip":
        mx["delta"] = {"n": n, "size_ratio": [0.99999, 1.00001], "cos_with_swap": [-1.0, -0.99999]}
    return {"seed_order": rr.tr.SEED_ORDER, "perm_sha256": "f35f66d80f48", "foreign_group": grp, "mode": mode,
            "high": list(range(257, 273)), "from": 256, "until": 352, "mix": mx, "swapped_names": ["x"] * n,
            "sources": {"foreign_sha256": fsha, "own_sha256": "2f00c06adeb6ff"}}


def test_meta_ok_and_its_refusals():
    for run in rr.RUNS:
        assert rr.meta_ok(_meta(run), run)
    m = _meta("XMf_3")
    m["mix"]["delta"]["cos_with_swap"] = [-1.0, 0.0]
    assert not rr.meta_ok(m, "XMf_3")
    m = _meta("XMf_3")
    m["sources"]["foreign_sha256"] = "1b50632026ff"                                # F256's state for the flip
    assert not rr.meta_ok(m, "XMf_3")
    m = _meta("XMF_3")
    m["sources"]["foreign_sha256"] = "9ba935b612d2"                                # T288_3's for the F256 arm
    assert not rr.meta_ok(m, "XMF_3")
    m = _meta("XMF_3")
    m["mix"]["n_swapped"] = 12
    assert not rr.meta_ok(m, "XMF_3")


def test_pins():
    assert rr.S3P_READ == ("trackC/c8p/2026-12-16-s3p/read.json", "d4e15de32922")
    assert rr.OUT == "trackC/c8p/2026-12-16-s3r" and rr.RUNS == ("XMf_3", "XMF_3")
