"""C8′ (s3q)'s reader (`trackC_writeup/c8ps3q.py`): the design's wording table, the summary, and the meta.json check."""
import pytest

from trackC_writeup import c8ps3q as rq

pytestmark = pytest.mark.pure


@pytest.mark.parametrize("Sr,So,want", [
    (0.3, 4.0, rq.FRAGILE), (0.5, 0.1, rq.FRAGILE), (0.0, 1.0, rq.FRAGILE),
    (3.0, 3.0, rq.CONTENT_OTHER_KEEPS), (2.5, 2.5, rq.CONTENT_OTHER_KEEPS),
    (3.0, 0.2, rq.CONTENT_OTHER_NEEDED), (2.5, 0.5, rq.CONTENT_OTHER_NEEDED),
    (1.0, 3.0, rq.GRADED), (3.0, 1.0, rq.GRADED), (0.51, 0.1, rq.GRADED),
])
def test_describe_first_match(Sr, So, want):
    assert rq.describe(Sr, So) == want


def test_summarise_corners_ratios_and_pairing():
    n = 64
    sr = [0.0] * (n // 2) + [1.0] * (n // 2)          # mean 0.5, CI straddles the bar
    so = [3.0] * n
    sE = [5.0] * n
    sl = [0.1] * n
    s = rq.summarise(sr, so, sE, sl)
    assert s["S_r"] == 0.5 and s["S_o"] == 3.0 and s["S_E"] == 5.0 and abs(s["S_l"] - 0.1) < 1e-12
    assert s["wording"] == rq.FRAGILE and not s["same_at_every_corner"]
    assert set(s["corner_wordings"]) == {rq.FRAGILE, rq.GRADED}
    assert abs(s["S_r_over_S_E"] - 0.1) < 1e-12 and abs(s["paired"]["r_minus_l"]["mean"] - 0.4) < 1e-12
    with pytest.raises(rq.C8ps3qRefused):
        rq.summarise(sr, so[:-1], sE, sl)


def _meta(run):
    grp, mode = rq.tq.RUNS[run]
    n = rq.tq.GROUP_COUNTS[grp]
    mx = {"weights_bit_equal": True, "moments_bit_equal": True, "opt_step": [256], "foreign_group": grp,
          "mode": mode, "n_swapped": n}
    m = {"seed_order": rq.tq.SEED_ORDER, "perm_sha256": "f35f66d80f48", "foreign_group": grp, "mode": mode,
         "high": list(range(257, 273)), "from": 256, "until": 352, "mix": mx, "swapped_names": ["x"] * n,
         "sources": {"foreign_sha256": "9ba935b612d2ff", "own_sha256": "2f00c06adeb6ff"}}
    if mode == "random":
        mx.update(seed=0, delta={"n": n, "size_ratio": [0.99999, 1.00001]})
        m["seed_delta"] = 0
    return m


def test_meta_ok_and_its_refusals():
    for run in rq.RUNS:
        assert rq.meta_ok(_meta(run), run)
    m = _meta("XMr_3")
    m["mix"]["delta"]["size_ratio"] = [0.9, 1.0]
    assert not rq.meta_ok(m, "XMr_3")
    m = _meta("XMr_3")
    m["seed_delta"] = 1
    assert not rq.meta_ok(m, "XMr_3")
    m = _meta("XMo_3")
    m["mode"] = "random"
    assert not rq.meta_ok(m, "XMo_3")
    m = _meta("XMo_3")
    m["mix"]["n_swapped"] = 24
    assert not rq.meta_ok(m, "XMo_3")


def test_pins():
    assert rq.S3P_READ == ("trackC/c8p/2026-12-16-s3p/read.json", "54ca24b03c29")
    assert rq.OUT == "trackC/c8p/2026-12-16-s3q" and rq.RUNS == ("XMr_3", "XMo_3")


def test_names_ok_on_the_mlp_and_other_groups():
    mlp = [f"gpt_neox.layers.{l}.mlp.{k}.{w}" for l in range(6) for k in ("dense_h_to_4h", "dense_4h_to_h")
           for w in ("weight", "bias")]
    assert rq.names_ok(mlp, "mlp") and not rq.names_ok(mlp, "other")
    assert not rq.names_ok(mlp[:-1] + mlp[:1], "mlp")
    assert len(rq.group_helper_sha()) == 12
