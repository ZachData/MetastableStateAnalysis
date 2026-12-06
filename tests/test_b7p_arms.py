"""B7′ unit 1c (`trackB_circuit/b7p_arms.py`): the split plant against `sink_plant`, the pools,
the restricted set, the input check, and the arms on the small synthetic cloud."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from trackB_circuit import b7_activity as b7
from trackB_circuit import b7p_arms as ba
from trackB_circuit import b7p_sink as bp

pytestmark = pytest.mark.deps  # torch

CLOUD = (230, 260, 210, 250, 240, 220, 270)
CL, CH = 24, 6


@pytest.fixture(scope="module")
def cloud():
    rng = np.random.default_rng(42)
    return [torch.as_tensor(rng.uniform(0.2, 0.7, (CL, CH, n - 16))) for n in CLOUD]


@pytest.mark.parametrize("kind,variant,light", [("G2", "full", "none"), ("G1d", "full", "sub"),
                                                ("G3d", "leak", "sink"), ("G1d", "sparse", "sink")])
def test_mixed_plant_equals_sink_plant(cloud, kind, variant, light):
    """Choice 1: one content kind for both gives `sink_plant`'s stacks and truths exactly."""
    a = bp.sink_plant(kind, variant, cloud, CLOUD, 5, (10, 30), light)
    b = ba.mixed_plant(kind, kind, variant, cloud, CLOUD, 5, (10, 30), light)
    for (A, t), (B, u) in zip(a, b):
        assert torch.equal(A, B)
        assert {k: v for k, v in t.items() if not torch.is_tensor(v)} == {k: v for k, v in u.items() if not torch.is_tensor(v)}
        assert all(torch.equal(t[k], u[k]) for k in ("hidden_on", "pure_on", "partner"))


def test_mixed_plant_splits_content(cloud):
    """The light prompts take the light kind: G1d's frozen maps agree across layers through σ_l,
    G2's do not; heavy prompts keep their kind."""
    trs = [t for _, t in ba.mixed_plant("G2", "G1d", "full", cloud, CLOUD, 3, (10, 30), "none")]
    for t in trs:
        p = t["partner"].numpy()
        same = np.mean([np.isin(p[l + 1], p[l]).all(-1).mean() for l in range(CL - 1)])
        assert (same == 1.0) == (not t["heavy"]), (t["heavy"], same)


def test_pools():
    c = {"per_prompt": {"P": [0.9, 0.5, float("nan"), 0.3], "N0": [0.1, 0.2, float("nan"), 0.3],
                        "joint": [100.0, 300.0, 0.0, 100.0]}}
    r = ba.pools(c, [True, False, False, False])
    assert r["light_joint_share"] == pytest.approx(0.8)
    assert r["light"]["P"] == pytest.approx((0.5 * 300 + 0.3 * 100) / 400)
    assert r["light"]["N0"] == pytest.approx((0.2 * 300 + 0.3 * 100) / 400)
    assert r["heavy"]["P_minus_N0"] == pytest.approx(0.8)
    assert ba.pools(c, [True] * 4)["light"] is None


def test_restrict():
    found = [{"key": 34, "heads": [[5, 1, 0.5], [10, 3, 0.4]]}, {"key": 40, "heads": [[5, 1, 0.5], [22, 3, 0.4]]}, {"key": 3, "heads": [[21, 0, 0.3], [22, 1, 0.3]]},
             {"key": 9, "heads": [[20, 2, 0.3], [21, 2, 0.3]]}]
    assert ba.restrict(found) == [9, 34]
    assert ba.restrict([]) == []


def test_check_inputs_refuses_another_sink_code(monkeypatch, tmp_path):
    monkeypatch.setattr(bp, "code_sha", lambda: "000000000000")
    with pytest.raises(b7.B7Error, match="b7p_sink.py"):
        ba.check_inputs(tmp_path / "gate.json")
    monkeypatch.setattr(bp, "code_sha", lambda: ba.SINK_CODE)
    with pytest.raises(b7.B7Error, match="gate"):
        ba.check_inputs(tmp_path / "gate.json")


def test_sink_code_is_the_gates():
    """The module rests on `b7p_sink` at the unit-1b gate's code; a change there must be seen."""
    assert bp.code_sha() == ba.SINK_CODE


@pytest.fixture(scope="module")
def runs(cloud):
    return {arm: ba.arm_run(arm, cloud, CLOUD, 200 + len(arm), 7, n_boot=200, key_range=(10, 30))
            for arm in ("G16", "G16r", "G17n")}


def test_arm_sets_as_expected(runs):
    for arm, r in runs.items():
        assert r["S_as_expected"], (arm, r["prompts"])
        assert all(p["S"] == [] for p in r["prompts"] if not p["heavy"])
        assert len(r["mid_drop"]) == len(r["mid_no_drop"]) == len(bp.MIDDLE)


def test_drift_lights_persist_beyond_reshuffled(runs):
    """G16's five carry drift content, G16r's reshuffled: their pooled P − N0 differs that way."""
    def light(r):
        v = [c["pools"]["light"]["P_minus_N0"] for c in r["mid_drop"] if c.get("pools") and c["pools"]["light"]]
        return np.mean(v) if v else np.nan
    assert light(runs["G16"]) > light(runs["G16r"]) + 0.2, (light(runs["G16"]), light(runs["G16r"]))


def test_summarise(runs):
    s = ba.summarise("G16", [runs["G16"]])
    assert s["runs"] == 1 and s["mid_cells"] == len(bp.MIDDLE)
    assert s["reading"] in ("hides", "carries", "between", "not read")
    assert sum(s["descriptions"].values()) == s["mid_cells"]


def test_content_keep_08_is_g3d():
    """Choice 7: "G3d@0.8" is G3d (KEEP 0.8) on the same rng."""
    perms = np.stack([np.random.default_rng(1).permutation(CH) for _ in range(CL)])
    a = bp.content_maps("G3d", 200, CL, CH, np.random.default_rng(9), perms, [12])
    b = ba.content("G3d@0.8", 200, CL, CH, np.random.default_rng(9), perms, [12])
    assert np.array_equal(a, b)
    w = ba.content("G3d@0.25", 200, CL, CH, np.random.default_rng(9), perms, [12])
    same = np.mean([np.isin(w[l + 1], w[l]).mean() for l in range(CL - 1)])
    assert 0.2 < np.mean([(w[l + 1][np.argsort(perms[l + 1])] == w[l][np.argsort(perms[l])]).mean()
                          for l in range(CL - 1)]) < 0.32 and same > 0


def test_pools_n0_nan_with_rows():
    """#455 finding 4: a light prompt with joint rows but no N0 is left out of N0's weights."""
    c = {"per_prompt": {"P": [0.9, 0.5, 0.4], "N0": [0.1, float("nan"), 0.2], "joint": [100.0, 300.0, 100.0]}}
    r = ba.pools(c, [True, False, False])
    assert r["light"]["N0"] == pytest.approx(0.2) and r["light"]["joint_without_N0"] == 300.0
    assert r["light"]["P"] == pytest.approx((0.5 * 300 + 0.4 * 100) / 400)
