"""s4p_u2_fig: the plotted series is the reader's (3-point median of the max over heads), and a step
cache that disagrees with its reading's peak refuses."""
import json

import pytest

from trackS_subspace import s4p_u2_fig as f
from trackS_subspace.s4 import med3, rise_fall

pytestmark = pytest.mark.pure


def _run(tmp_path, vals):
    d = tmp_path / "Tu4_plain_s0"
    (d / "steps").mkdir(parents=True)
    for i, v in enumerate(vals):
        probe = {f"{r}_max": v * (k + 1) for k, r in enumerate(f.ROLES)}
        (d / "steps" / f"step{i * 10}.json").write_text(json.dumps({"step": i * 10, "probe": probe}))
    return d


def test_series_is_the_median_rise_fall_reads(tmp_path):
    vals = [0.01, 0.02, 0.5, 0.03, 0.2, 0.25, 0.22, 0.1]       # a lone spike at step 20 the median drops
    s = f.series(_run(tmp_path, vals))
    m = [t[2] for t in s["prefix"]]
    assert m == [float(x) for x in med3(vals)]
    step, _, peak = max(s["prefix"], key=lambda t: t[2])
    assert peak == pytest.approx(rise_fall(vals, [t[0] for t in s["prefix"]])["peak"])
    assert step == 50


def test_mismatched_reading_refuses(tmp_path):
    s = f.series(_run(tmp_path, [0.01, 0.02, 0.3, 0.3, 0.1]))
    good = {"roles": {r: {"peak": max(t[2] for t in s[r]),
                          "peak_step": max(s[r], key=lambda t: t[2])[0]} for r in f.ROLES}}
    f.check_against_reading(s, good)
    bad = json.loads(json.dumps(good))
    bad["roles"]["self"]["peak_step"] = 40
    with pytest.raises(f.FigRefused):
        f.check_against_reading(s, bad)


def test_cache_sha_tracks_the_step_files(tmp_path):
    d = _run(tmp_path, [0.01, 0.2, 0.1])
    a = f.cache_sha(d)
    (d / "steps" / "step10.json").write_text(json.dumps({"step": 10, "probe": {f"{r}_max": 0.9 for r in f.ROLES}}))
    assert f.cache_sha(d) != a
