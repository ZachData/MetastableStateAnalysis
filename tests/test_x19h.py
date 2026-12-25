"""X19h's pure parts (`design-X19h.md`): the IOI set, the rule, the head-set statistic."""
import numpy as np
import pytest

from trackC_writeup import x19h as x

pytestmark = pytest.mark.pure


def test_ioi_set_is_balanced_and_fixed():
    items = x.ioi_set()
    assert len(items) == x.N_PROMPTS
    assert sum(it["order"] == "ABBA" for it in items) == x.N_PROMPTS // 2
    for it in items:
        assert it["io"] != it["s"]
        assert it["text"].count(it["s"]) == 2 and it["text"].count(it["io"]) == 1
        assert it["text"].endswith(" to")
    assert x.set_sha(items) == "15dc9e8d575e"             # the set the design names


def test_rule_gate_and_window():
    acc = {512: (0.6, 0.55, 0.65), 1000: (0.45, 0.4, 0.5), 2000: (0.3, 0.25, 0.35), 4000: (0.9, 0.85, 0.95)}
    med = {512: 0.5, 1000: 0.1, 2000: 0.2, 4000: 0.3}
    r = x.rule(acc, med)
    assert r["t_ioi"] == 2000 and r["replicated"] and r["t_ov"] == 1000 and r["reading"] == "same window"
    r = x.rule(acc, {512: 0.5, 1000: 0.4, 2000: 0.4, 4000: 0.05})
    assert r["reading"] == "same window"                  # 4000 / 2000 is a factor 2: the window's edge
    r = x.rule(acc, {512: 0.05, 1000: 0.4, 2000: 0.4, 4000: 0.3})
    assert r["reading"] == "apart"
    acc2 = {**acc, 2000: (0.45, 0.4, 0.52)}
    assert x.rule(acc2, med)["reading"] == "not replicated"   # upper bound not below chance
    acc3 = {256: (0.2, 0.15, 0.25), **acc}
    assert x.rule(acc3, {**med, 256: 0.9})["reading"] == "not replicated"   # floor outside [1000, 3000]


def test_set_statistic_null_and_plant():
    rng = np.random.default_rng(0)
    e = rng.uniform(0, 1, 384)
    members = list(range(17))
    assert 0.0 <= x.set_diff(e, members) <= 1.0
    e2 = e.copy()
    e2[members] = 0.0
    r = x.set_rank(e2, members, rng, n_sets=500)
    assert r["A"] > 0.9 and x.set_label(r) == "more repulsive"
    r = x.set_rank(e, rng.choice(384, 17, replace=False), rng, n_sets=500)
    assert 0.0 < r["p_high"] <= 1.0


def test_heads_parse():
    assert x.head_index("L0H0") == 0 and x.head_index("L12H12") == 12 * 16 + 12
    assert len(x.COPYING) == 17 and x.SUPPRESSOR not in x.COPYING


def test_rule_on_a_tied_plateau_takes_the_earliest():
    """#489 round 2: the shape that occurred, a 1000–3000 plateau at 0; the frozen rule takes the earliest tie, and
    the latest tie would read "apart" (recorded in `status-C.md` "X19h on one page")."""
    acc = {512: (0.46, 0.41, 0.51), 1000: (0.42, 0.37, 0.47), 2000: (0.44, 0.39, 0.49), 3000: (0.72, 0.68, 0.77)}
    med = {512: 0.09, 1000: 0.0, 2000: 0.0, 3000: 0.0}
    assert x.floor_step(med) == 1000
    assert x.rule(acc, med)["reading"] == "same window"
    assert x.colocation(1000, 3000) == "apart"
