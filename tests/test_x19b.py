"""X19b's statistics on constructed inputs (no model, no data)."""
import numpy as np
import pytest

from trackC_writeup import x19b

pytestmark = pytest.mark.pure


def test_prefix_ctx_leaves_out_token0_and_self():
    U = np.arange(12, dtype=float).reshape(6, 2)
    C = x19b.prefix_ctx(U)
    assert np.isnan(C[0]).all() and np.isnan(C[1]).all()
    assert np.allclose(C[2], U[1])
    assert np.allclose(C[5], U[1:5].mean(0))


def test_pair_cos_signs():
    rng = np.random.default_rng(0)
    U = rng.standard_normal((10, 5))
    C = x19b.prefix_ctx(U)
    i, j = np.array([2, 3]), np.array([7, 9])
    assert np.allclose(x19b.pair_cos(-np.nan_to_num(C), C, i, j), -1)
    assert np.allclose(x19b.pair_cos(np.nan_to_num(C), C, i, j), 1)


def test_baseline_partner():
    ids = [5, 1, 1, 2, 1, 3, 1]
    k = x19b.baseline_partner(ids, np.array([2]), np.array([4]))
    assert ids[k[0]] != 1 and k[0] >= 2 and k[0] == 3     # |3-4| = |5-4|: the smaller k


def test_label_and_reading():
    assert x19b.label(-0.3, -0.1) == "away from own context"
    assert x19b.label(0.1, 0.3) == "into own context"
    assert x19b.label(-0.1, 0.1) == "not separated"
    L = {(s, t): "away from own context" for s in x19b.SEEDS for t in x19b.STEPS}
    for s in x19b.SEEDS:
        L[(s, 143000)] = "into own context"
    r = x19b.reading(L)
    assert r["reading"] == "H1's sign" and r["flips_with_the_turn"]
    L2 = {k: "into own context" for k in L}
    assert x19b.reading(L2)["reading"] == "mixing's sign"


def test_strat_boot():
    rng = np.random.default_rng(1)
    g = [rng.normal(-0.5, 0.1, 200), rng.normal(-0.5, 0.1, 50)]
    m, lo, hi = x19b.strat_boot_median(g, rng, 500)
    assert lo < m < hi < 0


def test_type_boot_wider_than_pair_boot_when_pairs_share_a_type():
    rng = np.random.default_rng(2)
    # 20 types, each with 50 pairs sharing the type's value: pairs are not independent
    vals = np.repeat(rng.normal(-0.05, 0.05, 20), 50)
    types = np.repeat(np.arange(20), 50)
    _, lo_p, hi_p = x19b.strat_boot_median([vals], rng, 500)
    _, lo_t, hi_t = x19b.type_boot_median([vals], [types], rng, 500)
    assert (hi_t - lo_t) > 2 * (hi_p - lo_p)


def test_a_record_is_bound_to_its_token_ids_not_only_its_pairs(monkeypatch):
    """CodeRabbit on #486, round 2: an edit that keeps the pair list ([.., 11, ..] → [.., 99, ..]) is refused."""
    from core import config
    from trackC_writeup import c5_m1u as m1u
    ids = [5, 6, 7, 8, 7, 9, 8, 11]
    iu, ju, _ = m1u.same_pairs(ids)
    k = iu >= 2
    rec = {"prompt": "fake", "n": len(ids), "ids_sha256": x19b.ids_sha(ids), "i": iu[k].tolist(), "j": ju[k].tolist()}
    cur = {"ids": ids}
    monkeypatch.setitem(config.PROMPTS, "fake", "text")
    monkeypatch.setattr(x19b.check_text, "tok", lambda text, **kw: {"input_ids": cur["ids"]}, raising=False)
    x19b.check_text([rec])                                      # the same ids pass
    cur["ids"] = ids[:-1] + [99]                                # same pairs, other context
    assert m1u.same_pairs(cur["ids"])[0][k].tolist() == rec["i"]
    with pytest.raises(x19b.Refused, match="token ids"):
        x19b.check_text([rec])
    cur["ids"] = ids
    with pytest.raises(x19b.Refused, match="token ids"):        # a record from before the digest is refused too
        x19b.check_text([{k_: v for k_, v in rec.items() if k_ != "ids_sha256"} | {"n": len(ids)}])
