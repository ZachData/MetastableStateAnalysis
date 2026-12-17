"""C8′ (s3g) beside: the three-state rank table (`c8ps3g_beside.rank_table`), on planted closeness."""
import pytest

from trackC_writeup import c8ps3g_beside as b

pytestmark = pytest.mark.deps  # c8ps3f_beside's module-level imports only; the tier follows its siblings


def _c(corr, cos):
    return {"mlp": {"sqrt_v_corr": corr, "dir_cos": cos}, "attn": {"sqrt_v_corr": corr, "dir_cos": cos}}


def test_rank_orders_states_by_closeness_and_says_whether_s_falls_with_distance():
    close = {"XG": _c(0.95, 0.6), "XF": _c(0.9, 0.5), "XA": _c(0.8, 0.2)}
    r = b.rank_table(close, {"XG": 0.2, "XF": 0.19, "XA": 0.09})
    assert r["sqrt_v_corr"]["closest_first"] == ["XG", "XF", "XA"] and r["sqrt_v_corr"]["S_falls_with_distance"]
    r2 = b.rank_table(close, {"XG": 0.05, "XF": 0.19, "XA": 0.09})
    assert r2["dir_cos"]["closest_first"] == ["XG", "XF", "XA"] and not r2["dir_cos"]["S_falls_with_distance"]


def test_rank_ignores_non_group_entries():
    c = {"XG": {**_c(0.9, 0.5), "n": 3}, "XF": _c(0.8, 0.4)}
    assert b.rank_table(c, {"XG": 1.0, "XF": 0.5})["sqrt_v_corr"]["score"]["XG"] == pytest.approx(0.9)
