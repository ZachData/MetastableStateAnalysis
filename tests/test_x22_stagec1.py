"""trackC_writeup/x22_stagec1.py: the frozen verdict rule. The sign-keeping edit: test_x22_stagec1_smoke.py."""
import pytest

from trackC_writeup import x22_stagec1 as s

pytestmark = pytest.mark.pure


def pair(T, D, confounded=False):
    return {"words": {"T": T, "D": D}, "confounded": confounded}


@pytest.mark.parametrize("a, b, want", [
    (pair("same", "less"), pair("same", "same"), "against H-T"),
    (pair("more", "more"), pair("more", "more"), "for H-T"),
    (pair("more", "more"), pair("same", "same"), "split"),
    (pair("same", "same"), pair("mixed", "same"), "split"),
    (pair("same", "same"), pair("same", "same", confounded=True), "confounded by the loss at step 0"),
])
def test_the_verdict_needs_both_pairs(a, b, want):
    assert s.verdict({"sym_vs_anti": a, "sym_vs_keep": b}) == want
