"""C5 M1v (`design-C5m1v.md`): the exact decomposition on planted tensors, the label and the sentence."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.deps

from trackC_writeup import c5_m1v as v


def test_decompose_shares_sum_to_one_and_find_the_writer():
    g = torch.Generator().manual_seed(0)
    n, d, T = 12, 8, 24
    A = [torch.zeros(n, d, dtype=torch.float64) for _ in range(T)]
    M = [torch.zeros(n, d, dtype=torch.float64) for _ in range(T)]
    iu, ju = torch.tensor([1, 2, 3]), torch.tensor([5, 6, 7])
    for l in range(T):
        A[l] = torch.randn(n, d, generator=g, dtype=torch.float64)           # attention writes differences
        M[l] = 0.05 * torch.randn(n, d, generator=g, dtype=torch.float64)    # MLP writes little
    M[0] = M[0].clone()
    hs = [torch.zeros(n, d, dtype=torch.float64)]
    for l in range(T):
        hs.append(hs[-1] + A[l] + M[l])
    out = v.decompose(hs, A, M, iu, ju)
    for t in v.TS:
        c = out[str(t)]
        assert abs(sum(c["A_by_layer"]) / c["d2"] + sum(c["M_by_layer"]) / c["d2"] - 1) < 1e-12 and c["share_sum_err"] < 1e-12 and c["share_sum_err_scaled"] < 1e-12
        assert sum(c["A_by_layer"]) / c["d2"] > 0.8


def test_label_and_sentence():
    assert v.label(0.7, 0.3) == "attention writes it" and v.label(0.2, 0.8) == "the MLPs write it" and v.label(0.5, 0.5) == "both"
    assert v.sentence(["not read"] * 3) == "not read" and v.sentence(["both", "both", "attention writes it"]) == "both" and v.sentence(["both", "not read", "attention writes it"]) == "mixed"
