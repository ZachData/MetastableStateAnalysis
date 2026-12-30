"""X19t'': the hook's two forms on a toy layer, and the words. Needs real torch: ``SMOKE_REAL_DEPS=1``."""
import pytest

torch = pytest.importorskip("torch")

from trackC_writeup import x19t3  # noqa: E402

pytestmark = pytest.mark.smoke


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gpt_neox = torch.nn.Module()
        layer = torch.nn.Module()
        layer.attention = torch.nn.Module()
        layer.attention.dense = torch.nn.Linear(4, 4)
        self.gpt_neox.layers = torch.nn.ModuleList([layer])

    def forward(self, x):
        return self.gpt_neox.layers[0].attention.dense(x)


def test_mean_replaces_every_token_by_the_mean_and_keeps_a_rank_one_gradient():
    torch.manual_seed(0)
    m = Toy()
    x19t3.hook_attention(m, "mean")
    out = m(torch.randn(3, 5, 4))
    assert torch.allclose(out, out[0, 0].expand_as(out))
    (out * torch.randn_like(out)).sum().backward()
    s = torch.linalg.svdvals(m.gpt_neox.layers[0].attention.dense.weight.grad)
    assert s[1] < 1e-6 * s[0]


def test_detached_output_gives_the_weights_no_gradient():
    m = Toy()
    x19t3.hook_attention(m, "detach")
    assert not m(torch.randn(2, 3, 4)).requires_grad


def test_the_words():
    assert x19t3.word("H8_mean", [0.1, 0.2, 0.2, 0.9], [6] * 4) == "turns"
    assert x19t3.word("BIG_mean", [0.5, 0.5, 0.45, 0.1], [6] * 4) == "does not turn"
    assert x19t3.word("H8D", [0.1] * 4, [5.0, 5.0, 5.2, 5.2]) == "not readable: decay stopped learning"
    assert x19t3.word("H8L", [0.6, 0.6, 0.6, 0.1], [5.0] * 4) == "reversed"
