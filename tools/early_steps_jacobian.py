"""
tools/early_steps_jacobian.py — a direct test, on initial networks and without training, of how a signal carried
back through blocks m+1..L and forward again keeps its direction (``docs/EARLY_STEPS.md`` §9).

M is the Jacobian of the last block's token-mean output with respect to one shared vector added after block m.
For a random unit t: growth = |M^T t|, kept = cos(M M^T t, t). Predicted: growth = 1 / ov_m and
kept = r_m^(-1/2), r_m = 1 + sum_{j>m} (1 - (1 + chi_j)^-2).

    python -m tools.early_steps_jacobian          # CPU, a few minutes
"""
import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from tools import early_steps_sim as sim
from tools import early_steps_theory as th

SHAPES = ("70m", "160m", "w768L18", "410m")


def transport(m, ids, block: int, t: torch.Tensor):
    """(|M^T t|, cos(M M^T t, t)) for the shared perturbation after ``block``."""
    layers = m.gpt_neox.layers
    keep = {}

    def add(v):
        def hook(mod, inp, out):
            return (out[0] + v,) + tuple(out[1:])
        return hook

    def last(mod, inp, out):
        keep["x"] = out[0]

    def f(v):
        hs = [layers[block].register_forward_hook(add(v)), layers[-1].register_forward_hook(last)]
        try:
            m.gpt_neox(input_ids=ids)
        finally:
            for h in hs:
                h.remove()
        return keep["x"][0].mean(0)

    zero = torch.zeros_like(t)
    with sdpa_kernel(SDPBackend.MATH):          # the CPU's fused attention has no second derivative, which jvp needs
        _, back = torch.autograd.functional.vjp(f, zero, t)
        _, fwd = torch.autograd.functional.jvp(f, zero, back)
    return float(back.norm()), float(fwd @ t / fwd.norm())


def main(draws: int = 4):
    torch.set_num_threads(4)
    for size in SHAPES:
        d, L = th.SHAPES[size]
        m = sim.build(size, 0).eval()
        for p in m.parameters():
            p.requires_grad_(False)
        prompt = sim.eval_prompts()[0]
        ids = torch.tensor(prompt)[None]
        r = th.predict(d, L, (0,), ids=prompt, propagate=True, common=True)
        r2 = th.predict(d, L, (0,), ids=prompt, propagate=True)
        g = torch.Generator().manual_seed(1)
        print(f"\n== {size} d={d} L={L}")
        for block in (L // 6, L // 2, 3 * L // 4):
            out = []
            for _ in range(draws):
                t = torch.randn(d, generator=g)
                out.append(transport(m, ids, block, t / t.norm()))
            gr, kept = np.mean(out, axis=0)
            pg = 1 / r["overlap"][block]
            pr = th.second_moment(r["chi"], block, L)
            old = th.second_moment(r2["chi"], block, L)
            print(f"  after block {block:2d}: growth {gr:.2f} (one-token slope {1 / r2['overlap'][block]:.2f}, shared "
                  f"{pg:.2f}); kept {kept:.3f} (one-token {old ** -0.5:.3f}, shared {pr ** -0.5:.3f})")


if __name__ == "__main__":
    main()
