"""
Code and claim audit (2026-12-28): the one part of the cluster row that is a plain geometric fact, "one cone plus
outliers, no antipodal split", rebuilt from the weights. For every hidden state of the 7 prompts on 410m, the
unit tokens' cosines with their own mean direction, and (as phase 1b did) whether any direction among the top 64
right singular vectors has every token on its side: a yes lifts to full d, where with n <= d and tokens in general position
it would be free.
The rest of the row (the matched Gaussian, the cluster definitions) is not rebuilt. Tier 1; scores nothing.

    python -m trackC_writeup.audit1228_cone
"""
import numpy as np

from core.config import PROMPTS
from core.record_load import fingerprint
from trackC_writeup.audit1228_s2 import MAX_TOKENS, NAMES, OUT, load

STEPS, DIMS = (0, 128, 512, 1000, 4000, 143000), 64


def cone(h: np.ndarray) -> tuple:
    """(min cosine with the mean direction, share of tokens at or below 0, mean cosine with it, whether some
    direction in the top 64 right singular vectors has every token strictly on its side)."""
    from scipy.optimize import linprog
    x = h.astype(np.float64)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    m = x.mean(0)
    c = x @ (m / np.linalg.norm(m))
    y = x @ np.linalg.svd(x, full_matrices=False)[2][:DIMS].T
    n, k = y.shape                               # max t such that y w >= t, |w| <= 1: variables (w, t)
    r = linprog(np.r_[np.zeros(k), -1.0], A_ub=np.hstack([-y, np.ones((n, 1))]), b_ub=np.zeros(n),
                bounds=[(-1, 1)] * k + [(None, 1)], method="highs")
    if not r.success:
        raise RuntimeError(f"the LP did not solve: {r.message}")
    return float(c.min()), float((c <= 0).mean()), float(c.mean()), bool(-r.fun > 1e-9)


def main() -> None:
    import torch
    from transformers import AutoTokenizer
    from core.records import write_record
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-410m", revision="step143000")
    ids = {n: tok(PROMPTS[n], truncation=True, max_length=MAX_TOKENS)["input_ids"] for n in NAMES}
    rec = {"code": fingerprint(__file__), "steps": {}}
    for step in STEPS:
        model = load(step)
        cells = []
        with torch.no_grad():
            for x in ids.values():
                hs = model.gpt_neox(torch.tensor([x]), output_hidden_states=True, use_cache=False).hidden_states
                cells += [cone(h[0].numpy()) for h in hs]
        lo, bad, mean, lp = map(np.array, zip(*cells))
        rec["steps"][str(step)] = {"states": len(cells), "in_mean_half_space": int((lo > 0).sum()), "in_some_half_space_top64": int(lp.sum()),
                                   "min_cos": float(lo.min()), "max_share_outside": float(bad.max()),
                                   "median_mean_cos": float(np.median(mean))}
        print(step, rec["steps"][str(step)], flush=True)
    write_record(OUT / "cone.json", rec, require=("steps",))


if __name__ == "__main__":
    main()
