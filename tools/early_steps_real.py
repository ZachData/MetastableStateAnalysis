"""
tools/early_steps_real.py — the hand-off of ``docs/EARLY_STEPS.md``: test version 3 on the released
``pythia-410m`` checkpoints (steps 0, 2, 4, 8) and the 7 v1 prompts. CPU, forward passes only.

    python -m tools.early_steps_real --seed 0          # on the machine that holds the checkpoints
    python -m tools.early_steps_real --dry             # no download: drawn weights, only checks the code runs

The rule, fixed 2026-12-28 before any released per-block energy or state at steps 2-8 was read
(known already: raw fall counts, 0 at step 8). Amended the same day, still before any was read: the predictor is
version 3 (§9), thresholds unchanged, version 2's numbers printed beside:

    R1  mean-token shift of states L/2 and L-1 from step 0 is within a factor 1.5 of tau_k D_l, steps 4 and 8
    R2  cos(shift at state L-1, m) within 0.15 of predicted, steps 4 and 8, where m is the sign of the last
        block's MLP-out bias change at step 2 (the measured update direction; it needs no unigram counts)
    R3  mean-removed E1 changes by at most 1 % at every state, steps 4 and 8
    R4  per-block RMSE of D5's forecast of dE from step 0, over that of "no change", is at most 0.5 at step 8
    R5  (§10, added the same day, before any released state was read) with m_k the token mean at step k, z0 the
        step-0 token parts and s = |z_k| / |z0| per state and prompt: E1(m_k + s z0) is within 0.005 of E1 at step k
        at every state and prompt, and its fall count is within 1, steps 4 and 8. For the last state the swap is made
        before the final LayerNorm (amended 2026-12-29, still before any released state was read)

Each prints pass or fail. R1-R5 are about one seed; report every seed run.

NOT READY TO RUN (docs/EARLY_STEPS.md §8, 2026-12-29): R3 cannot see the change in the token parts, R5's level half
would likely pass random ones, and no case with a known answer has been run. Amend before any released state is read.
"""
import argparse

import numpy as np

from tools import early_steps_sim as sim
from tools import early_steps_theory as th

SIZE, STEPS = "410m", (0, 2, 4, 8)


def real_prompts():
    from transformers import AutoTokenizer

    from core.config import PROMPTS
    from trackA_force.a1a import V1
    from trackA_force.a5_seeds import MAX_TOKENS, TOKENIZER
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    return [tok(PROMPTS[p], truncation=True, max_length=MAX_TOKENS)["input_ids"] for p in V1]


def released(seed: int):
    from transformers import AutoModelForCausalLM

    from trackA_force.a5_seeds import repo_for
    return lambda step: AutoModelForCausalLM.from_pretrained(repo_for(seed), revision=f"step{step}").float().eval()


def falls(E) -> int:
    return int((((E[:, :-1] - E[:, 1:]) / E[:, :-1]) > th.TOL).sum())


def before_final_norm(model, ids):
    """``sim.states_of`` with the last state taken before the final LayerNorm, where the mean can be swapped."""
    grab = {}
    hook = model.gpt_neox.final_layer_norm.register_forward_pre_hook(
        lambda mod, inp: grab.__setitem__("x", inp[0][0].detach().double().numpy()))
    X = sim.states_of(model, ids)
    hook.remove()
    X[-1] = grab["x"]
    return X


def variants(now, start, norm):
    """E1 per state of (m_k + s z0, m_k + z0) for one prompt: the new token mean on the initial token parts.
    ``now`` and ``start`` are ``before_final_norm`` states; ``norm`` is the step-k final LayerNorm."""
    scaled, plain = [], []
    for l, (x, b) in enumerate(zip(now, start)):
        m, z0 = x.mean(0), b - b.mean(0)
        s = np.linalg.norm(x - m) / np.linalg.norm(z0)
        last = norm if l == len(now) - 1 else (lambda Y: Y)
        scaled.append(sim.e1(last(m + s * z0)))
        plain.append(sim.e1(last(m + z0)))
    return scaled, plain


def evaluate(load, prompts) -> dict:
    d, L = th.SHAPES[SIZE]
    rs = [th.predict(d, L, STEPS, ids=ids, propagate=True, scramble=True, common=True) for ids in prompts]
    r2 = [th.predict(d, L, STEPS, ids=ids, propagate=True) for ids in prompts]
    E, Ec, states, bias, pre, norms = {}, {}, {}, {}, {}, {}
    for k in STEPS:
        m = load(k)
        states[k] = [sim.states_of(m, ids) for ids in prompts]
        pre[k] = [before_final_norm(m, ids) for ids in prompts]
        norms[k] = m.gpt_neox.final_layer_norm
        E[k] = np.array([[sim.e1(x) for x in X] for X in states[k]])
        Ec[k] = np.array([[sim.e1_centred(x) for x in X] for X in states[k]])
        bias[k] = m.gpt_neox.layers[L - 1].mlp.dense_4h_to_h.bias.detach().numpy().copy()
        del m
    direction = np.sign(bias[2] - bias[0])
    out = {}
    for k in (4, 8):
        shift = np.mean([np.stack([(x - b).mean(0) for x, b in zip(X, B)])
                         for X, B in zip(states[k], states[0])], axis=0)
        D = np.mean([th.tau(k) * r["rows"][k]["D"] for r in rs], axis=0)
        ratio = [float(np.linalg.norm(shift[l]) / D[l]) for l in (L // 2, L - 1)]
        cos = float(shift[L - 1] @ direction / (np.linalg.norm(shift[L - 1]) * np.linalg.norm(direction) + 1e-30))
        want = float(np.mean([r["rows"][k]["cos_top"][L - 1] for r in rs]))
        ratio2 = [float(np.linalg.norm(shift[l]) / np.mean([th.tau(k) * r["D"][l] for r in r2])) for l in (L // 2, L - 1)]
        want2 = float(np.mean([r["cos_top"][L - 1] for r in r2]))
        centred = float(np.max(np.abs(Ec[k] / Ec[0] - 1)))
        d0, dk = np.diff(E[0], axis=1), np.diff(E[k], axis=1)
        f = np.array([(d0[j] - r["rows"][k]["mu"]) * r["rows"][k]["keep"] + r["rows"][k]["mu"] + r["rows"][k]["push"]
                      for j, r in enumerate(rs)])
        rmse = float(np.sqrt(np.mean((f - dk) ** 2)) / (np.sqrt(np.mean((d0 - dk) ** 2)) + 1e-30))
        def norm(Y, mod=norms[k]):
            import torch
            with torch.no_grad():
                return mod(torch.from_numpy(Y).float()).double().numpy()

        both = [variants(X, B, norm) for X, B in zip(pre[k], pre[0])]
        scaled, plain = (np.array([v[i] for v in both]) for i in (0, 1))
        gap = float(np.abs(scaled - E[k]).max())
        out[k] = {"shift_ratio": ratio, "cos": cos, "cos_predicted": want, "centred_change": centred,
                  "version2_shift_ratio": ratio2, "version2_cos_predicted": want2,
                  "rmse_ratio": rmse, "falls": falls(E[k]), "falls_step0": falls(E[0]),
                  "reconstruction_gap": gap, "reconstruction_falls": falls(scaled), "mean_only_falls": falls(plain),
                  "R5": gap <= 5e-3 and abs(falls(scaled) - falls(E[k])) <= 1,
                  "R1": all(1 / 1.5 <= x <= 1.5 for x in ratio), "R2": abs(cos - want) <= 0.15,
                  "R3": centred <= 0.01, "R4": None if k == 4 else rmse <= 0.5}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if a.dry:
        out = evaluate(lambda step: sim.build(SIZE, step).eval(), sim.eval_prompts()[:2])
        print("dry run (four unrelated draws; every number is meaningless):")
    else:
        out = evaluate(released(a.seed), real_prompts())
        print(f"seed {a.seed}")
    for k, row in out.items():
        print(f"step {k}: {row}")


if __name__ == "__main__":
    main()
