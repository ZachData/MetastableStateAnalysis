"""
tools/early_steps_real.py — the hand-off of ``docs/EARLY_STEPS.md``: test version 3 on the released
``pythia-410m`` checkpoints (steps 0, 2, 4, 8) and the 7 v1 prompts. CPU, forward passes only.

    python -m tools.early_steps_real --seed 0 --out FILE        # released; on the machine that holds them
    python -m tools.early_steps_real --sim DIR --seed 0 --out FILE [--plant untrained|foreign]
    python -m tools.early_steps_real --dry                      # no download: drawn weights, only checks the code runs

``--sim`` reads weights saved by ``tools/early_steps_sim.py run --save`` on its synthetic prompts: a case whose
answer is known. ``--plant`` breaks it: ``untrained`` gives step 0's weights at every step, ``foreign`` takes step
0 from the other seed.

The rule. R1-R4 fixed 2026-12-28; R3 and R5 replaced 2026-12-29 (`/challenge-pr` on #496, sixth round: the old R3
could not see the token parts change, and the old R5's level bar is passed by another network's token parts). No
released per-block energy or state at steps 2-8 had been read at either time (known: raw fall counts, 0 at step 8).

    R1  mean-token shift of states L/2 and L-1 from step 0 is within a factor 1.5 of tau_k D_l, steps 4 and 8
    R2  cos(shift at state L-1, m) within 0.15 of predicted, steps 4 and 8, where m is the sign of the last
        block's MLP-out bias change at step 2 (the measured update direction; it needs no unigram counts)
    R3  the last block's input (state L-1), step 8: with z the token parts (tokens minus their mean), the scale
        |z_k|/|z_0| is within 0.07 of SCALE and cos(z_k, z_0) within 0.07 of COS, the simulated values. Where
        unchanged token parts (1, 1) are inside too, a value inside reads "cannot discriminate" and is not counted
        (at 410m's own rate, 0.94 and 0.96); a value outside still fails. At the first run's constants (0.77, 0.85, a rate 3.3 x too high) it could fail.
        Step 4 is reported, not judged.
    R4  per-block RMSE of D5's forecast of dE from step 0, over that of "no change", is at most 0.5 at step 8
    R5  the initial token parts carry the trained per-block energies, steps 4 and 8: with m_k the trained token
        mean and s = |z_k|/|z_0| per state and prompt, the per-block RMSE of dE for (m_k + s z_0) against step k
        is at most 0.5 of the same for (m_k + s' w), w the token parts of a drawn network and s' = |z_k|/|w|
        (median of three).
    R5f the change of the mean alone gives the fall count: falls of (m_k + z_0) within 1 of step k's, judged only
        where step k's count differs from step 0's by 2 or more (else it cannot fail and reads "not testable").

For the last state every swap is made before the final LayerNorm. Each rule prints pass, fail or not testable,
about one seed; report every seed run. The gap in E1's level is recorded and not judged.

Tried before the freeze: two simulated seeds (scale 0.766, 0.769; cos 0.849, 0.852; R5's ratio 0.25 at step 8),
drawn token parts in R5's place (ratio 1 by construction), and the two planted cases above (docs/EARLY_STEPS.md
§8). A preflight report does not apply: these are one network against bars, with no null population.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from tools import early_steps_sim as sim
from tools import early_steps_theory as th

SIZE, STEPS = "410m", (0, 2, 4, 8)
SCALE, COS, TOL_PARTS = 0.94, 0.96, 0.07        # R3: means of the two 410m simulations at 410m's own rate, step 8
RATIO = 0.5                                     # R5 (and R4), placed
DRAWS = (101, 102, 103)                         # R5's drawn networks


def real_prompts():
    from transformers import AutoTokenizer

    from core.config import PROMPTS
    from trackA_force.a1a import V1
    from trackA_force.a5_seeds import MAX_TOKENS, TOKENIZER
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    return [tok(PROMPTS[p], truncation=True, max_length=MAX_TOKENS)["input_ids"] for p in V1]


def released(seed: int, hub: Path | None = None):
    from transformers import AutoModelForCausalLM

    from trackA_force.a5_seeds import repo_for
    return lambda step: AutoModelForCausalLM.from_pretrained(repo_for(seed), revision=f"step{step}",
                                                             cache_dir=hub).float().eval()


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


def with_mean(now, start, norm, scaled: bool):
    """E1 per state of (m_k + z) for one prompt: the step-k token mean on the token parts of ``start`` (step 0's,
    or a drawn network's), each state scaled to step k's size if ``scaled``. ``now`` and ``start`` are
    ``before_final_norm`` states; ``norm`` is the step-k final LayerNorm."""
    out = []
    for l, (x, b) in enumerate(zip(now, start)):
        m, z0 = x.mean(0), b - b.mean(0)
        s = np.linalg.norm(x - m) / np.linalg.norm(z0) if scaled else 1.0
        y = m + s * z0
        out.append(sim.e1(norm(y) if l == len(now) - 1 else y))
    return out


def token_parts(now, start):
    """Per state, |z_k| / |z_0| and cos(z_k, z_0) for one prompt."""
    scale, cos = [], []
    for x, b in zip(now, start):
        z, z0 = x - x.mean(0), b - b.mean(0)
        nz, n0 = np.linalg.norm(z), np.linalg.norm(z0)
        scale.append(nz / n0)
        cos.append(float((z * z0).sum() / (nz * n0)))
    return scale, cos


def rise_rmse(A, B) -> float:
    """RMSE between two (prompt, state) energy tables' per-block changes."""
    return float(np.sqrt(np.mean((np.diff(A, axis=1) - np.diff(B, axis=1)) ** 2)))


def judge_falls(trained: int, step0: int, mean_only: int):
    """R5f: None where the count barely moved from step 0, since a variant that changes nothing would pass."""
    return None if abs(trained - step0) < 2 else abs(mean_only - trained) <= 1


def judge_parts(scale: float, cos: float):
    """R3: False outside the band. Inside it, None ("cannot discriminate") where unchanged token parts, (1, 1),
    are inside too, so a pass would carry nothing."""
    def inside(a, b):
        return abs(a - SCALE) <= TOL_PARTS and abs(b - COS) <= TOL_PARTS
    if not inside(scale, cos):
        return False
    return None if inside(1.0, 1.0) else True


def evaluate(load, prompts, draws) -> dict:
    """``load(step)`` returns the model; ``draws`` are ``before_final_norm`` states of drawn networks."""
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
    rows = {}
    for k in (4, 8):
        shift = np.mean([np.stack([(x - b).mean(0) for x, b in zip(X, B)])
                         for X, B in zip(states[k], states[0])], axis=0)
        D = np.mean([th.tau(k, d, L) * r["rows"][k]["D"] for r in rs], axis=0)
        ratio = [float(np.linalg.norm(shift[l]) / D[l]) for l in (L // 2, L - 1)]
        cos = float(shift[L - 1] @ direction / (np.linalg.norm(shift[L - 1]) * np.linalg.norm(direction) + 1e-30))
        want = float(np.mean([r["rows"][k]["cos_top"][L - 1] for r in rs]))
        ratio2 = [float(np.linalg.norm(shift[l]) / np.mean([th.tau(k, d, L) * r["D"][l] for r in r2])) for l in (L // 2, L - 1)]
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

        def swapped(starts, scaled):
            return np.array([with_mean(X, B, norm, scaled) for X, B in zip(pre[k], starts)])

        own, mean_only = swapped(pre[0], True), swapped(pre[0], False)
        drawn = [swapped(w, True) for w in draws]
        parts = [token_parts(X, B) for X, B in zip(pre[k], pre[0])]
        scale, pcos = (np.mean([p[i] for p in parts], axis=0).tolist() for i in (0, 1))
        own_rmse, drawn_rmse = rise_rmse(own, E[k]), [rise_rmse(w, E[k]) for w in drawn]
        carried = own_rmse / float(np.median(drawn_rmse))
        counts = {"step_k": falls(E[k]), "step_0": falls(E[0]), "mean_only": falls(mean_only),
                  "scaled": falls(own), "drawn": [falls(w) for w in drawn]}
        rows[str(k)] = {
            "shift_ratio": ratio, "cos": cos, "cos_predicted": want, "centred_change": centred,
            "version2_shift_ratio": ratio2, "version2_cos_predicted": want2, "rmse_ratio": rmse, "falls": counts,
            "token_parts": {"scale": scale, "cos": pcos}, "rise_rmse_own": own_rmse, "rise_rmse_drawn": drawn_rmse,
            "carried_ratio": carried, "level_gap": float(np.abs(own - E[k]).max()),
            "level_gap_drawn": [float(np.abs(w - E[k]).max()) for w in drawn],
            "verdict": {"R1": bool(all(1 / 1.5 <= x <= 1.5 for x in ratio)), "R2": bool(abs(cos - want) <= 0.15),
                        "R3": judge_parts(scale[L - 1], pcos[L - 1]) if k == 8 else None,
                        "R4": bool(rmse <= RATIO) if k == 8 else None, "R5": bool(carried <= RATIO),
                        "R5f": judge_falls(counts["step_k"], counts["step_0"], counts["mean_only"])}}
    return {"E": {str(k): E[k].tolist() for k in STEPS}, "rows": rows}


def drawn_states(prompts):
    out = []
    for seed in DRAWS:
        m = sim.build(SIZE, seed).eval()
        out.append([before_final_norm(m, ids) for ids in prompts])
        del m
    return out


def simulated(where: Path, seed: int, plant: str | None):
    import torch

    for s in (0, 1) if plant == "foreign" else (seed,):
        sim.at_current_rate(where / f"{SIZE}_full_s{s}_z1.0.json", SIZE)

    def load(step):
        s, k = seed, step
        if plant == "untrained":
            k = 0
        if plant == "foreign" and step == 0:
            s = 1 - seed
        m = sim.build(SIZE, s)
        m.load_state_dict(torch.load(sim.weights_path(where, SIZE, s, k), weights_only=True))
        return m.eval()

    return load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sim", type=Path, help="weights saved by early_steps_sim run --save")
    ap.add_argument("--plant", choices=["untrained", "foreign"])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--hub", type=Path, help="a model cache other than HF_HOME's, for the released checkpoints")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if a.plant and not a.sim:
        ap.error("--plant breaks a simulated case: give --sim")
    if a.dry:
        prompts = sim.eval_prompts()[:2]
        out = evaluate(lambda step: sim.build(SIZE, step).eval(), prompts, drawn_states(prompts))
        print("dry run (four unrelated draws; every number is meaningless):")
    else:
        if a.out is None:
            ap.error("--out is required: a result without a record is not one")
        prompts = sim.eval_prompts() if a.sim else real_prompts()
        load = simulated(a.sim, a.seed, a.plant) if a.sim else released(a.seed, a.hub)
        out = evaluate(load, prompts, drawn_states(prompts))
        import torch
        import transformers

        from core.records import write_record
        here = Path(__file__).parent
        out = {"source": {"kind": "sim" if a.sim else "released", "seed": a.seed, "plant": a.plant,
                          "where": str(a.sim) if a.sim else [f"step{k}" for k in STEPS]},
               "prompts_sha": hashlib.sha256(repr([list(map(int, i)) for i in prompts]).encode()).hexdigest(),
               "code": {n: hashlib.sha256((here / f"early_steps_{n}.py").read_bytes()).hexdigest()[:12]
                        for n in ("real", "sim", "theory")},
               "env": {"torch": torch.__version__, "transformers": transformers.__version__}, **out}
        write_record(a.out, out, require=("E.0", "E.4", "E.8"))
        print(f"seed {a.seed}" + (f" plant {a.plant}" if a.plant else "") + f" -> {a.out}")
    for k, row in out["rows"].items():
        print(f"step {k}: verdict {row['verdict']}")
        print(f"  shift ratio {[round(x, 2) for x in row['shift_ratio']]}; cos {row['cos']:.3f} "
              f"(predicted {row['cos_predicted']:.3f}); forecast ratio {row['rmse_ratio']:.3f}; carried ratio "
              f"{row['carried_ratio']:.3f}")
        L = len(row["token_parts"]["scale"]) - 1
        print(f"  token parts at state {L - 1}: scale {row['token_parts']['scale'][L - 1]:.3f} cos "
              f"{row['token_parts']['cos'][L - 1]:.3f}; falls {row['falls']}; level gap {row['level_gap']:.1e} "
              f"(drawn {max(row['level_gap_drawn']):.1e})")


if __name__ == "__main__":
    main()
