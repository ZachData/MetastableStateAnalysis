"""
X19t' T2 as amended before any ablation output (design-X19t2.md, 2026-12-28): the R heads' direct effect on the
tokens they attend to, against the same writes with the attended tokens' identities permuted. And the beside of T1:
the last layer of the MIX25 runs (not repulsive), ablated at R's size. Run after `x19t2 ablate`; CPU.

    python -m trackC_writeup.x19t2_t2 run     # one record per H8 / BIG run that passed the gate, and MIX25's beside
    python -m trackC_writeup.x19t2_t2 read
"""
import argparse
import json
from pathlib import Path

import numpy as np

from core.record_load import fingerprint
from core.records import write_record
from trackC_writeup import x19t2

OUT = x19t2.OUT
DRAWS, KNOWN_TOL = 1000, 1e-5          # placed: float32 sums in another order
LEVEL = 2.5


def code_sha() -> str:
    """This file and every module `x19t2` hashes into its own records."""
    return fingerprint(__file__, x19t2.__file__, extra={"x19t2": x19t2.code_sha()})


def inputs(arm: str, seed: int) -> dict:
    """Digests of what a record was computed from."""
    d = OUT / f"{arm}_s{seed}"
    return {f.name: fingerprint(f) for f in (d / "record.json", d / "model.pt", d / "ablate.json") if f.exists()}


def gated(arm: str, seed: int) -> bool:
    """Unit 1's gate: the run's last layer reads repulsive."""
    r = json.loads((OUT / f"{arm}_s{seed}" / "record.json").read_text())
    return float(np.median(r["e2"][-1])) <= x19t2.REPULSIVE


def loaded(path: Path, arm: str, seed: int) -> dict:
    r = json.loads(path.read_text())
    if r["code"] != code_sha() or r["inputs"] != inputs(arm, seed):
        raise RuntimeError(f"{path}: another code or other inputs")
    return r


def held(arm: str, seed: int):
    import torch
    src = x19t2.source(arm, 10_000)
    return [torch.from_numpy(src()) for _ in range(x19t2.HELD_N)]


def writes(model, heads, batches, R: list, rng):
    """Per head of R, and per planted write: V (positions, d), the attention-weighted writes gathered at each
    attended position, so a score is mean over positions of <U[token], V> minus <mean U, mean write>."""
    import torch
    final_in = {}
    hook = model.gpt_neox.final_layer_norm.register_forward_pre_hook(
        lambda m, a: final_in.__setitem__("x", a[0].detach()))
    U = model.embed_out.weight.detach()
    gain = model.gpt_neox.final_layer_norm.weight.detach()
    last = R[0][0]
    V, base = {}, {}

    def add(key, z, A):
        V.setdefault(key, []).append(torch.bmm(A.transpose(1, 2), z).reshape(-1, z.shape[-1]))
        base[key] = base.get(key, 0.0) + float((z @ U.mean(0)).sum(dtype=torch.float64))

    with torch.no_grad():
        for x in batches:
            out = model(input_ids=x, output_attentions=True)
            sd = final_in["x"].std(-1, keepdim=True, unbiased=False)
            after = lambda c: gain * (c - c.mean(-1, keepdim=True)) / sd          # noqa: E731
            for l, h in R:
                s = slice(h * heads.dh, (h + 1) * heads.dh)
                W = heads.layers[l].attention.dense.weight
                add((l, h), after(heads.seen[l][..., s] @ W[:, s].T), out.attentions[l][:, h])
            A = out.attentions[last][:, 0]
            attended = x.gather(1, A.argmax(-1))
            other = x.flatten()[torch.from_numpy(rng.integers(0, x.numel(), x.shape))]
            add("minus", after(-U[attended]), A)
            add("plus", after(U[attended]), A)
            add("random", after(-U[other]), A)
    hook.remove()
    return {k: torch.cat(v) for k, v in V.items()}, base, U


def scores(V: dict, base: dict, U, ids, draws: int, rng) -> tuple:
    """(observed, null): per key, the score with the held tokens in place and under ``draws`` permutations of them."""
    import torch
    N = ids.numel()
    X = U[ids]
    obs = {k: (float((X * v).sum(dtype=torch.float64)) - base[k]) / N for k, v in V.items()}
    null = {k: np.empty(draws) for k in V}
    for i in range(draws):
        Xp = X[torch.from_numpy(rng.permutation(N))]
        for k, v in V.items():
            null[k][i] = (float((Xp * v).sum(dtype=torch.float64)) - base[k]) / N
    return obs, null


def side(obs: float, null: np.ndarray) -> str:
    lo, hi = np.percentile(null, [LEVEL, 100 - LEVEL])
    return "suppresses" if obs < lo else "copies" if obs > hi else "neither"


def one(arm: str, seed: int) -> dict:
    ab = json.loads((OUT / f"{arm}_s{seed}" / "ablate.json").read_text())
    if ab["code"] != x19t2.code_sha():
        raise RuntimeError(f"{arm}_s{seed}: the ablation is of another code")
    R = [tuple(r) for r in ab["R"]]
    model = x19t2.load_eager(arm, seed)
    heads = x19t2.Heads(model)
    batches = held(arm, seed)
    rng = np.random.default_rng([96, seed, x19t2.ARM_NAMES.index(arm)])
    V, base, U = writes(model, heads, batches, R, rng)
    import torch
    ids = torch.cat([x.flatten() for x in batches])
    obs, null = scores(V, base, U, ids, DRAWS, rng)
    gap = max(abs(obs[(l, h)] - ab["scores"][f"{l}.{h}"]) for l, h in R)
    if gap > KNOWN_TOL:
        raise RuntimeError(f"{arm}_s{seed}: the known answer failed, scores differ by {gap:.2e}")
    med_obs = float(np.median([obs[r] for r in R]))
    med_null = np.median(np.stack([null[r] for r in R]), axis=0)
    planted = {k: side(obs[k], null[k]) for k in ("minus", "plus", "random")}
    return {"score": med_obs, "null_lo": float(np.percentile(med_null, LEVEL)),
            "null_hi": float(np.percentile(med_null, 100 - LEVEL)), "reads": side(med_obs, med_null),
            "planted": planted, "known_gap": gap, "n_R": len(R)}


def beside_mix(seed: int, k: int) -> dict:
    """Ablate ``k`` random last-layer heads of the MIX25 run, against 16 random same-size sets from earlier layers."""
    model = x19t2.load_eager("MIX25", seed)
    heads = x19t2.Heads(model)
    batches = held("MIX25", seed)
    last = len(heads.layers) - 1
    import torch
    with torch.no_grad():
        sums = {l: 0 for l in range(last + 1)}
        for x in batches:
            model(input_ids=x)
            for l in sums:
                sums[l] = sums[l] + heads.seen[l].sum((0, 1))
    n = sum(x.numel() for x in batches)
    heads.means = {l: s / n for l, s in sums.items()}

    def loss_with(gone) -> float:
        heads.ablate = set(gone)
        v = x19t2.mean_loss(x19t2.token_losses(model, batches))
        heads.ablate = set()
        return v

    base = loss_with([])
    rng = np.random.default_rng([25, seed])
    pool = [(l, h) for l in range(last) for h in range(heads.H)]
    mine = [(last, int(h)) for h in rng.choice(heads.H, k, replace=False)]
    rand = [loss_with([pool[i] for i in rng.choice(len(pool), k, replace=False)]) - base for _ in range(16)]
    return {"last_layer": loss_with(mine) - base, "random_median": float(np.median(rand)),
            "random_max": float(max(rand)), "k": k}


def run() -> int:
    import torch
    torch.set_num_threads(4)
    for arm in x19t2.ABLATED:
        for seed in x19t2.SEEDS:
            path = OUT / f"{arm}_s{seed}" / "ablate.json"
            if not path.exists() or not gated(arm, seed):
                print(f"{arm}_s{seed}: not ablated or not through the gate", flush=True)
                continue
            rec = one(arm, seed)
            write_record(OUT / f"{arm}_s{seed}" / "t2_amend.json",
                         {**rec, "code": code_sha(), "inputs": inputs(arm, seed)},
                         require=("score",))
            print(arm, seed, rec["reads"], round(rec["score"], 4), rec["planted"], flush=True)
    for seed in x19t2.SEEDS:
        ab = OUT / f"H8_s{seed}" / "ablate.json"
        if ab.exists() and (k := len(json.loads(ab.read_text())["R"])):
            rec = beside_mix(seed, k)
            write_record(OUT / f"MIX25_s{seed}" / "t1_beside.json",
                         {**rec, "code": code_sha(), "inputs": inputs("MIX25", seed)},
                         require=("last_layer",))
            print("MIX25", seed, rec, flush=True)
    return 0


def word(recs: list) -> str:
    n = [r["reads"] for r in recs]
    if n.count("suppresses") >= 3:
        return "suppresses what it attends to"
    return "copies it" if n.count("copies") >= 3 else "no specific direct effect"


def read() -> int:
    out = {"code": code_sha(), "arms": {}}
    for arm in x19t2.ABLATED:
        recs = []
        for seed in x19t2.SEEDS:
            p = OUT / f"{arm}_s{seed}" / "t2_amend.json"
            if p.exists() and gated(arm, seed):
                recs.append(loaded(p, arm, seed))
        ok = (all(r["planted"]["minus"] == "suppresses" and r["planted"]["plus"] == "copies" for r in recs)
              and sum(r["planted"]["random"] == "neither" for r in recs) >= 3)     # the design's 3 of 4
        out["arms"][arm] = {"word": word(recs) if recs and ok else "refused: a planted check failed or no run",
                            "runs": [{k: r[k] for k in ("score", "null_lo", "null_hi", "reads", "planted")}
                                     for r in recs]}
    mix = [(OUT / f"MIX25_s{s}" / "t1_beside.json", s) for s in x19t2.SEEDS]
    out["mix25_beside"] = [{k: v for k, v in loaded(p, "MIX25", s).items() if k != "inputs"}
                           for p, s in mix if p.exists()]
    write_record(OUT / "reading_t2.json", out, require=("arms",), allow_constant={"arms": "words repeat"})
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "read"))
    raise SystemExit({"run": run, "read": read}[ap.parse_args().cmd]())
