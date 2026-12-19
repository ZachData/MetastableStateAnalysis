"""X19h′: flip the copying heads' OV turn back during IOI's recovery (`design-X19hp.md`).

    METS_DATA=<main>/data python -m trackC_writeup.x19hp select   # GPU; the floor set at 2000 (selection prompts)
    METS_DATA=<main>/data python -m trackC_writeup.x19hp run      # GPU; t, N1, N2 on both sets, steps 2000–5000
    METS_DATA=<main>/data python -m trackC_writeup.x19hp gate     # CPU
    METS_DATA=<main>/data python -m trackC_writeup.x19hp read     # CPU

Tier 1, unregistered.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from core.records import write_record
from trackB_circuit.b2a import N_HEADS, REPO, parse_head, seed_for
from trackC_writeup import c10_u1 as u1
from trackC_writeup import x19h

OUT = u1.DATA / "trackC" / "x19hp" / "2026-12-19"
READ_STEPS = (3000, 4000, 5000)
BESIDE_STEPS = (2000,)
STEPS = BESIDE_STEPS + READ_STEPS
SEL_STEP = 2000
SEL_SEED = 19125                    # the selection set; the read set is X19h's 19124
N_SET = 17
N_DRAW = 20
WIRE_MAX, WIRE_REL = 1e-3, 1e-4     # placed (design gate 1)
X19H_TOL = 1e-3                     # placed (design gate 2)
SETS = ("paper", "floor")


class X19hpError(RuntimeError):
    pass


# ---------------------------------------------------------------- pure


def top_k(scores: np.ndarray, k: int = N_SET) -> List[Tuple[int, int]]:
    """The k heads of highest score, (layer, head), from an (L, H) array; ties by index."""
    flat = np.asarray(scores).ravel()
    idx = sorted(range(flat.size), key=lambda i: (-flat[i], i))[:k]
    return sorted(divmod(i, scores.shape[1]) for i in idx)


def rnd_draws(members: Sequence[Tuple[int, int]], set_name: str, n: int = N_DRAW,
              n_heads: int = N_HEADS) -> List[List[Tuple[int, int]]]:
    """N2: per draw, one head of each member's layer, outside the set, without replacement within the draw."""
    own = set(members)
    out = []
    for i in range(n):
        rng = np.random.default_rng(seed_for("x19hp-rnd", set_name, i))
        taken = set(own)
        row = []
        for l, _ in members:
            h = int(rng.choice([h for h in range(n_heads) if (l, h) not in taken]))
            taken.add((l, h))
            row.append((l, h))
        out.append(sorted(row))
    return out


def label(dt: float, nulls: Sequence[float]) -> str:
    """"raises" above every null Δ, "lowers" below every one, else "inside" (design "The rule")."""
    if dt > max(nulls):
        return "raises"
    if dt < min(nulls):
        return "lowers"
    return "inside"


def set_reading(labels: Sequence[str]) -> str:
    """Over the three read steps: "raises"/"lowers" at ≥ 2 with none opposite, "inside" at ≥ 2, else "mixed"."""
    n = {x: list(labels).count(x) for x in ("raises", "lowers", "inside")}
    if n["raises"] >= 2 and n["lowers"] == 0:
        return "raises"
    if n["lowers"] >= 2 and n["raises"] == 0:
        return "lowers"
    if n["inside"] >= 2:
        return "inside"
    return "mixed"


def by_length(lengths: Sequence[int]) -> List[List[int]]:
    """Prompt indices grouped by token length (no padding), in order of first appearance."""
    groups: Dict[int, List[int]] = {}
    for i, n in enumerate(lengths):
        groups.setdefault(n, []).append(i)
    return list(groups.values())


def name(l: int, h: int) -> str:
    return f"L{l}H{h}"


# ---------------------------------------------------------------- passes (GPU)


def encode(tok, items: Sequence[Dict]) -> List[List[int]]:
    return [tok(it["text"])["input_ids"] for it in items]


def ld_pass(model, tok, items: Sequence[Dict], enc: Sequence[List[int]]) -> Dict[str, np.ndarray]:
    """ld = logit(IO) − logit(S) and log p(IO) at END, per prompt, batched by length (attentions on: S2's hook)."""
    import torch
    ids = x19h.name_ids(tok)
    ld, lp = np.zeros(len(items)), np.zeros(len(items))
    with torch.no_grad():
        for g in by_length([len(e) for e in enc]):
            x = torch.tensor([enc[i] for i in g], device=model.device)
            lg = model(x, output_attentions=True).logits[:, -1].float()
            ls = torch.log_softmax(lg, -1)
            io = torch.tensor([ids[items[i]["io"]] for i in g], device=lg.device)
            s = torch.tensor([ids[items[i]["s"]] for i in g], device=lg.device)
            r = torch.arange(len(g), device=lg.device)
            ld[g] = (lg[r, io] - lg[r, s]).cpu().numpy()
            lp[g] = ls[r, io].cpu().numpy()
    return {"ld": ld, "logp_io": lp}


def head_scores(model, tok, items: Sequence[Dict], enc: Sequence[List[int]]) -> np.ndarray:
    """(L, H): mean over prompts of each head's direct write at END on logit(S) − logit(IO), through the final LN
    with its scale frozen at the END residual (design "Cells", floor)."""
    import torch
    from trackC_writeup.x19g2 import head_writes
    ids = x19h.name_ids(tok)
    neox = model.gpt_neox
    gam = neox.final_layer_norm.weight.detach()
    W_U = model.embed_out.weight.detach()
    caught = {}
    hk = neox.final_layer_norm.register_forward_pre_hook(lambda m, a: caught.__setitem__("x", a[0].detach()))
    L, H = len(neox.layers), model.config.num_attention_heads
    tot = torch.zeros(L, H, dtype=torch.float64, device=model.device)
    try:
        with torch.no_grad():
            for g in by_length([len(e) for e in enc]):
                x = torch.tensor([enc[i] for i in g], device=model.device)
                o = model(x, output_hidden_states=True, output_attentions=True)
                xe = caught["x"][:, -1]                                            # (b, d) final LN input
                sig = torch.sqrt(xe.var(-1, unbiased=False) + neox.final_layer_norm.eps)
                rows_s = W_U[[ids[items[i]["s"]] for i in g]] * gam
                rows_io = W_U[[ids[items[i]["io"]] for i in g]] * gam
                dirn = (rows_s - rows_s.mean(-1, keepdim=True)) - (rows_io - rows_io.mean(-1, keepdim=True))
                for l, lay in enumerate(neox.layers):
                    hs, A = o.hidden_states[l], o.attentions[l]
                    for h in range(H):
                        w = head_writes(lay, hs, h)                                # (b, n, d)
                        oh = torch.einsum("bn,bnd->bd", A[:, h, -1], w)
                        tot[l, h] += ((oh * dirn).sum(-1) / sig).double().sum()
    finally:
        hk.remove()
    return (tot / len(items)).cpu().numpy()


def select(out: Path) -> Dict:
    from trackS_subspace import s2
    from trackC_writeup.x19g2 import known_answers
    items = x19h.ioi_set(SEL_SEED)
    model, tok = s2.load(SEL_STEP)
    enc = encode(tok, items)
    import torch
    ka = known_answers(model, torch.tensor([enc[0]], device=model.device), SEL_STEP)
    sc = head_scores(model, tok, items, enc)
    floor = top_k(sc)
    paper = sorted(parse_head(n) for n in x19h.COPYING)
    rec = {"step": SEL_STEP, "set_sha": x19h.set_sha(items), "seed": SEL_SEED, "known": ka,
           "scores": sc.tolist(), "floor": [name(*m) for m in floor],
           "overlap": [name(*m) for m in sorted(set(floor) & set(paper))],
           "paper_scores": {name(*m): float(sc[m]) for m in paper}, "meas": meas_sha(), "code": code_sha()}
    write_record(out / "select.json", rec, require=(("scores",),))
    print(json.dumps({k: rec[k] for k in ("floor", "overlap")}), flush=True)
    return rec


def set_members(out: Path) -> Dict[str, List[Tuple[int, int]]]:
    r = json.loads((out / "select.json").read_text())
    if r.get("meas") != meas_sha():
        raise X19hpError("select.json is from another measurement")
    return {"paper": sorted(parse_head(n) for n in x19h.COPYING), "floor": [parse_head(n) for n in r["floor"]]}


def summ(r: Dict[str, np.ndarray], base: np.ndarray, keep: bool = False) -> Dict:
    d = {"delta": float(r["ld"].mean() - base.mean()), "mean_ld": float(r["ld"].mean()),
         "acc": float((r["ld"] > 0).mean()), "logp_io": float(r["logp_io"].mean())}
    if keep:
        d["ld"] = r["ld"].tolist()
    return d


def step_pass(step: int, sets: Dict[str, List[Tuple[int, int]]]) -> Dict:
    import gc
    import torch
    from trackS_subspace import s2
    from trackC_writeup import c10_u3_run as u3
    items = x19h.ioi_set()
    model, tok = s2.load(step)
    enc = encode(tok, items)
    rec = {"step": step, "set_sha": x19h.set_sha(items), "known": {}, "configs": {}}
    un = ld_pass(model, tok, items, enc)
    ref = np.asarray(json.loads((x19h.OUT / "ioi" / f"step{step}.json").read_text())["ld"])
    rec["known"]["x19h"] = {"max_abs": float(np.abs(un["ld"] - ref).max()), "pass": bool(np.abs(un["ld"] - ref).max() <= X19H_TOL)}
    heads = s2.Heads(model)
    arms = {(l, h): u3.arm_head(f) for l, h, f in heads.each()}
    used = set().union(*sets.values(), *(set(x) for nm, m in sets.items() for x in rnd_draws(m, nm)))
    rec["known"]["arm"] = u3.arm_known_answers({k: arms[k] for k in used})
    hook = s2.Hook(model, heads)
    try:
        t_cores, _ = u3.cores_for(heads.frames, arms, None, "t")
        hook.set(t_cores)
        rec["known"]["readback"] = u3.hook_readback(hook, heads, arms, step)
        hook.set(heads.cores("base")[0])
        base = ld_pass(model, tok, items, enc)
        dmax = float(np.abs(base["ld"] - un["ld"]).max())
        drel = float(abs(base["ld"].mean() - un["ld"].mean()) / abs(un["ld"].mean()))
        rec["known"]["wiring"] = {"max_abs": dmax, "mean_rel": drel, "pass": bool(dmax <= WIRE_MAX and drel <= WIRE_REL)}
        rec["unhooked"] = summ(un, un["ld"], keep=True)
        rec["base"] = summ(base, base["ld"], keep=True)
        for nm, m in sets.items():
            cfgs = [("t", set(m), "t", 0, True)]
            cfgs += [(f"n1_{i}", set(m), "ctl", i, False) for i in range(N_DRAW)]
            cfgs += [(f"n2_{i}", set(d), "t", 0, False) for i, d in enumerate(rnd_draws(m, nm))]
            for cname, which, kind, draw, keep in cfgs:
                cores, sz = u3.cores_for(heads.frames, arms, which, kind, step, draw)
                hook.set(cores)
                r = ld_pass(model, tok, items, enc)
                rec["configs"][f"{nm}/{cname}"] = {**summ(r, base["ld"], keep), "edit_sum": sz["edit_sum"]}
            hook.set(heads.cores("base")[0])
    finally:
        hook.close()
    del model, heads, arms
    gc.collect()
    torch.cuda.empty_cache()
    return rec


def run(out: Path) -> None:
    sets = set_members(out)
    t0 = time.time()
    for step in STEPS:
        f = out / f"step{step}.json"
        if f.exists():
            if json.loads(f.read_text()).get("meas") != meas_sha():
                raise X19hpError(f"{f}: another measurement; move it aside")
            continue
        rec = step_pass(step, sets)
        rec.update({"meas": meas_sha(), "code": code_sha(), "sets": {k: [name(*m) for m in v] for k, v in sets.items()}})
        write_record(f, rec, require=(("configs",),))
        t = rec["configs"]
        print(json.dumps({"step": step, "known": {k: v.get("pass") for k, v in rec["known"].items()},
                          "base_acc": rec["base"]["acc"], "paper_t": t["paper/t"]["delta"],
                          "floor_t": t["floor/t"]["delta"], "s": round(time.time() - t0)}), flush=True)


# ---------------------------------------------------------------- gate and read (CPU)


def load_step(out: Path, step: int) -> Dict:
    r = json.loads((out / f"step{step}.json").read_text())
    if r.get("meas") != meas_sha() or r.get("step") != step:
        raise X19hpError(f"step{step}.json is from another measurement or step")
    return r


def gate(out: Path) -> int:
    res = {"steps": {}, "meas": meas_sha(), "code": code_sha()}
    sel = json.loads((out / "select.json").read_text())
    res["select_known"] = bool(sel["known"].get("ok"))
    ok = res["select_known"]
    for s in STEPS:
        r = load_step(out, s)
        res["steps"][str(s)] = r["known"]               # the measured values, not only the flags
        ok = ok and all(bool(v.get("pass")) for v in r["known"].values())
    res["pass"] = bool(ok)
    write_record(out / "gate.json", res, require=(("steps",),))
    print(json.dumps(res))
    return 0 if ok else 1


def read(out: Path) -> Dict:
    g = json.loads((out / "gate.json").read_text())
    if not g.get("pass") or g.get("meas") != meas_sha():
        raise X19hpError("the gate has not passed on this measurement")
    items = x19h.ioi_set()
    abba = np.array([it["order"] == "ABBA" for it in items])
    res = {"cells": {}, "readings": {}, "meas": meas_sha(), "code": code_sha(), "gate_sha": sha(out / "gate.json"),
           "step_shas": {str(s): sha(out / f"step{s}.json") for s in STEPS}}
    for s in STEPS:
        r = load_step(out, s)
        c = r["configs"]
        base = np.asarray(r["base"]["ld"])
        for nm in SETS:
            n1 = [c[f"{nm}/n1_{i}"]["delta"] for i in range(N_DRAW)]
            n2 = [c[f"{nm}/n2_{i}"]["delta"] for i in range(N_DRAW)]
            t = c[f"{nm}/t"]
            tl = np.asarray(t["ld"])
            res["cells"][f"{s}/{nm}"] = {
                "label": label(t["delta"], n1 + n2), "read": s in READ_STEPS, "delta_t": t["delta"],
                "acc_t": t["acc"], "acc_base": r["base"]["acc"], "logp_io_t": t["logp_io"],
                "logp_io_base": r["base"]["logp_io"],
                "n1": [min(n1), float(np.median(n1)), max(n1)], "n2": [min(n2), float(np.median(n2)), max(n2)],
                "rank_n1": int(sum(x < t["delta"] for x in n1)), "rank_n2": int(sum(x < t["delta"] for x in n2)),
                "delta_abba": float((tl - base)[abba].mean()), "delta_baba": float((tl - base)[~abba].mean())}
    for nm in SETS:
        res["readings"][nm] = set_reading([res["cells"][f"{s}/{nm}"]["label"] for s in READ_STEPS])
    write_record(out / "reading.json", res, require=(("cells",),))
    print(json.dumps({"readings": res["readings"],
                      "cells": {k: (v["label"], round(v["delta_t"], 3), [round(x, 3) for x in v["n1"]],
                                    [round(x, 3) for x in v["n2"]]) for k, v in res["cells"].items()}}, indent=1))
    return res


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- code identity


def meas_sha() -> str:
    from trackC_writeup import c10_u3_run as u3
    h = hashlib.sha256()
    for f in (encode, ld_pass, head_scores, select, step_pass, summ, rnd_draws, top_k, by_length):
        h.update(inspect.getsource(f).encode())
    h.update(u3.code_sha().encode())
    h.update(x19h.meas_sha().encode())
    h.update(repr({"STEPS": STEPS, "SEL": (SEL_STEP, SEL_SEED), "N": (N_SET, N_DRAW)}).encode())
    return h.hexdigest()[:12]


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/x19hp.py").read_bytes()).hexdigest()[:12]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("select", "run", "gate", "read"))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.cmd == "select":
        select(out)
    elif a.cmd == "run":
        run(out)
    elif a.cmd == "gate":
        return gate(out)
    else:
        read(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
