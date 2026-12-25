"""X19h‴: the OV-sign edit at IOI's floor on seeds 0 and 1, heads picked by one-head replacement
(`design-X19h3.md`, frozen 2026-12-24).

    python -m trackC_writeup.x19h3 select     # per seed, step 2000, on the GPU
    python -m trackC_writeup.x19h3 run        # per seed, steps 1000 and 2000, on the GPU
    python -m trackC_writeup.x19h3 gate
    python -m trackC_writeup.x19h3 read
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from core.records import write_record
from trackB_circuit.b2a import N_HEADS, REPO, parse_head
from trackC_writeup import c10_u1 as u1
from trackC_writeup import x19h, x19h2
from trackC_writeup import x19hp as hp

OUT = u1.DATA / "trackC" / "x19h3" / "2026-12-24"
SEEDS = (0, 1)
STEPS = x19h2.STEPS
EDITS = x19h2.EDITS
SEL_STEP = 2000
SCREEN_N = 200                       # of hp.SEL_SEED's 400: the first half screens, the second ranks
CTL_SEED, CTL_N = 19127, 200
N_SET = 17
N_DRAW = 40
OVERLAP_BAR = 6                      # gate 3
ZERO_TOL = 1e-4                      # gate 2; placed
FLOOR_ACC = 0.5
HUB_SEED1 = Path("/run/media/system/HDD_1TB/mets_data/hf/hub")


class X19h3Error(RuntimeError):
    pass


# ---------------------------------------------------------------- pure


def control_set(seed: int = CTL_SEED, n: int = CTL_N) -> List[Dict]:
    """The eight templates with a third name as subject: nobody repeats."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        t = x19h.TEMPLATES[i % len(x19h.TEMPLATES)]
        a, b, c = (x19h.NAMES[k] for k in rng.choice(len(x19h.NAMES), 3, replace=False))
        text = t.format(X=a, Y=b, S=c, P=x19h.PLACES[rng.integers(len(x19h.PLACES))],
                        O=x19h.OBJECTS[rng.integers(len(x19h.OBJECTS))])
        out.append({"text": text, "io": a, "s": b, "third": c, "template": i % len(x19h.TEMPLATES)})
    return out


def pick(dld: np.ndarray, dlp: np.ndarray, val_dld: np.ndarray, k: int = N_SET) -> List[Tuple[int, int]]:
    """Survivors (both screen gains > 0), ranked by the validation gain in ld, ties by (layer, head)."""
    keep = [(int(l), int(h)) for l, h in zip(*np.nonzero((dld > 0) & (dlp > 0)))]
    keep.sort(key=lambda m: (-float(val_dld[m]), m))
    return sorted(keep[:k])


def seed_reading(acc: Dict[int, float], cells: Dict[str, Dict[int, str]]) -> Dict:
    """{edit: label over the floor steps} and the headline; "no floor" if no step is below chance."""
    floor = [s for s in STEPS if acc[s] < FLOOR_ACC]
    if not floor:
        return {"floor_steps": [], "edits": {}, "headline": "no floor"}
    edits = {}
    for e, by in cells.items():
        labs = [by[s] for s in floor]
        edits[e] = labs[0] if len(set(labs)) == 1 else "partial (" + "; ".join(
            f"{by[s]} at {s}" for s in floor if by[s] != "inside") + ")"
    hit = [f"{e} {v}" for e, v in sorted(edits.items()) if v in ("raises", "lowers")]
    moved = any(by[s] != "inside" for by in cells.values() for s in floor)
    head = "reaches IOI (" + "; ".join(hit) + ")" if hit else ("single cells" if moved else "not shown")
    return {"floor_steps": floor, "edits": edits, "headline": head}


# ---------------------------------------------------------------- GPU


def load(seed: int, step: int):
    """(model, tokenizer). Seed 0 is S2's loader; seed 1 reads the HDD cache with seed 0's tokenizer."""
    import torch
    from trackS_subspace import s2
    if seed == 0:
        return s2.load(step)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from core.models import from_pretrained_eager
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    m = from_pretrained_eager(AutoModelForCausalLM, f"EleutherAI/pythia-410m-seed{seed}", revision=f"step{step}",
                              torch_dtype=torch.float32, cache_dir=str(HUB_SEED1),
                              local_files_only=True).to("cuda").eval()
    return m, AutoTokenizer.from_pretrained("EleutherAI/pythia-410m")


def contributions(model, enc: Sequence[Sequence[int]]):
    """(c, batches): c[l, h, i] is head h of layer l's write into the attention output at prompt i's last position."""
    import torch

    from trackC_writeup.x19g2 import head_writes
    layers = model.gpt_neox.layers
    L, H = len(layers), model.config.num_attention_heads
    batches = hp.by_length([len(e) for e in enc])
    c = torch.zeros(L, H, len(enc), model.config.hidden_size, device=model.device)
    with torch.no_grad():
        for g in batches:
            x = torch.tensor([enc[i] for i in g], device=model.device)
            o = model(x, output_hidden_states=True, output_attentions=True)
            for l, lay in enumerate(layers):
                for h in range(H):
                    w = head_writes(lay, o.hidden_states[l], h)
                    c[l, h, list(g)] = torch.einsum("bn,bnd->bd", o.attentions[l][:, h, -1], w).float()
    return c, batches


class Replace:
    """Adds ``delta[rows]`` to one layer's attention output at the last position."""

    def __init__(self, layer, delta):
        self.delta, self.rows = delta, None
        self.hook = layer.attention.register_forward_hook(self._f)

    def _f(self, module, args, out):
        a = out[0].clone()
        a[:, -1] += self.delta[self.rows]
        return (a, *out[1:])

    def close(self):
        self.hook.remove()


def scores(model, tok, items, enc, batches, hook=None) -> Tuple[np.ndarray, np.ndarray]:
    """ld and log p(IO) per prompt."""
    import torch
    ids = x19h.name_ids(tok)
    ld, lp = np.zeros(len(items)), np.zeros(len(items))
    with torch.no_grad():
        for g in batches:
            if hook is not None:
                hook.rows = list(g)
            x = torch.tensor([enc[i] for i in g], device=model.device)
            lg = model(x).logits[:, -1].float()
            ls = torch.log_softmax(lg, -1)
            io = torch.tensor([ids[items[i]["io"]] for i in g], device=lg.device)
            s = torch.tensor([ids[items[i]["s"]] for i in g], device=lg.device)
            r = torch.arange(len(g), device=lg.device)
            ld[g] = (lg[r, io] - lg[r, s]).cpu().numpy()
            lp[g] = ls[r, io].cpu().numpy()
    return ld, lp


def zero_check(model, tok, items, enc, batches, c) -> float:
    """Gate 2: replacing a last-layer head by zero at the end equals zeroing its columns of the output map."""
    import torch
    l, h = len(model.gpt_neox.layers) - 1, 0
    lay = model.gpt_neox.layers[l]
    hk = Replace(lay, -c[l, h])
    try:
        a, _ = scores(model, tok, items, enc, batches, hk)
    finally:
        hk.close()
    W = lay.attention.dense.weight
    k = lay.attention.head_size
    keep = W[:, h * k:(h + 1) * k].detach().clone()
    with torch.no_grad():
        W[:, h * k:(h + 1) * k] = 0
    try:
        b, _ = scores(model, tok, items, enc, batches)
    finally:
        with torch.no_grad():
            W[:, h * k:(h + 1) * k] = keep
    return float(np.abs(a - b).max())


def select_seed(seed: int) -> Dict:
    import torch

    from trackC_writeup.x19g2 import known_answers
    model, tok = load(seed, SEL_STEP)
    sel = x19h.ioi_set(hp.SEL_SEED)
    scr, val, ctl = sel[:SCREEN_N], sel[SCREEN_N:], control_set()
    enc = {n: hp.encode(tok, v) for n, v in (("scr", scr), ("val", val), ("ctl", ctl))}
    ka = known_answers(model, torch.tensor([enc["scr"][0]], device=model.device), SEL_STEP)
    c_ctl, _ = contributions(model, enc["ctl"])
    mean = c_ctl.mean(2)                                        # (L, H, d)
    del c_ctl
    L, H = mean.shape[:2]
    res = {}
    for name, items in (("scr", scr), ("val", val)):
        c, batches = contributions(model, enc[name])
        base = scores(model, tok, items, enc[name], batches)
        if name == "scr":
            zero = zero_check(model, tok, items, enc[name], batches, c)
            if not zero <= ZERO_TOL:
                raise X19h3Error(f"seed {seed}: gate 2 fails ({zero:.2e} > {ZERO_TOL})")
        dld, dlp = np.zeros((L, H)), np.zeros((L, H))
        for l in range(L):
            for h in range(H):
                hk = Replace(model.gpt_neox.layers[l], mean[l, h][None] - c[l, h])
                try:
                    ld, lp = scores(model, tok, items, enc[name], batches, hk)
                finally:
                    hk.close()
                dld[l, h], dlp[l, h] = (ld - base[0]).mean(), (lp - base[1]).mean()
        res[name] = {"dld": dld, "dlp": dlp, "base_acc": float((base[0] > 0).mean())}
        del c
    members = pick(res["scr"]["dld"], res["scr"]["dlp"], res["val"]["dld"])
    paper = {parse_head(n) for n in x19h.COPYING}
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {"seed": seed, "step": SEL_STEP, "set": [hp.name(*m) for m in members],
            "overlap_paper": [hp.name(*m) for m in sorted(set(members) & paper)],
            "survivors": int(((res["scr"]["dld"] > 0) & (res["scr"]["dlp"] > 0)).sum()),
            "base_acc": {n: v["base_acc"] for n, v in res.items()},
            "screen_dld": res["scr"]["dld"].tolist(), "screen_dlp": res["scr"]["dlp"].tolist(),
            "val_dld": res["val"]["dld"].tolist(), "known": {"rebuild": ka, "zero_max": zero},
            "control_sha": x19h.set_sha(ctl), "set_sha": x19h.set_sha(sel), "code": code_sha()}


def step_pass(seed: int, step: int, members: List[Tuple[int, int]]) -> Dict:
    import torch
    from trackS_subspace import s2
    from trackC_writeup import c10_u3_run as u3
    from trackC_writeup.x19hp_n2s import scaled_cores
    items = x19h.ioi_set()
    model, tok = load(seed, step)
    enc = hp.encode(tok, items)
    rec = {"seed": seed, "step": step, "set_sha": x19h.set_sha(items), "known": {}, "configs": {}, "alphas": {}}
    un = hp.ld_pass(model, tok, items, enc)
    if seed == 0:
        ref = np.asarray(json.loads((x19h.OUT / "ioi" / f"step{step}.json").read_text())["ld"])
        d = float(np.abs(un["ld"] - ref).max())
        rec["known"]["x19h"] = {"max_abs": d, "pass": bool(d <= hp.X19H_TOL)}
    heads = s2.Heads(model)
    arms = {(l, h): u3.arm_head(f) for l, h, f in heads.each()}
    which = set(members)
    draws = hp.rnd_draws(members, f"abl-s{seed}", N_DRAW, N_HEADS)
    rec["known"]["arm"] = u3.arm_known_answers({k: arms[k] for k in which.union(*map(set, draws))})
    fr = {(l, h): f for l, h, f in heads.each()}
    zk = [x19h2.z_known(fr[k], arms[k]) for k in sorted(which)]
    zw = {"min_re_min": min(x["min_re"] for x in zk), "imag_err_max": max(x["imag_err"] for x in zk)}
    zw["pass"] = bool(zw["min_re_min"] >= -x19h2.Z_RE_TOL and zw["imag_err_max"] <= u3.IMAG_TOL)
    rec["known"]["z"] = zw
    hook = s2.Hook(model, heads)
    try:
        t_cores, _ = u3.cores_for(heads.frames, arms, None, "t")
        hook.set(t_cores)
        rec["known"]["readback"] = u3.hook_readback(hook, heads, arms, step)
        hook.set(heads.cores("base")[0])
        base = hp.ld_pass(model, tok, items, enc)
        dmax = float(np.abs(base["ld"] - un["ld"]).max())
        drel = float(abs(base["ld"].mean() - un["ld"].mean()) / abs(un["ld"].mean()))
        rec["known"]["wiring"] = {"max_abs": dmax, "mean_rel": drel,
                                  "pass": bool(dmax <= hp.WIRE_MAX and drel <= hp.WIRE_REL)}
        rec["base"] = hp.summ(base, base["ld"], keep=True)

        def go(key, cores, size, keep=False):
            hook.set(cores)
            r = hp.ld_pass(model, tok, items, enc)
            rec["configs"][key] = {**hp.summ(r, base["ld"], keep), "edit_sum": size}

        c, sz = u3.cores_for(heads.frames, arms, which, "t")
        go("t", c, sz["edit_sum"], keep=True)
        c, zs = x19h2.z_cores(heads.frames, arms, which, "z")
        go("z", c, zs, keep=True)
        target = {"t": sz["edit_sum"], "z": zs}
        for i in range(N_DRAW):
            c, s1 = u3.cores_for(heads.frames, arms, which, "ctl", step, i)
            go(f"t/n1_{i}", c, s1["edit_sum"])
            c, s1z = x19h2.z_cores(heads.frames, arms, which, "ctl", step, i)
            go(f"z/n1_{i}", c, s1z)
        for i, dr in enumerate(draws):
            full = u3.cores_for(heads.frames, arms, set(dr), "t")[1]["edit_sum"]
            for e in EDITS:
                al = x19h2.alpha_for(target[e], full)
                c, s2z = scaled_cores(heads.frames, arms, set(dr), al)
                go(f"{e}/n2_{i}", c, s2z)
                rec["alphas"][f"{e}/{i}"] = al
        hook.set(heads.cores("base")[0])
    finally:
        hook.close()
    del model, heads, arms
    gc.collect()
    torch.cuda.empty_cache()
    return rec


def _sel(out: Path, seed: int) -> Dict:
    r = json.loads((out / f"select_s{seed}.json").read_text())
    if r.get("code") != code_sha():
        raise X19h3Error(f"select_s{seed}.json is from other code")
    return r


CODE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]      # at import: an edit during a run cannot restamp it


def code_sha() -> str:
    return CODE


def cmd_select(out: Path) -> None:
    t0 = time.time()
    for seed in SEEDS:
        f = out / f"select_s{seed}.json"
        if f.exists():
            _sel(out, seed)
            continue
        rec = select_seed(seed)
        write_record(f, rec, require=(("screen_dld",),))
        print(json.dumps({"seed": seed, "survivors": rec["survivors"], "set": rec["set"],
                          "overlap_paper": len(rec["overlap_paper"]), "base_acc": rec["base_acc"],
                          "s": round(time.time() - t0)}), flush=True)


def cmd_run(out: Path) -> None:
    t0 = time.time()
    for seed in SEEDS:
        sel = _sel(out, seed)
        if seed == 1 and len(_sel(out, 0)["overlap_paper"]) < OVERLAP_BAR:
            print("gate 3 fails on seed 0: seed 1 is not read", flush=True)
            continue
        members = [parse_head(n) for n in sel["set"]]
        for step in STEPS:
            f = out / f"s{seed}_step{step}.json"
            if f.exists():
                if json.loads(f.read_text()).get("code") != code_sha():
                    raise X19h3Error(f"{f}: other code; move it aside")
                continue
            rec = step_pass(seed, step, members)
            rec.update({"code": code_sha(), "set": sel["set"]})
            write_record(f, rec, require=(("configs",),))
            print(json.dumps({"seed": seed, "step": step, "known": {k: v.get("pass") for k, v in rec["known"].items()},
                              "base_acc": rec["base"]["acc"], "t": rec["configs"]["t"]["delta"],
                              "z": rec["configs"]["z"]["delta"], "s": round(time.time() - t0)}), flush=True)


def seeds_read(out: Path) -> Tuple[int, ...]:
    """Gate 3: seed 1 is read only if seed 0's set finds the paper's heads."""
    return SEEDS if len(_sel(out, 0)["overlap_paper"]) >= OVERLAP_BAR else (0,)


def failures(out: Path) -> List[str]:
    """Every expected step record that is missing, from other code, short, or with a failed known answer."""
    bad = []
    for seed in seeds_read(out):
        for step in STEPS:
            f = out / f"s{seed}_step{step}.json"
            if not f.exists():
                bad.append(f"{f.name}: missing")
                continue
            r = json.loads(f.read_text())
            if r.get("code") != code_sha():
                bad.append(f"{f.name}: other code")
            want = {"arm", "z", "readback", "wiring"} | ({"x19h"} if seed == 0 else set())
            bad += [f"{f.name}: {k} not recorded" for k in sorted(want - set(r["known"]))]
            bad += [f"{f.name}: {k}" for k, v in sorted(r["known"].items()) if not v.get("pass")]
            if len(r["configs"]) != 2 + 4 * N_DRAW:
                bad.append(f"{f.name}: {len(r['configs'])} configs")
    return bad


def cmd_gate(out: Path) -> int:
    bad = failures(out)
    print(json.dumps({"overlap_seed0": len(_sel(out, 0)["overlap_paper"]), "seeds_read": seeds_read(out),
                      "failures": bad}, indent=1))
    return 1 if bad else 0


def cmd_read(out: Path) -> Dict:
    bad = failures(out)
    if bad:
        raise X19h3Error(f"refusing to read: {bad}")
    res = {"code": code_sha(), "overlap_seed0": len(_sel(out, 0)["overlap_paper"]), "seeds": {}}
    for seed in SEEDS:
        files = [out / f"s{seed}_step{s}.json" for s in STEPS]
        if seed not in seeds_read(out):
            res["seeds"][str(seed)] = {"headline": "not read (gate 3)"}
            continue
        acc, cells, tab = {}, {e: {} for e in EDITS}, {}
        for s, f in zip(STEPS, files):
            r = json.loads(f.read_text())
            acc[s] = r["base"]["acc"]
            for e in EDITS:
                dt = r["configs"][e]["delta"]
                n1 = [r["configs"][f"{e}/n1_{i}"]["delta"] for i in range(N_DRAW)]
                n2 = [r["configs"][f"{e}/n2_{i}"]["delta"] for i in range(N_DRAW)]
                cells[e][s] = x19h2.cell_label(dt, n1, n2)
                tab[f"{s}/{e}"] = {"delta": dt, "label": cells[e][s],
                                   "n1": [min(n1), float(np.median(n1)), max(n1)],
                                   "n2": [min(n2), float(np.median(n2)), max(n2)],
                                   "below_n1": int(sum(v < dt for v in n1)), "below_n2": int(sum(v < dt for v in n2))}
        res["seeds"][str(seed)] = {"acc": acc, "cells": tab, **seed_reading(acc, cells),
                                   "set": _sel(out, seed)["set"]}
    write_record(out / "reading.json", res, require=(("seeds",),))
    print(json.dumps(res, indent=1))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("select", "run", "gate", "read"))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "gate":
        return cmd_gate(out)
    {"select": cmd_select, "run": cmd_run, "read": cmd_read}[a.cmd](out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
