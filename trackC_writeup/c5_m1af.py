"""C5 M1af (X3s): the raw energy break's drops under M1y's patch scanned over MLP windows 6–23, with an all-token mean
ablation beside (`design-C5m1af.md`, frozen before any code or output).

    HF_HOME=… python -m trackC_writeup.c5_m1af run --out <dir> --seeds 0   (and --seeds 1 4 with the HDD cache)
    python -m trackC_writeup.c5_m1af read --out <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from core.records import write_record
from trackA_force.a1a import REPO, V1
from trackA_force.a5_seeds import MAX_TOKENS, TOKENIZER, repo_for
from trackC_writeup import c5_m1aa as m1aa
from trackC_writeup import c5_m1ad as m1ad
from trackC_writeup import c5_m1y as m1y
from trackC_writeup import c5_m1z as m1z
from trackC_writeup.c5_m1_moments import drop_split, energy

SEEDS = (0, 1, 4)
STEPS = (512, 1000)
READ_STEP = 1000
DRAWS = 3
P_WINDOWS = {"M6-12": ("M", (6, 12)), "M12-18": ("M", (12, 18)), "M18-24": ("M", (18, 24))}
Z_WINDOWS = {"M6-12": ("M", (6, 12)), "M12-18": ("M", (12, 18)), "M18-24": ("M", (18, 24)), "A6-12": ("A", (6, 12))}
FRAMES, BETAS, THIN = m1ad.FRAMES, m1ad.BETAS, m1ad.THIN
K7_REL = 1e-5                                 # placed (design K7)
BANDS = {"t<=6": (1, 6), "t7-12": (7, 12), "t13-23": (13, 23)}


class Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c5_m1af.py").read_bytes()).hexdigest()[:12]


def rec_path(out: Path, seed: int, step: int, prompt: str) -> Path:
    return out / f"seed{seed}" / "records" / f"step{step}_{prompt}.json"


def mean_matrix(n: int) -> np.ndarray:
    """(n, n): position 0 kept; every position ≥ 1 takes the mean over positions ≥ 1 (acausal; design arm Z)."""
    P = np.zeros((n, n), dtype=np.float32)
    P[0, 0] = 1.0
    if n > 1:
        P[1:, 1:] = 1.0 / (n - 1)
    return P


def run_mean(model, enc, device, P, arm, window, capture):
    """M1y's run_patched with P = mean_matrix; ``capture`` gets, per hooked layer, max over positions ≥ 1 of the
    patched output's deviation from position 1's, over max |o| (K7)."""
    import torch
    hooks = []
    Pt = torch.as_tensor(P, device=device)
    lo, hi = window
    for l in range(lo, hi):
        layer = model.gpt_neox.layers[l]
        mod = layer.attention if arm == "A" else layer.mlp

        def patch(m, inp, out, Pt=Pt):
            o = out[0] if isinstance(out, tuple) else out
            new = torch.einsum("ij,bjd->bid", Pt, o)
            return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new

        def cap(m, inp, out):
            o = out[0] if isinstance(out, tuple) else out
            capture.append(float((o[0, 1:] - o[0, 1:2]).abs().max() / o[0].abs().max().clamp_min(1e-30)))
        hooks.append(mod.register_forward_hook(patch))
        hooks.append(mod.register_forward_hook(cap))
    try:
        with torch.no_grad():
            o = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True)
    finally:
        for h in hooks:
            h.remove()
    return [h[0].detach() for h in o.hidden_states]


def one_pass(model, tok, prompt: str, pidx: int, device, seed: int, step: int) -> dict:
    from core.config import PROMPTS
    enc = tok(PROMPTS[prompt], return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
    ids = enc["input_ids"][0].tolist()
    n = len(ids)
    Preal = m1y.first_member_matrix(ids)
    memr, firstr = m1y.member_index(ids)
    real_groups = m1y.groups_of(ids)
    base = m1y.run_patched(model, enc, device, None, None, None)
    ident = m1y.run_patched(model, enc, device, np.eye(n, dtype=np.float32), "A", (0, 24))
    rec = {"prompt": prompt, "n": n, "n_real_members": int(sum(len(g) - 1 for g in real_groups)),
           "k2_identity_max_abs": max(float((a - b).abs().max()) for a, b in zip(base, ident)),
           "variants": {"base": m1ad.moments_of(base)}, "placebo_members": [], "k3_max_abs": 0.0, "k4_bad": False,
           "k7_max_rel": 0.0}
    for key, (arm, win) in P_WINDOWS.items():
        cap = []
        hs = m1y.run_patched(model, enc, device, Preal, arm, win, memr, firstr, capture=cap)
        rec["variants"][f"real_{key}"] = m1ad.moments_of(hs)
        rec["k3_max_abs"] = max(rec["k3_max_abs"], max(cap) if cap else 0.0)
    for d in range(DRAWS):
        rng = np.random.default_rng([seed * 100003 + step, pidx, d])
        pg, _ = m1aa.placebo_groups_random(ids, rng)
        Pp, memp, firstp = m1z.matrix_of(pg, n)
        flat = {int(x) for g in pg for x in g}
        rec["k4_bad"] = bool(rec["k4_bad"] or (flat & {int(x) for g in real_groups for x in g})
                             or any(len({ids[int(x)] for x in g}) < len(g) for g in pg))
        rec["placebo_members"].append(int(len(memp)))
        for key, (arm, win) in P_WINDOWS.items():
            cap = []
            hs = m1y.run_patched(model, enc, device, Pp, arm, win, memp, firstp, capture=cap)
            rec["variants"][f"plc{d}_{key}"] = m1ad.moments_of(hs)
            rec["k3_max_abs"] = max(rec["k3_max_abs"], max(cap) if cap else 0.0)
    Pm = mean_matrix(n)
    for key, (arm, win) in Z_WINDOWS.items():
        cap = []
        hs = run_mean(model, enc, device, Pm, arm, win, cap)
        rec["variants"][f"z_{key}"] = m1ad.moments_of(hs)
        rec["k7_max_rel"] = max(rec["k7_max_rel"], max(cap))
    return rec


def run(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from transformers import AutoTokenizer, GPTNeoXForCausalLM
    from core.models import from_pretrained_eager
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise SystemExit("refusing: no CUDA device (the passes are the GPU's)")
    device = torch.device("cuda")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_record(out / "plan.json", {"design": "trackC_writeup/design-C5m1af.md", "code": code_sha(), "seeds": list(SEEDS),
                 "steps": list(STEPS), "draws": DRAWS, "p_windows": {k: [v[0], list(v[1])] for k, v in P_WINDOWS.items()},
                 "z_windows": {k: [v[0], list(v[1])] for k, v in Z_WINDOWS.items()}, "prompts": list(V1),
                 "dtype": "float32", "tf32": False, "hf_home": os.environ.get("HF_HOME", "")}, require=["steps"])
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    t0, first = time.time(), True
    for seed in a.seeds:
        (out / f"seed{seed}" / "records").mkdir(parents=True, exist_ok=True)
        for step in STEPS:
            todo = [(k, p) for k, p in enumerate(V1) if not rec_path(out, seed, step, p).exists()]
            if not todo:
                continue
            model = from_pretrained_eager(GPTNeoXForCausalLM, repo_for(seed), revision=f"step{step}",
                                          torch_dtype=torch.float32).to(device).eval()
            for k, p in todo:
                rec = one_pass(model, tok, p, k, device, seed, step)
                rec.update(seed=seed, step=step, code=code_sha())
                m1ad.check_populated(rec)
                write_record(rec_path(out, seed, step, p), rec, require=["variants"], indent=None)
                if first:
                    print(f"first record populated: seed {seed} step {step} {p} n {rec['n']} variants "
                          f"{len(rec['variants'])} identity {rec['k2_identity_max_abs']:.1e} K7 {rec['k7_max_rel']:.1e}",
                          flush=True)        # no E printed (unread until `read`)
                    first = False
            del model
            torch.cuda.empty_cache()
        print(f"seed {seed} done ({time.time() - t0:.0f} s)", flush=True)
    return 0


def load(out: Path) -> dict:
    M = {}
    for seed in SEEDS:
        for s in STEPS:
            for p in V1:
                f = rec_path(out, seed, s, p)
                if not f.exists():
                    raise Refused(f"{f}: missing")
                r = json.loads(f.read_text())
                m1ad.check_populated(r)
                if r.get("code") != code_sha():
                    raise Refused(f"{f}: made by code {r.get('code')}, not {code_sha()}")
                M[(seed, s, p)] = r
    return M


def known_answers(M: dict) -> dict:
    ka = m1ad.known_answers(M)          # K1, K2, K3, K4 (M1ad's, on this unit's records)
    k7 = max(r["k7_max_rel"] for r in M.values())
    if k7 > K7_REL:
        raise Refused(f"K7 fails: an ablated window's outputs differ across positions by {k7:.2e} of max |o|")
    return {**ka, "K7_mean_ablation_max_rel": k7}


def band_split(M: dict, seed: int, step: int, variant: str, fr: str, beta: float) -> dict:
    """Pooled drops' summed relative falls by depth band (t ≤ 6, 7–12, 13–23); t = 24 is the final LN's."""
    out = {b: 0.0 for b in BANDS}
    for p in V1:
        m = np.asarray(M[(seed, step, p)]["variants"][variant][fr])
        e = energy(m, beta)
        for d in drop_split(m, beta):
            for b, (lo, hi) in BANDS.items():
                if lo <= d["t"] <= hi:
                    out[b] += -d["dE"] / abs(e[d["t"] - 1])
    return out


def p_cell(M: dict, seed: int, step: int, fr: str, beta: float, key: str) -> dict:
    nb, Sb = m1ad.drops_of(M, seed, step, "base", fr, beta)
    nr, Sr = m1ad.drops_of(M, seed, step, f"real_{key}", fr, beta)
    pl = [m1ad.drops_of(M, seed, step, f"plc{d}_{key}", fr, beta) for d in range(DRAWS)]
    out = {"n_base": nb, "S_base": Sb, "n_real": nr, "S_real": Sr, "n_placebo": [x[0] for x in pl],
           "S_placebo": [x[1] for x in pl]}
    if nb < THIN:
        return {**out, "thin": True, "label": "not read"}
    rm_real = 1.0 - Sr / Sb
    rm_plc = float(np.median([1.0 - x[1] / Sb for x in pl]))
    return {**out, "thin": False, "Rm_real": rm_real, "Rm_placebo_median": rm_plc,
            "Rm_placebo": [1.0 - x[1] / Sb for x in pl], "label": m1ad.label(rm_real, rm_plc)}


def z_cell(M: dict, seed: int, step: int, fr: str, beta: float, key: str) -> dict:
    nb, Sb = m1ad.drops_of(M, seed, step, "base", fr, beta)
    nz, Sz = m1ad.drops_of(M, seed, step, f"z_{key}", fr, beta)
    return {"n_base": nb, "n_z": nz, "Rm": (1.0 - Sz / Sb) if Sb > 0 else None, "thin": nb < THIN,
            "bands_base": band_split(M, seed, step, "base", fr, beta),
            "bands_z": band_split(M, seed, step, f"z_{key}", fr, beta)}


def read(a) -> int:
    out = Path(a.out)
    M = load(out)
    ka = known_answers(M)
    res = {"known_answers": ka, "code": code_sha(), "p_cells": {}, "p_sentences": {}, "reading": {}, "z_cells": {}}
    for s in STEPS:
        for fr in FRAMES:
            for beta in BETAS:
                for key in P_WINDOWS:
                    cs = {str(sd): p_cell(M, sd, s, fr, beta, key) for sd in SEEDS}
                    res["p_cells"][f"{s}_{fr}_b{beta}_{key}"] = cs
                    res["p_sentences"][f"{s}_{fr}_b{beta}_{key}"] = m1ad.sentence([c["label"] for c in cs.values()])
                for key in Z_WINDOWS:
                    res["z_cells"][f"{s}_{fr}_b{beta}_{key}"] = {str(sd): z_cell(M, sd, s, fr, beta, key) for sd in SEEDS}
    for beta in BETAS:
        for key in P_WINDOWS:
            res["reading"][f"b{beta}_{key}"] = res["p_sentences"][f"{READ_STEP}_raw_b{beta}_{key}"]
    if not any(not c["thin"] for k, cs in res["p_cells"].items() if k.startswith(f"{READ_STEP}_raw_") for c in cs.values()):
        raise Refused("K6 fails: every raw cell at step 1000 is thin")
    res["populated_check"] = [float(c["n_base"]) for cs in res["p_cells"].values() for c in cs.values()]
    write_record(out / "results.json", res, require=["populated_check"])
    print(json.dumps(ka))
    for k, v in res["reading"].items():
        print("READING (raw, 1000)", k, v)
    for k, cs in res["p_cells"].items():
        print("P", k, res["p_sentences"][k], " | ".join(
            f"s{sd}: {c['n_base']}→{c['n_real']} " + ("thin" if c["thin"] else f"Rm {_f(c['Rm_real'])} plc {_f(c['Rm_placebo_median'])}")
            for sd, c in cs.items()))
    for k, cs in res["z_cells"].items():
        print("Z", k, " | ".join(f"s{sd}: {c['n_base']}→{c['n_z']} Rm {_f(c['Rm'])}" for sd, c in cs.items()))
    return 0


def _f(x) -> str:
    """A printed Rm: n/a where the cell has no base fall (Rm None; code review on #490)."""
    return "n/a" if x is None else f"{x:+.2f}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "read"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS), help="run only")
    a = ap.parse_args()
    raise SystemExit(run(a) if a.cmd == "run" else read(a))
