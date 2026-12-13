"""C5 M1ae: which sublayer writes the energy break's drops? (`design-C5m1ae.md`, frozen before any code or output).

    HF_HOME=… python -m trackC_writeup.c5_m1ae run --out <dir> --seeds 0   (and --seeds 1 4 with the HDD cache)
    python -m trackC_writeup.c5_m1ae read --out <dir>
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
from trackA_force.a1a import DATA, REPO, V1
from trackA_force.a5_seeds import MAX_TOKENS, REL_TOL, TOKENIZER, repo_for
from trackC_writeup import c2_aniso
from trackC_writeup import c5_m1x as m1x
from trackC_writeup.c5_m1_moments import energy

SEEDS = (0, 1, 4)
STEPS = (512, 1000)
FRAMES = ("raw", "cen")
BETAS = (1.0, 3.5)
NL = 24                                      # layers; transitions t = 1…23 are decomposed (state 24 follows the final LN)
THIN, SHARE_BAR = 10, 0.5                    # placed (design "Statistics")
K1_TOL, K2_TOL, K3_TOL = 1e-5, 1e-6, 1e-6    # placed: float32 arithmetic (design "Known answers")
M1X = DATA / "trackC" / "c5m1x" / "2026-12-13"


class Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c5_m1ae.py").read_bytes()).hexdigest()[:12]


def rec_path(out: Path, seed: int, step: int, prompt: str) -> Path:
    return out / f"seed{seed}" / "records" / f"step{step}_{prompt}.json"


def cloud_E(h) -> dict:
    """E_β of the raw and the centred unit-sphere cloud of one state (a float32 (n, d) tensor on the CPU)."""
    from core.models import layernorm_to_sphere
    U32 = layernorm_to_sphere(h).numpy()
    m = {"raw": m1x.moments((U32 @ U32.T).astype(np.float64)), "cen": m1x.cloud_moments(c2_aniso.centred(U32))}
    return {fr: {str(b): float(energy(np.asarray(m[fr]), b)) for b in BETAS} for fr in FRAMES}


def one_pass(model, tok, prompt: str, device) -> dict:
    import torch
    from core.config import PROMPTS
    enc = tok(PROMPTS[prompt], return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
    n = int(enc["input_ids"].shape[1])
    A, Mo, hooks = [None] * NL, [None] * NL, []
    for l, layer in enumerate(model.gpt_neox.layers):
        def ha(mod, inp, out, l=l):
            A[l] = (out[0] if isinstance(out, tuple) else out)[0].detach()
        def hm(mod, inp, out, l=l):
            Mo[l] = (out[0] if isinstance(out, tuple) and out.__class__ is tuple else out)[0].detach() if out.dim() == 3 else out.detach()
        hooks += [layer.attention.register_forward_hook(ha), layer.mlp.register_forward_hook(hm)]
    try:
        with torch.no_grad():
            o = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True)
    finally:
        for h in hooks:
            h.remove()
    hs = [h[0].detach() for h in o.hidden_states]
    rec = {"prompt": prompt, "n": n}
    full = [cloud_E(h.cpu()) for h in hs]
    rec["k2_rel"] = max(float((hs[t - 1] + A[t - 1] + Mo[t - 1] - hs[t]).abs().max() / hs[t].abs().max()) for t in range(1, NL))
    ea, em, erec = [], [], []
    for t in range(1, NL):
        ea.append(cloud_E((hs[t - 1] + A[t - 1]).cpu()))
        em.append(cloud_E((hs[t - 1] + Mo[t - 1]).cpu()))
        erec.append(cloud_E((hs[t - 1] + A[t - 1] + Mo[t - 1]).cpu()))
    for fr in FRAMES:
        rec["E_" + fr] = {str(b): {"full": [full[t][fr][str(b)] for t in range(NL + 1)], "a": [e[fr][str(b)] for e in ea], "m": [e[fr][str(b)] for e in em],
                                   "recon": [e[fr][str(b)] for e in erec]} for b in BETAS}
    return rec


def check_populated(rec: dict) -> None:
    for fr in FRAMES:
        for b in BETAS:
            d = rec["E_" + fr][str(b)]
            if len(d["full"]) != NL + 1 or any(len(d[k]) != NL - 1 for k in ("a", "m", "recon")):
                raise Refused(f"{rec.get('seed')} {rec.get('step')} {rec.get('prompt')} {fr} {b}: lengths")
            v = np.asarray(d["full"] + d["a"] + d["m"] + d["recon"], float)
            if not np.all(np.isfinite(v)) or np.any(v <= 0):
                raise Refused(f"{rec.get('seed')} {rec.get('step')} {rec.get('prompt')} {fr} {b}: E not finite and positive")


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
    write_record(out / "plan.json", {"design": "trackC_writeup/design-C5m1ae.md", "code": code_sha(), "seeds": list(SEEDS), "steps": list(STEPS), "prompts": list(V1),
                 "dtype": "float32", "tf32": False, "hf_home": os.environ.get("HF_HOME", "")}, require=["steps"])
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    t0, first = time.time(), True
    for seed in a.seeds:
        (out / f"seed{seed}" / "records").mkdir(parents=True, exist_ok=True)
        for step in STEPS:
            todo = [p for p in V1 if not rec_path(out, seed, step, p).exists()]
            if not todo:
                continue
            model = from_pretrained_eager(GPTNeoXForCausalLM, repo_for(seed), revision=f"step{step}", torch_dtype=torch.float32).to(device).eval()
            for p in todo:
                rec = one_pass(model, tok, p, device)
                rec.update(seed=seed, step=step, code=code_sha())
                check_populated(rec)
                write_record(rec_path(out, seed, step, p), rec, require=["E_raw"], indent=None)
                if first:
                    d = rec["E_raw"]["3.5"]
                    print(f"first record populated: seed {seed} step {step} {p} n {rec['n']} k2_rel {rec['k2_rel']:.1e} E3.5 raw full[0,12,24] {d['full'][0]:.4f} {d['full'][12]:.4f} {d['full'][24]:.4f}", flush=True)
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
                check_populated(r)
                M[(seed, s, p)] = r
    return M


def drops_of(full: np.ndarray) -> list:
    """Transitions t = 1…23 whose relative fall exceeds REL_TOL (the break's own rule)."""
    return [t for t in range(1, NL) if (full[t - 1] - full[t]) / abs(full[t - 1]) > REL_TOL]


def known_answers(M: dict) -> dict:
    k1, k2, k3, nd = 0.0, 0.0, 0.0, 0
    for (seed, s, p), r in M.items():
        ref = json.loads((M1X / f"seed{seed}" / "records" / f"step{s}_{p}.json").read_text())
        k2 = max(k2, r["k2_rel"])
        for fr in FRAMES:
            for b in BETAS:
                d = r["E_" + fr][str(b)]
                eref = energy(np.asarray(ref["m_" + fr]), b)
                full = np.asarray(d["full"])
                k1 = max(k1, float(np.max(np.abs(full - eref) / np.abs(eref))))
                nd += int(drops_of(full) != drops_of(eref))
                k3 = max(k3, float(np.max(np.abs(np.asarray(d["recon"]) - full[1:NL]) / np.abs(full[1:NL]))))
    if k1 > K1_TOL or nd or k2 > K2_TOL or k3 > K3_TOL:
        raise Refused(f"known answers fail: K1 {k1:.2e} ({K1_TOL}), drop-set differences {nd}, K2 {k2:.2e} ({K2_TOL}), K3 {k3:.2e} ({K3_TOL})")
    return {"K1_E_vs_c5m1x_worst": k1, "K1_drop_set_differences": nd, "K2_reconstruction_rel_worst": k2, "K3_recon_E_vs_E_worst": k3}


def shares(dE, dEa, dEm) -> tuple:
    """(s_a, s_m, s_int) of one transition; they sum to 1 (design K5, tested)."""
    return dEa / dE, dEm / dE, 1.0 - dEa / dE - dEm / dE


def cell(M: dict, seed: int, step: int, fr: str, beta: float) -> dict:
    rows = []
    for p in V1:
        d = M[(seed, step, p)]["E_" + fr][str(beta)]
        full, ea, em = np.asarray(d["full"]), np.asarray(d["a"]), np.asarray(d["m"])
        for t in drops_of(full):
            dE, dEa, dEm = full[t] - full[t - 1], ea[t - 1] - full[t - 1], em[t - 1] - full[t - 1]
            rows.append((t, dE, dEa, dEm) + shares(dE, dEa, dEm))
    n = len(rows)
    if n < THIN:
        return {"drops": n, "thin": True, "label": "not read"}
    R = np.asarray(rows, float)
    med = {"a": float(np.median(R[:, 4])), "m": float(np.median(R[:, 5])), "int": float(np.median(R[:, 6]))}
    tot = R[:, 1].sum()
    w = {"a": float(R[:, 2].sum() / tot), "m": float(R[:, 3].sum() / tot), "int": float(1.0 - R[:, 2].sum() / tot - R[:, 3].sum() / tot)}
    ts = R[:, 0]
    where = {"t<=6": float(np.mean(ts <= 6)), "7-12": float(np.mean((ts >= 7) & (ts <= 12))), "13-23": float(np.mean(ts >= 13))}
    lab = "attention" if med["a"] >= SHARE_BAR else "MLP" if med["m"] >= SHARE_BAR else "interaction" if med["int"] >= SHARE_BAR else "split"
    return {"drops": n, "thin": False, "median": med, "weighted": w, "where": where, "label": lab}


def sentence(labels: list) -> str:
    for lab in dict.fromkeys(labels):
        if lab != "not read" and sum(x == lab for x in labels) >= 2:
            return lab
    return "not read" if all(l == "not read" for l in labels) else "mixed"


def read(a) -> int:
    out = Path(a.out)
    M = load(out)
    ka = known_answers(M)
    res = {"known_answers": ka, "code": code_sha(), "cells": {}, "sentences": {}, "headline": {}}
    for s in STEPS:
        for fr in FRAMES:
            for b in BETAS:
                cs = {str(sd): cell(M, sd, s, fr, b) for sd in SEEDS}
                res["cells"][f"{s}_{fr}_b{b}"] = cs
                res["sentences"][f"{s}_{fr}_b{b}"] = sentence([c["label"] for c in cs.values()])
    for s in STEPS:
        for b in BETAS:
            r, c = res["sentences"][f"{s}_raw_b{b}"], res["sentences"][f"{s}_cen_b{b}"]
            res["headline"][f"{s}_b{b}"] = r if r == c else f"frames differ (raw {r}, centred {c})"
    res["populated_check"] = [float(c["drops"]) for cs in res["cells"].values() for c in cs.values()]
    write_record(out / "results.json", res, require=["populated_check"])
    print(json.dumps(ka))
    for k, v in res["headline"].items():
        print("HEAD", k, v)
    for k, cs in res["cells"].items():
        print(k, res["sentences"][k], " | ".join(f"s{sd}: drops {c['drops']} " + ("thin" if c["thin"] else f"med a {c['median']['a']:+.2f} m {c['median']['m']:+.2f} int {c['median']['int']:+.2f} wtd a {c['weighted']['a']:+.2f} m {c['weighted']['m']:+.2f} int {c['weighted']['int']:+.2f} where {[round(x, 2) for x in c['where'].values()]}") for sd, c in cs.items()))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "read"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS), help="run only: which seeds to pass (read reads all of SEEDS)")
    a = ap.parse_args()
    raise SystemExit(run(a) if a.cmd == "run" else read(a))
