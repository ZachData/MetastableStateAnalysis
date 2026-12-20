"""X19g‴: does `L7H8`'s write part identical tokens? (`design-X19g3.md`, frozen before any output).

    HF_HOME=… METS_DATA=<main>/data python -m trackC_writeup.x19g3 run     # GPU
    METS_DATA=<main>/data python -m trackC_writeup.x19g3 read              # CPU

Tier 1, causal, unregistered. C5 M1y's first-member copy at one head (a pre-hook on layer 7's `attention.dense`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from core.records import write_record
from trackA_force.a1a import DATA, REPO, V1
from trackA_force.a5_seeds import MAX_TOKENS, TOKENIZER, repo_for
from trackC_writeup import c5_m1u as m1u
from trackC_writeup import c5_m1y as m1y

OUT = DATA / "trackC" / "x19g3" / "2026-12-19"
STEPS = (2000, 4000, 8000)
LAYER, HEAD, N_HEADS = 7, 8, 16
KNOWN_STEP = 4000
BAR = m1y.R_NOT                     # 0.1, M1y's placed bar
K1_TOL, K3_TOL = 1e-5, 1e-4
M1Y_RES = DATA / "trackC" / "c5m1y" / "2026-12-13" / "results.json"
TS = m1y.TS
FRAMES = m1y.FRAMES


class Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/x19g3.py").read_bytes()).hexdigest()[:12]


def arms() -> Dict[str, object]:
    """name → ("head", [heads]) at layer 7, or ("A", (lo, hi)) M1y's window arm."""
    out = {f"L7H{h}": ("head", [h]) for h in range(N_HEADS)}
    out["L7"] = ("head", list(range(N_HEADS)))
    out["A6-12"] = ("A", (6, 12))
    return out


# ---------------------------------------------------------------- pure


def recovery(g_patch: float, g_base: float) -> float:
    return (g_patch - g_base) / max(1.0 - g_base, 1e-12)


def step_label(r_target: float, r_mates: Sequence[float], bar: float = BAR) -> str:
    if r_target < bar:
        return "not L7H8's"
    return "L7H8 parts them" if r_target > max(r_mates) else "one of several"


def sentence(raw: str, cen: str) -> str:
    return raw if raw == cen else "frames differ"


def reading(sentences: Sequence[str]) -> str:
    for s in dict.fromkeys(sentences):
        if s != "frames differ" and list(sentences).count(s) >= 2:
            return s
    return "mixed"


# ---------------------------------------------------------------- GPU


def forward(model, enc, device, mem, first, spec=None, capture: Optional[list] = None):
    """One pass; ``spec`` None (baseline), ("head", heads) the per-head copy at layer 7, ("A", window) M1y's arm,
    ("ident", None) the head hook replacing nothing (K2)."""
    import torch
    hooks = []
    memt = torch.as_tensor(mem, device=device)
    firstt = torch.as_tensor(first, device=device)
    if spec is not None and spec[0] in ("head", "ident"):
        dense = model.gpt_neox.layers[LAYER].attention.dense
        k = model.config.hidden_size // model.config.num_attention_heads
        heads = spec[1] if spec[0] == "head" else []

        def pre(m, args):
            x = args[0].clone()
            for h in heads:
                sl = slice(h * k, (h + 1) * k)
                x[0, memt, sl] = x[0, firstt, sl]
            return (x,) + tuple(args[1:])

        def chk(m, args):
            # K4, registered after ``pre``: reads what ``dense`` actually receives, so a copy that did not reach it
            # shows; one entry per call, so a hook that never fired leaves ``capture`` empty (refused in one_prompt).
            # (#489 code review: the first K4 read the copy's own tensor, 0 by construction.)
            x = args[0]
            capture.append(max([0.0] + [float((x[0, memt, h * k:(h + 1) * k] - x[0, firstt, h * k:(h + 1) * k]).abs().max())
                                        for h in heads]))
        hooks.append(dense.register_forward_pre_hook(pre))
        if capture is not None:
            hooks.append(dense.register_forward_pre_hook(chk))
        try:
            with torch.no_grad():
                o = model(**{kk: v.to(device) for kk, v in enc.items()}, output_hidden_states=True)
        finally:
            for hk in hooks:
                hk.remove()
        return [h[0].detach() for h in o.hidden_states]
    if spec is None:
        return m1y.run_patched(model, enc, device, None, None, None)
    ids = enc["input_ids"][0].tolist()
    return m1y.run_patched(model, enc, device, m1y.first_member_matrix(ids), "A", spec[1], mem, first, capture=capture)


def one_prompt(model, tok, prompt: str, device) -> Dict:
    from core.config import PROMPTS
    enc = tok(PROMPTS[prompt], return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
    ids = enc["input_ids"][0].tolist()
    iu, ju, _ = m1u.same_pairs(ids)
    mem, first = m1y.member_index(ids)
    base = forward(model, enc, device, mem, first)
    ident = forward(model, enc, device, mem, first, ("ident", None))
    braw, bcen, bmu = m1y.pair_cos(base, iu, ju)
    rec = {"prompt": prompt, "n": len(ids), "i": iu.tolist(), "j": ju.tolist(),
           "k2_identity_max_abs": max(float((a - b).abs().max()) for a, b in zip(base, ident)),
           "base_raw_all": [braw[t].tolist() for t in range(1, m1y.L + 1)],
           "base": {"raw": {str(t): braw[t].tolist() for t in TS}, "cen": {str(t): bcen[t].tolist() for t in TS}},
           "runs": {}}
    for name, spec in arms().items():
        cap: list = []
        hs = forward(model, enc, device, mem, first, spec, capture=cap)
        raw, cen, _ = m1y.pair_cos(hs, iu, ju, base_mu=bmu)
        if spec[0] == "head" and not cap:
            raise Refused(f"{prompt} {name}: the head hook never fired")
        rec["runs"][name] = {"raw": {str(t): raw[t].tolist() for t in TS}, "cen": {str(t): cen[t].tolist() for t in TS},
                             "k4": max(cap) if cap else 0.0, "k4_calls": len(cap)}
    return rec


def run(out: Path) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from transformers import AutoTokenizer, GPTNeoXForCausalLM
    from core.models import from_pretrained_eager
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise SystemExit("refusing: no CUDA device")
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    for step in STEPS:
        f = out / f"step{step}.json"
        if f.exists():
            continue
        t0 = time.time()
        model = from_pretrained_eager(GPTNeoXForCausalLM, repo_for(0), revision=f"step{step}",
                                      torch_dtype=torch.float32).to(device).eval()
        recs = {p: one_prompt(model, tok, p, device) for p in V1}
        for p, r in recs.items():
            m1y.check_populated({**r, "seed": 0, "step": step})
        write_record(f, {"step": step, "code": code_sha(), "prompts": recs}, require=["prompts"], indent=None)
        print(json.dumps({"step": step, "s": round(time.time() - t0)}), flush=True)
        del model
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- read (CPU)


def medians(recs: Dict, key: Optional[str], fr: str) -> Dict[str, float]:
    src = (lambda r: r["base"]) if key is None else (lambda r: r["runs"][key])
    return {str(t): float(np.median(np.concatenate([np.asarray(src(recs[p])[fr][str(t)]) for p in V1]))) for t in TS}


def read(out: Path) -> Dict:
    M = {s: json.loads((out / f"step{s}.json").read_text()) for s in STEPS}
    for s, r in M.items():
        if r.get("code") != code_sha():
            raise Refused(f"step{s}.json from other code ({r.get('code')} against {code_sha()})")
    ka = {"K1": 0.0, "K2": 0.0, "K4": 0.0}
    for p in V1:
        rec = M[KNOWN_STEP]["prompts"][p]
        ref = json.loads(m1u.rec_path(m1y.M1U, 0, KNOWN_STEP, p).read_text())
        if ref["i"] != rec["i"] or ref["j"] != rec["j"]:
            raise Refused(f"{p}: pair set differs from C5 M1u's")
        ka["K1"] = max(ka["K1"], float(np.abs(np.asarray(ref["G_raw"])[1:m1y.L + 1] - np.asarray(rec["base_raw_all"])).max()))
    for s, r in M.items():
        for p in V1:
            ka["K2"] = max(ka["K2"], r["prompts"][p]["k2_identity_max_abs"])
            ka["K4"] = max(ka["K4"], max(v["k4"] for v in r["prompts"][p]["runs"].values()))
    m1y_res = json.loads(M1Y_RES.read_text())
    ka["K3"] = {}
    res = {"code": code_sha(), "cells": {}, "sentences": {}}
    for s in STEPS:
        recs = M[s]["prompts"]
        cell = {}
        for fr in FRAMES:
            bm = medians(recs, None, fr)
            R = {k: recovery(medians(recs, k, fr)["24"], bm["24"]) for k in arms()}
            R12 = {k: recovery(medians(recs, k, fr)["12"], bm["12"]) for k in ("L7H8", "L7")}
            mates = [R[f"L7H{h}"] for h in range(N_HEADS) if h != HEAD]
            cell[fr] = {"label": step_label(R["L7H8"], mates), "R": R, "R12": R12,
                        "rank_of_L7H8": int(sum(x < R["L7H8"] for x in mates)), "share_of_L7": R["L7H8"] / R["L7"] if R["L7"] else None}
            if s == KNOWN_STEP:
                ka["K3"][fr] = abs(R["A6-12"] - m1y_res["cells"][str(KNOWN_STEP)]["0"][fr]["A6-12"]["R"])
        res["cells"][str(s)] = cell
        res["sentences"][str(s)] = sentence(cell["raw"]["label"], cell["cen"]["label"])
    ka["pass"] = bool(ka["K1"] <= K1_TOL and ka["K2"] == 0 and ka["K4"] == 0 and max(ka["K3"].values()) <= K3_TOL)
    res["known_answers"] = ka
    if not ka["pass"]:
        write_record(out / "refused.json", res, require=["known_answers"])
        raise Refused(f"known answers fail: {ka}")
    res["reading"] = reading(list(res["sentences"].values()))
    write_record(out / "reading.json", res, require=["cells"])
    print(json.dumps({"known": ka, "sentences": res["sentences"], "reading": res["reading"],
                      "R": {s: {fr: {k: round(v, 3) for k, v in c[fr]["R"].items() if k in ("L7H8", "L7", "A6-12")}
                                for fr in FRAMES} for s, c in res["cells"].items()}}, indent=1))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "read"))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "run":
        run(out)
    else:
        read(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
