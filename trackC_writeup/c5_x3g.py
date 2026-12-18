"""C5 X3g: is the parting of identical tokens more than a cross-context baseline? (`trackC_writeup/design-C5x3g.md`,
frozen 2026-12-17 14:00, amended 14:10 before code).

For each same-id pair (i < j) of a v1 prompt A (M1u's set P), the in-text pair is (row i, row j) of A's pass. The
cross pair is (row i of A's pass, row j of a pass over a sequence whose token j is still w = A[j] but whose context
before j is a library text B). One B per (prompt, j) (amended 14:10). The dose arms replace only the nearest d tokens
before j. d = 0 is the sequence A itself, which is K2's planted null: it must give the in-text rows bit for bit.

Every sequence is passed at A's full length n in a batch of BS rows, so every pass has the same shape (the positions
after j are A's tokens; causal attention makes row j independent of them). A's own pass is a batch of BS copies of A.

    python -m trackC_writeup.c5_x3g run  --out <dir>    # GPU
    python -m trackC_writeup.c5_x3g read --out <dir>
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
from trackC_writeup.c5_m1u import same_pairs

SEEDS = (0, 1, 4)
STEPS = (0, 128, 512, 1000, 4000, 143000)
READ_STEPS = (512, 4000)
T = 25
N_LIB = 1024
LIB_LEN = 512
DOSES = (1, 4, 16)
ARMS = ("x0", "x1") + tuple(f"d{d}" for d in DOSES)       # x0: the read (draw seed 0, all of B); x1: the second draw
BS = 16
MORE, LESS = 1.25, 0.8                                    # placed at the freeze (the rule R_x)
AVAIL = 1e-6                                              # R_t is reported only where median parting_cross exceeds this
N_BOOT = 2000


class Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c5_x3g.py").read_bytes()).hexdigest()[:12]


def rec_path(out: Path, seed: int, step: int, prompt: str) -> Path:
    return out / f"seed{seed}" / f"step{step}_{prompt}.npz"


# --- pure pieces (tested in tests/test_c5_x3g.py) -----------------------------------------------------------------

def draws(js_by_prompt: dict, draw_seed: int) -> dict:
    """One library index per (prompt, j), without replacement inside a prompt; fixed by (draw_seed, prompt's index in V1)."""
    out = {}
    for k, p in enumerate(V1):
        js = js_by_prompt[p]
        rng = np.random.default_rng([draw_seed, k])
        out[p] = rng.choice(N_LIB, size=len(js), replace=False).astype(int)
    return out


def cross_seq(a_ids, b_ids, j: int, d) -> np.ndarray:
    """A's ids with positions max(0, j − d) … j − 1 taken from B (d = "all": 0 … j − 1; d = 0: A itself). Token j stays w."""
    a = np.asarray(a_ids).copy()
    lo = 0 if d == "all" else max(0, j - int(d))
    if j > len(b_ids):
        raise Refused(f"B has {len(b_ids)} tokens, position {j} asked")
    a[lo:j] = np.asarray(b_ids)[lo:j]
    return a


def unit(X: np.ndarray) -> np.ndarray:
    return X / np.linalg.norm(X, axis=-1, keepdims=True)


def pair_G(UA: np.ndarray, i, Y: np.ndarray, mean=None, mean_y=None) -> np.ndarray:
    """Cosines of (row i of A's unit cloud, Y's rows); centred by `mean` (A's) for both members when given;
    `mean_y` (one per Y row) centres the second member by its own sequence instead (the beside)."""
    X = UA[np.asarray(i)]
    if mean is None:
        return (X * Y).sum(-1)
    Yc = Y - (mean if mean_y is None else mean_y)
    return (unit(X - mean) * unit(Yc)).sum(-1)


def ratio(p_in: np.ndarray, p_cross: np.ndarray):
    """R = median(parting_in) / median(parting_cross), None where the denominator's median is ≤ AVAIL."""
    den = float(np.median(p_cross))
    return None if den <= AVAIL else float(np.median(p_in)) / den


def label(R) -> str:
    if R is None:
        return "unavailable"
    return "more" if R > MORE else ("less" if R < LESS else "generic")


def outcome(labels: dict) -> str:
    """labels[(seed, step)] for steps READ_STEPS: ≥ 2 of 3 seeds with the same label at both steps, else 'mixed'."""
    names = {"more": "more than baseline", "less": "less than baseline", "generic": "generic"}
    for lab, name in names.items():
        if sum(all(labels[(s, st)] == lab for st in READ_STEPS) for s in SEEDS) >= 2:
            return name
    return "mixed"


def frac_ci(p_in_by_prompt: list, p_cross_by_prompt: list, rng) -> dict:
    """U3: the fraction of pairs with parting_in > parting_cross, CI by resampling prompts (pairs pooled inside)."""
    k = len(p_in_by_prompt)
    hit = [np.asarray(a) > np.asarray(b) for a, b in zip(p_in_by_prompt, p_cross_by_prompt)]
    est = float(np.concatenate(hit).mean())
    boots = []
    for _ in range(N_BOOT):
        pick = rng.integers(0, k, k)
        boots.append(float(np.concatenate([hit[q] for q in pick]).mean()))
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"fraction": est, "ci": [float(lo), float(hi)]}


# --- the GPU pass -------------------------------------------------------------------------------------------------

def _rows(model, seqs: np.ndarray, js: np.ndarray, own: bool, device):
    """Unit rows at position js[k] of each sequence, every state: (T, len(seqs), d) float64; with own, the mean of each
    sequence's unit rows 0 … js[k] too. Every batch has shape (BS, n)."""
    import torch
    n_seq, n = seqs.shape
    out, means = [], []
    for b0 in range(0, n_seq, BS):
        chunk = seqs[b0:b0 + BS]
        jc = js[b0:b0 + BS]
        m = len(chunk)
        if m < BS:                                         # pad the batch with copies of its first row; dropped below
            chunk = np.concatenate([chunk, np.repeat(chunk[:1], BS - m, 0)])
        ids = torch.as_tensor(chunk, device=device)
        with torch.no_grad():
            hs = model.gpt_neox(input_ids=ids, output_hidden_states=True).hidden_states       # the base model: no logits (they OOM at BS 16)
        ar = torch.arange(m, device=device)
        jt = torch.as_tensor(jc, device=device)
        r, mu = [], []
        for h in hs:
            U = torch.nn.functional.normalize(h.to(torch.float32), p=2, dim=-1)
            r.append(U[ar, jt].double().cpu().numpy())
            if own:
                mask = (torch.arange(n, device=device)[None, :] <= jt[:, None]).double()
                mu.append(((U[:m].double() * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)).cpu().numpy())
        out.append(np.stack(r))
        if own:
            means.append(np.stack(mu))
        del hs
    return np.concatenate(out, 1), (np.concatenate(means, 1) if own else None)


def one_prompt(model, a_ids: list, lib_ids: list, dr0, dr1, device) -> dict:
    import torch
    a = np.asarray(a_ids, dtype=np.int64)
    n = len(a)
    iu, ju, cnt = same_pairs(a)
    js = np.unique(ju)
    with torch.no_grad():
        hs = model.gpt_neox(input_ids=torch.as_tensor(np.repeat(a[None], BS, 0), device=device), output_hidden_states=True).hidden_states
    UA = np.stack([torch.nn.functional.normalize(h.to(torch.float32), p=2, dim=-1)[0].double().cpu().numpy() for h in hs])   # (T, n, d)
    del hs
    meanA = UA.mean(1)                                                                     # (T, d)
    where = {int(j): k for k, j in enumerate(js)}
    col = np.array([where[int(j)] for j in ju])                                            # pair → its j's row
    rec = {"ids": a, "i": iu, "j": ju, "count": cnt, "js": js, "draw0": dr0, "draw1": dr1}
    for fr in ("raw", "cen"):
        rec[f"in_{fr}"] = np.stack([pair_G(UA[t], iu, UA[t][ju], None if fr == "raw" else meanA[t]) for t in range(T)])
    # K2: d = 0 is A itself, passed in the cross path
    Y0, _ = _rows(model, np.stack([cross_seq(a, a, int(j), 0) for j in js]), js, False, device)
    rec["k2_row_maxdiff"] = float(np.abs(Y0 - UA[:, js]).max())
    for fr in ("raw", "cen"):
        g = np.stack([pair_G(UA[t], iu, Y0[t][col], None if fr == "raw" else meanA[t]) for t in range(T)])
        rec[f"k2_G_maxdiff_{fr}"] = float(np.abs(g - rec[f"in_{fr}"]).max())
    del Y0
    for arm in ARMS:
        dr = dr1 if arm == "x1" else dr0
        d = "all" if arm in ("x0", "x1") else int(arm[1:])
        seqs = np.stack([cross_seq(a, lib_ids[int(b)], int(j), d) for j, b in zip(js, dr)])
        Y, own = _rows(model, seqs, js, arm == "x0", device)
        keep = range(T) if arm == "x0" else (T - 1,)                                        # all states for the read arm, the last for the rest
        for fr in ("raw", "cen"):
            rec[f"{arm}_{fr}"] = np.stack([pair_G(UA[t], iu, Y[t][col], None if fr == "raw" else meanA[t]) for t in keep])
        if arm == "x0":
            rec["x0_own"] = np.stack([pair_G(UA[t], iu, Y[t][col], meanA[t], own[t][col]) for t in range(T)])
            rec["x0_state0_maxdiff_raw"] = float(np.abs(1.0 - rec["x0_raw"][0]).max())
        del Y, own
    return rec


def check_populated(rec: dict) -> None:
    P = len(rec["i"])
    if P == 0:
        raise Refused("no pairs")
    for k in ("in_raw", "in_cen", "x0_raw", "x0_cen", "x0_own"):
        G = rec[k]
        # rows are normalised in float32, so a cosine can exceed 1 by a few float32 ulps (M1u's bound: 1e-6)
        if G.shape != (T, P) or not np.all(np.isfinite(G)) or np.abs(G).max() > 1 + 1e-6:
            raise Refused(f"{k}: {G.shape}, finite {np.all(np.isfinite(G))}, max |G| − 1 {np.abs(G).max() - 1:.2e}")
    for arm in ARMS[1:]:
        for fr in ("raw", "cen"):
            if rec[f"{arm}_{fr}"].shape != (1, P) or not np.all(np.isfinite(rec[f"{arm}_{fr}"])):
                raise Refused(f"{arm}_{fr}: {rec[f'{arm}_{fr}'].shape}")


def library_ids(tok):
    from core import library
    items = library.load("val", N_LIB, context="C5 X3g's unrelated texts")
    # re-tokenizing a text cut at a character offset can merge its last tokens: some come out a few short of 512,
    # so the check that matters is per draw (`check_draws`): B must cover positions 0 … j − 1
    ids = [tok(it.text, add_special_tokens=False)["input_ids"][:LIB_LEN] for it in items]
    return ids, library.library_hash("val", N_LIB)


def check_draws(js_by: dict, D: dict, lib: list) -> None:
    bad = [(p, int(j), int(b), len(lib[int(b)])) for p in V1 for j, b in zip(js_by[p], D[p]) if len(lib[int(b)]) < j]
    if bad:
        raise Refused(f"{len(bad)} draws whose B is shorter than j (first {bad[:3]})")


def run(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from transformers import AutoTokenizer, GPTNeoXForCausalLM
    from core.config import PROMPTS
    from core.models import from_pretrained_eager
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise SystemExit("refusing: no CUDA device (the passes are the GPU's)")
    device = torch.device("cuda")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    lib, lib_hash = library_ids(tok)
    A = {p: tok(PROMPTS[p], truncation=True, max_length=MAX_TOKENS)["input_ids"] for p in V1}
    js_by = {p: np.unique(same_pairs(np.asarray(A[p]))[1]) for p in V1}
    D0, D1 = draws(js_by, 0), draws(js_by, 1)
    check_draws(js_by, D0, lib)
    check_draws(js_by, D1, lib)
    # one plan per invocation: seed 0's checkpoints and seeds 1 and 4's sit in different HF caches
    write_record(out / f"plan_seeds{'-'.join(map(str, a.seeds))}.json", {"design": "trackC_writeup/design-C5x3g.md", "code": code_sha(), "seeds": list(SEEDS),
                 "steps": list(STEPS), "prompts": list(V1), "arms": list(ARMS), "doses": list(DOSES), "batch": BS,
                 "library": {"split": "val", "k": N_LIB, "hash": lib_hash, "tokens": LIB_LEN, "shortest": min(map(len, lib))},
                 "draw0": {p: D0[p].tolist() for p in V1}, "draw1": {p: D1[p].tolist() for p in V1},
                 "distinct_j": int(sum(len(v) for v in js_by.values())), "dtype": "float32", "tf32": False,
                 "hf_home": os.environ.get("HF_HOME", "")}, require=["steps", "distinct_j"])
    t0, first = time.time(), True
    for seed in a.seeds:
        (out / f"seed{seed}").mkdir(parents=True, exist_ok=True)
        for step in STEPS:
            todo = [p for p in V1 if not rec_path(out, seed, step, p).exists()]
            if not todo:
                continue
            model = from_pretrained_eager(GPTNeoXForCausalLM, repo_for(seed), revision=f"step{step}",
                                          torch_dtype=torch.float32).to(device).eval()
            for p in todo:
                rec = one_prompt(model, A[p], lib, D0[p], D1[p], device)
                check_populated(rec)
                if rec["k2_row_maxdiff"] != 0.0:
                    raise Refused(f"K2: seed {seed} step {step} {p}: A passed in the cross path differs from A's pass by "
                                  f"{rec['k2_row_maxdiff']:.3e}")
                np.savez_compressed(rec_path(out, seed, step, p), seed=seed, step=step, code=code_sha(), **rec)
                if first:
                    print(f"first record populated: seed {seed} step {step} {p} n {len(A[p])} pairs {len(rec['i'])} "
                          f"js {len(rec['js'])}; K2 row diff {rec['k2_row_maxdiff']}; cen median G state 12 in "
                          f"{np.median(rec['in_cen'][12]):.3f} cross {np.median(rec['x0_cen'][12]):.3f}; state 24 in "
                          f"{np.median(rec['in_cen'][24]):.3f} cross {np.median(rec['x0_cen'][24]):.3f} "
                          f"({time.time() - t0:.0f} s)", flush=True)
                    first = False
            del model
            torch.cuda.empty_cache()
            print(f"seed {seed} step {step} done ({time.time() - t0:.0f} s)", flush=True)
    return 0


# --- the read -----------------------------------------------------------------------------------------------------

def load(out: Path) -> dict:
    M = {}
    for seed in SEEDS:
        for s in STEPS:
            for p in V1:
                f = rec_path(out, seed, s, p)
                if not f.exists():
                    raise Refused(f"{f}: missing")
                with np.load(f) as z:
                    r = {k: z[k] for k in z.files}
                check_populated(r)
                M[(seed, s, p)] = r
    return M


def known_answers(M: dict, m1u: Path) -> dict:
    k1 = max(max(float(np.abs(1 - r["in_raw"][0]).max()), float(r["x0_state0_maxdiff_raw"])) for r in M.values())
    k2 = max(max(float(r["k2_row_maxdiff"]), float(r["k2_G_maxdiff_raw"]), float(r["k2_G_maxdiff_cen"])) for r in M.values())
    k4 = 0
    for p in V1:
        ref = json.loads((m1u / "seed0" / "records" / f"step128_{p}.json").read_text())
        k4 = max(k4, max(abs(len(ref["i"]) - len(r["i"])) for (sd, s, q), r in M.items() if q == p))
    if k1 > 1e-5 or k2 != 0.0 or k4 != 0:
        raise Refused(f"known answers fail: K1 {k1:.2e}, K2 {k2:.2e}, K4 pair-count diff {k4}")
    return {"K1_state0_worst_raw": k1, "K2_worst (bit for bit)": k2, "K4_pair_count_diff_vs_m1u": k4}


def cell(M: dict, seed: int, step: int, fr: str, rng) -> dict:
    """One (seed, step, frame): R_t (U1), R_24 by gap tercile and by count (U2), the U3 fraction, the dose curve."""
    pin = [1 - M[(seed, step, p)][f"in_{fr}"] for p in V1]
    px = [1 - M[(seed, step, p)][f"x0_{fr}"] for p in V1]
    PIN, PX = np.concatenate(pin, 1), np.concatenate(px, 1)
    gap = np.concatenate([M[(seed, step, p)]["j"] - M[(seed, step, p)]["i"] for p in V1])
    cnt = np.concatenate([M[(seed, step, p)]["count"] for p in V1])
    q1, q2 = np.quantile(gap, [1 / 3, 2 / 3])
    terc = [gap <= q1, (gap > q1) & (gap <= q2), gap > q2]
    R24 = ratio(PIN[-1], PX[-1])
    dose = {}
    for arm in ARMS[1:]:
        dx = np.concatenate([1 - M[(seed, step, p)][f"{arm}_{fr}"][0] for p in V1])
        dose[arm] = ratio(PIN[-1], dx)
    out = {"pairs": int(PIN.shape[1]), "R_t": [ratio(PIN[t], PX[t]) for t in range(T)], "R_24": R24, "label": label(R24),
           "median_parting_in_24": float(np.median(PIN[-1])), "median_parting_cross_24": float(np.median(PX[-1])),
           "U2_gap_terciles_R24": [ratio(PIN[-1][m], PX[-1][m]) if m.any() else None for m in terc],
           "U2_count_R24": {"c2": ratio(PIN[-1][cnt == 2], PX[-1][cnt == 2]) if (cnt == 2).any() else None,
                            "c5plus": ratio(PIN[-1][cnt >= 5], PX[-1][cnt >= 5]) if (cnt >= 5).any() else None},
           "U3": frac_ci([a[-1] for a in pin], [b[-1] for b in px], rng), "dose_R24": dose}
    if fr == "cen":
        own = np.concatenate([1 - M[(seed, step, p)]["x0_own"][-1] for p in V1])
        out["beside_own_mean_R24 (includes the mean difference)"] = ratio(PIN[-1], own)
    return out


def read(a) -> int:
    out = Path(a.out)
    M = load(out)
    m1u = sorted((Path(os.environ.get("METS_DATA", REPO / "data")) / "trackC" / "c5m1u").glob("2026-*"))[-1]
    ka = known_answers(M, m1u)
    rng = np.random.default_rng(0)
    res = {"known_answers": ka, "code": code_sha(), "m1u_reference": str(m1u), "cells": {}}
    for fr in ("cen", "raw"):
        for s in STEPS:
            for sd in SEEDS:
                res["cells"].setdefault(fr, {}).setdefault(str(s), {})[str(sd)] = cell(M, sd, s, fr, rng)
    labels = {(sd, s): res["cells"]["cen"][str(s)][str(sd)]["label"] for sd in SEEDS for s in READ_STEPS}
    res["reading"] = outcome(labels)
    res["reading_labels"] = {f"seed{sd}_step{s}": v for (sd, s), v in labels.items()}
    res["populated_check"] = res["cells"]["cen"]["512"]["0"]["R_24"]
    write_record(out / "results.json", res, require=["populated_check"])
    print(json.dumps(ka))
    print("READING", res["reading"], json.dumps(res["reading_labels"]))
    for fr, bys in res["cells"].items():
        for s, cs in bys.items():
            for sd, c in cs.items():
                rt = c["R_t"]
                print(fr, s, sd, "pairs", c["pairs"], "R@6,12,18,24", [None if rt[t] is None else round(rt[t], 3) for t in (6, 12, 18, 24)],
                      c["label"], "U3", round(c["U3"]["fraction"], 3), [round(x, 3) for x in c["U3"]["ci"]],
                      "dose", {k: (None if v is None else round(v, 3)) for k, v in c["dose_R24"].items()})
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "read"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS), help="run only")
    a = ap.parse_args()
    raise SystemExit(run(a) if a.cmd == "run" else read(a))
