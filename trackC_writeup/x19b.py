"""X19b: the sign test on identical tokens' parting (`design-X19.md` "X19b", frozen before any output).

    METS_DATA=<main>/data HF_HOME=… python -m trackC_writeup.x19b pass      # GPU, resumable
    METS_DATA=<main>/data python -m trackC_writeup.x19b gate                 # CPU, on seed 0 step 1000's pass
    METS_DATA=<main>/data python -m trackC_writeup.x19b read

Per same-id pair and layer: c = cos(a_i - a_j, ctx_i - ctx_j), a the layer's attention output, ctx the prefix mean of
the layer's input tokens on the unit sphere (token 0 left out).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from core.records import write_record

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("METS_DATA", REPO / "data"))
OUT = DATA / "trackC" / "x19" / "2026-12-16-b"
SEEDS = (0, 1, 4)
STEPS = (128, 256, 512, 1000, 2000, 4000, 143000)
LAYERS = (3, 4, 5, 6)
CUM_AT = 7
N_BOOT = 5000
N_NULL = 10
SEED = 20261218
K2_TOL = 1e-4            # placed: as c5_m1v's K2 (float32 model, float64 sums)
MIN_PAIRS = 50           # placed: a cell with fewer pairs is refused


class Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/x19b.py").read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- statistics (pure numpy; tested)


def prefix_ctx(U: np.ndarray) -> np.ndarray:
    """ctx[i] = mean of U[1..i-1] (unit rows); rows 0 and 1 are NaN (no context)."""
    n, d = U.shape
    out = np.full((n, d), np.nan)
    cs = np.cumsum(U[1:], axis=0)                 # cs[k] = sum U[1..k+1]
    for i in range(2, n):
        out[i] = cs[i - 2] / (i - 1)
    return out


def pair_cos(W: np.ndarray, C: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    a, b = W[i] - W[j], C[i] - C[j]
    return (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-300)


def baseline_partner(ids: List[int], i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """For each pair, the k >= 2 nearest to j with ids[k] != ids[i] (ties: the smaller k)."""
    ids = np.asarray(ids)
    out = np.empty(len(i), int)
    pos = np.arange(len(ids))
    for n, (a, b) in enumerate(zip(i, j)):
        ok = (ids != ids[a]) & (pos >= 2)
        cand = pos[ok]
        out[n] = cand[np.argmin(np.abs(cand - b))]
    return out


def strat_boot_median(groups: List[np.ndarray], rng, n: int = N_BOOT) -> Tuple[float, float, float]:
    allv = np.concatenate(groups)
    meds = np.empty(n)
    for b in range(n):
        meds[b] = np.median(np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups]))
    return float(np.median(allv)), float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975))


def label(lo: float, hi: float) -> str:
    if hi < 0:
        return "away from own context"
    if lo > 0:
        return "into own context"
    return "not separated"


def reading(labels: Dict[Tuple[int, int], str]) -> dict:
    """labels[(seed, step)] -> the design's reading."""
    away = sum(all(labels[(s, t)] == "away from own context" for t in (512, 1000)) for s in SEEDS)
    into = sum(all(labels[(s, t)] == "into own context" for t in (512, 1000)) for s in SEEDS)
    r = "H1's sign" if away >= 2 else ("mixing's sign" if into >= 2 else "mixed")
    flips = r == "H1's sign" and sum(labels[(s, 143000)] != "away from own context" for s in SEEDS) >= 2
    return {"reading": r, "flips_with_the_turn": bool(flips), "seeds_away_512_1000": away, "seeds_into_512_1000": into}


# ---------------------------------------------------------------- the pass (GPU)


def rec_path(out: Path, seed: int, step: int, prompt: str) -> Path:
    return out / f"seed{seed}" / f"step{step}_{prompt}.json"


def one_pass(model, tok, prompt: str, device) -> dict:
    import torch
    from core.config import PROMPTS
    from trackA_force.a5_seeds import MAX_TOKENS
    from trackC_writeup import c5_m1u as m1u
    enc = tok(PROMPTS[prompt], return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
    ids = enc["input_ids"][0].tolist()
    iu, ju, _ = m1u.same_pairs(ids)
    keep = iu >= 2
    iu, ju = iu[keep], ju[keep]
    A, Mo = {}, {}
    hooks = []
    for l in LAYERS:
        layer = model.gpt_neox.layers[l]
        def ha(mod, inp, out, l=l):
            A[l] = (out[0] if isinstance(out, tuple) else out)[0].detach().double().cpu().numpy()
        def hm(mod, inp, out, l=l):
            o = out[0] if isinstance(out, tuple) else out
            Mo[l] = (o[0] if o.dim() == 3 else o).detach().double().cpu().numpy()
        hooks += [layer.attention.register_forward_hook(ha), layer.mlp.register_forward_hook(hm)]
    try:
        with torch.no_grad():
            o = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True)
    finally:
        for h in hooks:
            h.remove()
    hs = {l: o.hidden_states[l][0].double().cpu().numpy() for l in list(LAYERS) + [max(LAYERS) + 1, CUM_AT]}
    k2 = max(float(np.abs((hs[l + 1] - hs[l]) - (A[l] + Mo[l])).max() / np.abs(hs[l + 1]).max()) for l in LAYERS)
    kb = baseline_partner(ids, iu, ju)
    rec = {"prompt": prompt, "n": len(ids), "ids_sha256": ids_sha(ids), "i": iu.tolist(), "j": ju.tolist(),
           "k": kb.tolist(), "k2_rel": k2,
           "c_attn": [], "c_mlp": [], "c_base": []}
    for l in LAYERS:
        U = hs[l] / np.linalg.norm(hs[l], axis=1, keepdims=True)
        C = prefix_ctx(U)
        rec["c_attn"].append(pair_cos(A[l], C, iu, ju).tolist())
        rec["c_mlp"].append(pair_cos(Mo[l], C, iu, ju).tolist())
        rec["c_base"].append(pair_cos(A[l], C, iu, kb).tolist())
    U7 = hs[CUM_AT] / np.linalg.norm(hs[CUM_AT], axis=1, keepdims=True)
    rec["c_cum"] = pair_cos(U7, prefix_ctx(U7), iu, ju).tolist()
    return rec


def check_populated(rec: dict) -> None:
    c = np.asarray(rec["c_attn"], float)
    if c.shape != (len(LAYERS), len(rec["i"])) or not np.all(np.isfinite(c)) or np.abs(c).max() > 1 + 1e-9:
        raise Refused(f"{rec.get('prompt')}: c_attn {c.shape}")
    if rec["k2_rel"] > K2_TOL:
        raise Refused(f"{rec.get('prompt')}: K2 {rec['k2_rel']:.2e}")


def run_pass(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from transformers import AutoTokenizer, GPTNeoXForCausalLM
    from core.models import from_pretrained_eager
    from trackA_force.a1a import V1
    from trackA_force.a5_seeds import TOKENIZER, repo_for
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise SystemExit("refusing: no CUDA device")
    device = torch.device("cuda")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    # a resume under other code would leave mixed cells the reader refuses (CodeRabbit on #485): refuse before writing
    old = {json.loads(f.read_text()).get("code") for f in out.glob("seed*/step*.json")}
    if old - {code_sha()}:
        raise Refused(f"{out} holds records from code {sorted(c for c in old if c)}; this is {code_sha()}: use a fresh --out")
    write_record(out / "plan.json", {"design": "trackC_writeup/design-X19.md \"X19b\"", "code": code_sha(), "seeds": list(a.seeds),
                 "steps": list(a.steps), "layers": list(LAYERS), "prompts": list(V1), "dtype": "float32 model, float64 statistics",
                 "tf32": False, "hf_home": os.environ.get("HF_HOME", "")}, require=["steps"])
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    for seed in a.seeds:
        (out / f"seed{seed}").mkdir(exist_ok=True)
        for step in a.steps:
            done = [json.loads(rec_path(out, seed, step, p).read_text()) for p in V1 if rec_path(out, seed, step, p).exists()]
            if done:
                check_text(done)                          # a resume reuses only records on the current text (round 2)
            todo = [p for p in V1 if not rec_path(out, seed, step, p).exists()]
            if not todo:
                continue
            t0 = time.time()
            model = from_pretrained_eager(GPTNeoXForCausalLM, repo_for(seed), revision=f"step{step}",
                                          torch_dtype=torch.float32).to(device).eval()
            if not model.config.use_parallel_residual:
                raise Refused("parallel residual expected")
            for p in todo:
                rec = one_pass(model, tok, p, device)
                rec.update({"seed": seed, "step": step, "code": code_sha()})
                check_populated(rec)
                write_record(rec_path(out, seed, step, p), rec, require=(("c_attn",),), indent=None)
            del model
            torch.cuda.empty_cache()
            print(json.dumps({"seed": seed, "step": step, "s": round(time.time() - t0, 1)}), flush=True)
    return 0


# ---------------------------------------------------------------- reading


def load_cell(out: Path, seed: int, step: int) -> List[dict]:
    from trackA_force.a1a import V1
    recs = []
    for p in V1:
        f = rec_path(out, seed, step, p)
        if not f.exists():
            raise Refused(f"no record {f}")
        recs.append(json.loads(f.read_text()))
    if len({r["code"] for r in recs}) != 1:
        raise Refused(f"{seed} {step}: records from more than one code")
    bad = [r.get("prompt") for r in recs if not (np.isfinite(r.get("k2_rel", np.nan)) and r["k2_rel"] <= K2_TOL)]
    if bad:                                    # K2 held for every record read, not only as written (CodeRabbit on #485)
        raise Refused(f"{seed} {step}: K2 not within {K2_TOL} on {bad}")
    if sum(len(r["i"]) for r in recs) < MIN_PAIRS:
        raise Refused(f"{seed} {step}: fewer than {MIN_PAIRS} pairs")
    check_text(recs)
    return recs


def ids_sha(ids) -> str:
    """The token ids a record was computed on (CodeRabbit on #486, round 2: equal pair lists do not show an equal
    context; [10, 11, 12, 12] and [10, 99, 12, 12] share their one pair)."""
    return hashlib.sha256(json.dumps([int(x) for x in ids]).encode()).hexdigest()[:16]


def check_text(recs: List[dict]) -> None:
    """Each record's pairs are the same-id pairs of its prompt's *current* text (CodeRabbit on #486: a prompt edited
    under the same key would otherwise mix records). Tokenizes; the records carry `n`, `i`, `j`."""
    from transformers import AutoTokenizer
    from core.config import PROMPTS
    from trackA_force.a5_seeds import MAX_TOKENS, TOKENIZER
    from trackC_writeup import c5_m1u as m1u
    tok = check_text.__dict__.setdefault("tok", None) or AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    check_text.tok = tok
    for r in recs:
        ids = tok(PROMPTS[r["prompt"]], truncation=True, max_length=MAX_TOKENS)["input_ids"]
        iu, ju, _ = m1u.same_pairs(ids)
        k = iu >= 2
        if len(ids) != r["n"] or iu[k].tolist() != r["i"] or ju[k].tolist() != r["j"]:
            raise Refused(f"{r['prompt']}: the record's pairs are not its prompt's current same-id pairs")
        if r.get("ids_sha256") != ids_sha(ids):
            raise Refused(f"{r['prompt']}: the record was not computed on its prompt's current token ids")


def cell_sha(out: Path, seed: int, step: int) -> str:
    from trackA_force.a1a import V1
    h = hashlib.sha256()
    for p in V1:
        h.update(rec_path(out, seed, step, p).read_bytes())
    return h.hexdigest()[:12]


def groups_of(recs: List[dict], key: str = "c_attn", layer: int = None) -> List[np.ndarray]:
    out = []
    for r in recs:
        c = np.asarray(r[key], float)
        if c.ndim == 1:
            out.append(c)
        else:
            out.append(c.mean(0) if layer is None else c[LAYERS.index(layer)])
    return out


def gate(a) -> int:
    out = Path(a.out)
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from transformers import AutoTokenizer, GPTNeoXForCausalLM
    from core.models import from_pretrained_eager
    from core.config import PROMPTS
    from trackA_force.a1a import V1
    from trackA_force.a5_seeds import MAX_TOKENS, TOKENIZER, repo_for
    from trackC_writeup import c5_m1u as m1u
    rng = np.random.default_rng(SEED)
    recs = load_cell(out, 0, 1000)
    # pairs as c5_m1u's (restricted to i >= 2)
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    pairs_ok = True
    for r in recs:
        ids = tok(PROMPTS[r["prompt"]], truncation=True, max_length=MAX_TOKENS)["input_ids"]
        iu, ju, _ = m1u.same_pairs(ids)
        k = iu >= 2
        pairs_ok &= (iu[k].tolist() == r["i"] and ju[k].tolist() == r["j"])
    # planted effect and null need the writes: one CPU pass of seed 0, step 1000, on the 7 prompts
    model = from_pretrained_eager(GPTNeoXForCausalLM, repo_for(0), revision="step1000", torch_dtype=torch.float32).eval()
    pe, pn = [], [[] for _ in range(N_NULL)]
    for p in V1:
        enc = tok(PROMPTS[p], return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
        ids = enc["input_ids"][0].tolist()
        iu, ju, _ = m1u.same_pairs(ids)
        k = iu >= 2
        iu, ju = iu[k], ju[k]
        with torch.no_grad():
            o = model(**enc, output_hidden_states=True)
        cpl, cnl = [], [[] for _ in range(N_NULL)]
        for l in LAYERS:
            h = o.hidden_states[l][0].double().numpy()
            U = h / np.linalg.norm(h, axis=1, keepdims=True)
            C = prefix_ctx(U)
            Cz = np.nan_to_num(C)
            cpl.append(pair_cos(-Cz, C, iu, ju))
            dC = C[iu] - C[ju]
            for z in range(N_NULL):
                R = rng.standard_normal(dC.shape)
                cnl[z].append((R * dC).sum(1) / (np.linalg.norm(R, axis=1) * np.linalg.norm(dC, axis=1)))
        pe.append(np.mean(cpl, 0))
        for z in range(N_NULL):
            pn[z].append(np.mean(cnl[z], 0))
    m, lo, hi = strat_boot_median(pe, rng, 1000)
    res = {"code": code_sha(), "pairs_equal_m1u": bool(pairs_ok), "records_sha256": cell_sha(out, 0, 1000),
           "planted": {"median": m, "ci": [lo, hi], "label": label(lo, hi)}}
    nl = [label(*strat_boot_median(g, rng, 1000)[1:]) for g in pn]
    res["null_not_separated"] = int(sum(x == "not separated" for x in nl))
    res["pass"] = bool(pairs_ok and res["planted"]["label"] == "away from own context" and res["null_not_separated"] >= 8)
    write_record(out / "gate.json", res, require=(("null_not_separated",),))
    print(json.dumps(res, indent=1))
    return 0 if res["pass"] else 2


def read(a) -> int:
    out = Path(a.out)
    g = json.loads((out / "gate.json").read_text()) if (out / "gate.json").exists() else None
    if not g or not g.get("pass") or g.get("code") != code_sha():
        raise Refused("no passed gate from this code: run `gate` first")
    if g.get("records_sha256") != cell_sha(out, 0, 1000):        # the records the gate checked (CodeRabbit on #486)
        raise Refused("seed 0 step 1000's records are not the ones the gate checked: run `gate` again")
    rng = np.random.default_rng(SEED + 1)
    cells, labels = {}, {}
    for s in SEEDS:
        for t in STEPS:
            recs = load_cell(out, s, t)
            m, lo, hi = strat_boot_median(groups_of(recs), rng)
            lab = label(lo, hi)
            labels[(s, t)] = lab
            c = {"median": m, "ci": [lo, hi], "label": lab, "n_pairs": int(sum(len(r["i"]) for r in recs)), "producer": recs[0]["code"],
                 "k2_max": max(r["k2_rel"] for r in recs)}
            c["per_layer"] = {l: float(np.median(np.concatenate(groups_of(recs, "c_attn", l)))) for l in LAYERS}
            c["per_prompt_negative"] = int(sum(np.median(x) < 0 for x in groups_of(recs)))
            c["mlp"] = float(np.median(np.concatenate(groups_of(recs, "c_mlp"))))
            c["base_diff_id"] = float(np.median(np.concatenate(groups_of(recs, "c_base"))))
            c["cumulative_at_7"] = float(np.median(np.concatenate([np.asarray(r["c_cum"]) for r in recs])))
            cells[f"seed{s}_step{t}"] = c
    producers = {c["producer"] for c in cells.values()}
    if len(producers) != 1:
        raise Refused(f"cells from more than one producer: {producers}")
    res = {"code": code_sha(), "producer": producers.pop(), "gate": "pass", "cells": cells, **reading(labels)}
    write_record(out / "reading.json", res, require=(("cells",),))
    print(json.dumps(res, indent=1))
    return 0


def type_boot_median(groups: List[np.ndarray], types: List[np.ndarray], rng, n: int = 2000) -> Tuple[float, float, float]:
    """The median of the pooled values, with an interval that resamples token types (not pairs) inside each prompt:
    every pair of a type shares that type's positions (`/challenge-pr` on #485, finding 3)."""
    allv = np.concatenate(groups)
    idx = []
    for g, t in zip(groups, types):
        idx.append([np.nonzero(t == x)[0] for x in np.unique(t)])
    meds = np.empty(n)
    for b in range(n):
        parts = []
        for g, members in zip(groups, idx):
            pick = rng.integers(0, len(members), len(members))
            parts.append(g[np.concatenate([members[k] for k in pick])])
        meds[b] = np.median(np.concatenate(parts))
    return float(np.median(allv)), float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975))


def beside_clustered(a) -> int:
    """Post hoc, beside the frozen read: each cell's interval with token types as the resampled unit."""
    from transformers import AutoTokenizer
    from core.config import PROMPTS
    from trackA_force.a1a import V1
    from trackA_force.a5_seeds import MAX_TOKENS, TOKENIZER
    out = Path(a.out)
    os.environ["HF_HUB_OFFLINE"] = "1"
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    rng = np.random.default_rng(SEED + 2)
    cells, labels = {}, {}
    for s in SEEDS:
        for t in STEPS:
            recs = load_cell(out, s, t)
            types = []
            for r in recs:
                ids = np.asarray(tok(PROMPTS[r["prompt"]], truncation=True, max_length=MAX_TOKENS)["input_ids"])
                if len(ids) != r["n"]:
                    raise Refused(f"{r['prompt']}: {len(ids)} tokens, record {r['n']}")
                types.append(ids[np.asarray(r["i"])])
            m, lo, hi = type_boot_median(groups_of(recs), types, rng)
            labels[(s, t)] = label(lo, hi)
            h = hashlib.sha256()
            for p in V1:
                h.update(rec_path(out, s, t, p).read_bytes())
            cells[f"seed{s}_step{t}"] = {"median": m, "ci_types": [lo, hi], "label": labels[(s, t)],
                                         "n_types": int(sum(len(np.unique(x)) for x in types)),
                                         "producer": recs[0]["code"], "records_sha256": h.hexdigest()[:12]}
    producers = {c["producer"] for c in cells.values()}
    if len(producers) != 1:
        raise Refused(f"cells from more than one producer: {producers}")
    # the inputs named, as `read` names its producer (CodeRabbit on #485)
    res = {"code": code_sha(), "producer": producers.pop(), "tokenizer": list(TOKENIZER),
           "post_hoc": "challenge-pr #485 finding 3", "cells": cells, **reading(labels)}
    write_record(out / "beside_clustered.json", res, require=(("cells",),))
    print(json.dumps(res, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("pass", "gate", "read", "beside"))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--steps", nargs="+", type=int, default=list(STEPS))
    a = ap.parse_args(argv)
    return {"pass": run_pass, "gate": gate, "read": read, "beside": beside_clustered}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
