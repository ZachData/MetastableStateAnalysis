"""
trackC_writeup/c8_stats.py — C8 U4: (v) the corpus-statistics read and (iii)'s beside rows
(`design-C8.md` "U4"; the rule is `c8_stats_rules`, pushed before any output).

1. ``tables`` — C4's iterations 0 .. TABLE_ITERS − 1: unigram over targets, bigram rows (CSR) over
   (x_t, x_{t+1}) pairs within a row; saved as ``tables.npz`` with its sha256 in ``tables.json``.
2. ``measure --arm A`` — per saved state: KU, KB, the in-context repeat / other losses, er_mid
   (`c4_beside`), into ``stats_<A>.json`` (resumable, refused across a code change).
3. ``updates --arm A`` — (iii) beside: each block's relative update ‖θ_s − θ_prev‖ / ‖θ_prev‖ between
   consecutive saved states (embed, layers 0-5, final LN, unembed), CPU.
4. ``read`` — rule (v) at each gated τ on U1's windows; the controls beside.

    HF_HOME=<HDD_1TB>/mets_data/hf python -m trackC_writeup.c8_stats measure --arm Fh --out <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from trackA_force.a1a import REPO, V1
from trackC_writeup import c4_train as ct
from trackC_writeup import c4pdf_rules as rl
from trackC_writeup import c4pdf_train as pt
from trackC_writeup import c8_stats_rules as sr

ARMS = sr.TRANSIENT_ARMS + sr.CONTROL_ARMS
U1_REF = Path("trackC/c8/2026-11-27-u1/reference.json")   # under DATA
CHUNK = 512                                                # predictions per KL chunk


class C8StatsRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8_stats.py").read_bytes()).hexdigest()[:12]


def states_of(arm: str) -> List[int]:
    if arm == "F1":
        return [s for s in rl.GRID_D if s <= 128]
    if arm in ("Fh", "Ft"):
        return list(rl.GRID_D)
    if arm in ("BP", "BO"):
        return [rl.BRANCH_FROM + k for k in rl.OFFSETS]
    if arm == "BK":
        return [rl.BRANCH_FROM + k for k in rl.OFFSETS if k <= 128]
    if arm == "A0":
        return [s for s in ct.GRID if s <= 1000]
    raise C8StatsRefused(f"arm {arm}")


def ckpt(arm: str, s: int) -> Path:
    return ct.ckpt_dir(ct.ROOT if arm == "A0" else pt.ROOT, arm, s)


# ---------------------------------------------------------------- 1. tables

def build_tables(rows: np.ndarray, V: int) -> dict:
    """``rows`` (n, ROW) uint16 → unigram over rows[:, 1:], bigram CSR over (rows[:, t], rows[:, t+1])."""
    uni = np.bincount(rows[:, 1:].reshape(-1).astype(np.int64), minlength=V).astype(np.float64)
    keys = []
    for i in range(0, rows.shape[0], 4096):
        r = rows[i:i + 4096].astype(np.int64)
        k = (r[:, :-1] * V + r[:, 1:]).reshape(-1)
        u, c = np.unique(k, return_counts=True)
        keys.append((u, c))
    u = np.concatenate([k[0] for k in keys])
    c = np.concatenate([k[1] for k in keys])
    order = np.argsort(u, kind="stable")
    u, c = u[order], c[order]
    first = np.r_[True, u[1:] != u[:-1]]
    idx = np.cumsum(first) - 1
    uk = u[first]
    ck = np.bincount(idx, weights=c).astype(np.float64)
    x, y = uk // V, uk % V
    indptr = np.zeros(V + 1, np.int64)
    np.add.at(indptr, x + 1, 1)
    indptr = np.cumsum(indptr)
    tot = np.bincount(x, weights=ck, minlength=V)
    prob = ck / tot[x]
    negent = np.bincount(x, weights=prob * np.log(prob), minlength=V)    # Σ b log b per row
    return {"unigram": uni / uni.sum(), "indptr": indptr, "cols": y.astype(np.int32),
            "probs": prob.astype(np.float32), "negent": negent, "row_count": tot}


def tables(a) -> int:
    out = Path(a.out)
    rows = ct.open_rows(ct.ROOT)
    r = np.asarray(rows[:sr.TABLE_ITERS * ct.BATCH])
    t = build_tables(r, a.vocab)
    p = out / "tables.npz"
    np.savez(p, **t)
    rec = {"code": code_sha(), "rules": sr.code_sha(), "rows": [0, sr.TABLE_ITERS * ct.BATCH], "vocab": a.vocab,
           "nnz": int(len(t["cols"])), "sha256": ct.sha256_file(p)}
    ct._jdump(out / "tables.json", rec)
    print(json.dumps(rec))
    return 0


def load_tables(out: Path) -> dict:
    rec = json.loads((out / "tables.json").read_text())
    p = out / "tables.npz"
    if ct.sha256_file(p) != rec["sha256"]:
        raise C8StatsRefused(f"{p}: sha256 differs from tables.json")
    z = np.load(p)
    return {k: z[k] for k in z.files} | {"sha256": rec["sha256"]}


# ---------------------------------------------------------------- 2. measure

def kl_bigram_rows(logp, x: np.ndarray, T: dict, torch, device):
    """Σ_y b(y|x_i) (log b − log p_i(y)) per prediction i, over b's support; NaN where x_i has no row."""
    indptr = T["indptr"]
    lo, hi = indptr[x], indptr[x + 1]
    n = hi - lo
    ok = n > 0
    out = torch.full((len(x),), float("nan"), dtype=torch.float64, device=device)
    if not ok.any():
        return out
    rows_i = np.repeat(np.arange(len(x)), n)
    starts = np.repeat(lo - np.r_[0, np.cumsum(n)[:-1]], n)
    flat = starts + np.arange(int(n.sum()))
    cols = torch.from_numpy(T["cols"][flat].astype(np.int64)).to(device)
    pr = torch.from_numpy(T["probs"][flat].astype(np.float64)).to(device)
    ri = torch.from_numpy(rows_i).to(device)
    cross = torch.zeros(len(x), dtype=torch.float64, device=device)
    cross.index_add_(0, ri, pr * logp[ri, cols].double())
    neg = torch.from_numpy(T["negent"][x]).to(device)
    out[torch.from_numpy(ok).to(device)] = (neg - cross)[torch.from_numpy(ok).to(device)]
    return out


def measure_state(model, x_all, T: dict, torch, device) -> dict:
    import torch.nn.functional as F
    u = torch.from_numpy(T["unigram"]).to(device)
    negu = float(np.sum(T["unigram"][T["unigram"] > 0] * np.log(T["unigram"][T["unigram"] > 0])))
    ku, kb, nb, rep, oth = [], [], 0, [], []
    with torch.no_grad():
        for r in range(x_all.shape[0]):
            row = x_all[r:r + 1]
            logits = model(input_ids=row[:, :-1]).logits.float()[0]
            logp = F.log_softmax(logits, -1)
            y = row[0, 1:]
            xin = row[0, :-1].cpu().numpy()
            for i in range(0, logp.shape[0], CHUNK):
                lp = logp[i:i + CHUNK]
                ku.append((negu - (lp.double() @ u)).cpu())
                b = kl_bigram_rows(lp, xin[i:i + CHUNK], T, torch, device)
                kb.append(b.cpu())
            nll = -logp.gather(1, y[:, None])[:, 0].double().cpu().numpy()
            yn = y.cpu().numpy()
            seen = np.zeros(len(yn), bool)
            pos = {}
            full = row[0].cpu().numpy()
            for t in range(len(yn)):                 # target y_t = full[t+1]; context full[0..t]
                pos.setdefault(full[t], t)
                seen[t] = full[t + 1] in pos
            rep.append(nll[seen])
            oth.append(nll[~seen])
    ku = torch.cat(ku).numpy()
    kb = torch.cat(kb).numpy()
    okb = np.isfinite(kb)
    rep, oth = np.concatenate(rep), np.concatenate(oth)
    return {"KU": float(ku.mean()), "KB": float(kb[okb].mean()), "n": int(len(ku)), "n_kb": int(okb.sum()),
            "loss_repeat": float(rep.mean()), "loss_other": float(oth.mean()), "n_repeat": int(len(rep))}


def measure(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from trackA_force.a5_seeds import TOKENIZER
    from trackC_writeup import c2_aniso as c
    from trackC_writeup import c4_beside as cb
    from trackC_writeup import c4_read as cr
    from transformers import AutoTokenizer
    if a.device == "cpu":                       # float32 eager either way; used while the GPU trains
        import torch
        device = torch.device("cpu")
    else:
        torch, device = c._torch_setup()
    out = Path(a.out)
    T = load_tables(out)
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    rows = ct.open_rows(ct.ROOT)
    x_all = torch.from_numpy(np.asarray(rows[sr.EVAL_ROWS[0]:sr.EVAL_ROWS[1]]).astype(np.int64)).to(device)
    f = out / f"stats_{a.arm}.json"
    res = json.loads(f.read_text()) if f.exists() else {"code": code_sha(), "rules": sr.code_sha(), "arm": a.arm,
                                                         "tables_sha256": T["sha256"], "per_step": {}}
    if res["code"] != code_sha() or res["tables_sha256"] != T["sha256"]:
        raise C8StatsRefused(f"{f}: written by code {res['code']} on tables {res['tables_sha256'][:12]}")
    first = not res["per_step"]
    for s in states_of(a.arm):
        if str(s) in res["per_step"]:
            continue
        mdl = cr.load_local(ckpt(a.arm, s), device)
        rec = measure_state(mdl, x_all, T, torch, device)
        n_states = mdl.config.num_hidden_layers + 1
        rec["er_mid"] = cb.summarise([cb.stats_of(c.states(mdl, tok, p, device)[0]) for p in V1], n_states)["er_mid"]
        if not all(np.isfinite(rec[k]) for k in ("KU", "KB", "er_mid")) or rec["n_kb"] < rec["n"] // 2:
            raise C8StatsRefused(f"{a.arm} step {s}: not populated {rec}")
        res["per_step"][str(s)] = rec
        ct._jdump(f, res)
        if first:
            print(f"first state populated: {a.arm} step {s}, n {rec['n']}, n_kb {rec['n_kb']}", flush=True)
            first = False
        del mdl
        torch.cuda.empty_cache()
    print(json.dumps({"arm": a.arm, "states": len(res["per_step"])}), flush=True)
    return 0


# ---------------------------------------------------------------- 3. updates (beside)

def block_of(k: str) -> str:
    if ".layers." in k:
        return "L" + k.split(".layers.")[1].split(".")[0]
    if "embed_in" in k:
        return "embed"
    if "embed_out" in k:
        return "unembed"
    return "final_ln"


def updates(a) -> int:
    out = Path(a.out)
    st = states_of(a.arm)
    res, prev = {}, pt._sd(ckpt(a.arm, st[0]))
    for s in st[1:]:
        cur = pt._sd(ckpt(a.arm, s))
        num: Dict[str, float] = {}
        den: Dict[str, float] = {}
        for k, v in prev.items():
            b = block_of(k)
            num[b] = num.get(b, 0.0) + float(np.sum((cur[k].astype(np.float64) - v.astype(np.float64)) ** 2))
            den[b] = den.get(b, 0.0) + float(np.sum(v.astype(np.float64) ** 2))
        res[str(s)] = {b: float(np.sqrt(num[b] / den[b])) for b in sorted(num)}
        prev = cur
    ct._jdump(out / f"updates_{a.arm}.json", {"code": code_sha(), "arm": a.arm, "read": "never (beside, (iii))",
                                               "per_step": res})
    print(json.dumps({"arm": a.arm, "states": len(res)}))
    return 0


# ---------------------------------------------------------------- 4. read

def read(a) -> int:
    from trackA_force.a1a import DATA
    out = Path(a.out)
    ref = json.loads((DATA / U1_REF).read_text())["per_tau"]
    S = {}
    for arm in ARMS:
        d = json.loads((out / f"stats_{arm}.json").read_text())
        if d["code"] != code_sha() or len(d["per_step"]) != len(states_of(arm)):
            raise C8StatsRefused(f"stats_{arm}.json: code {d['code']}, {len(d['per_step'])} states")
        S[arm] = {int(k): v for k, v in d["per_step"].items()}
    cells = {}
    for k in ref:
        cells[k] = {}
        for arm in sr.TRANSIENT_ARMS:
            w = tuple(ref[k][arm]["window"])
            st = states_of(arm)
            ser = {m: {s: S[arm][s][m] for s in st} for m in ("KU", "KB", "er_mid")}
            cells[k][arm] = sr.cell(ser["KU"], ser["KB"], ser["er_mid"], st, w, arm)
    res = {"code": code_sha(), "rules": sr.code_sha(), "windows_from": str(DATA / U1_REF),
           "inputs": {arm: hashlib.sha256((out / f"stats_{arm}.json").read_bytes()).hexdigest() for arm in ARMS},
           "cells": cells, "lean": sr.lean(cells),
           "beside_controls": {arm: {"KU_argmin": int(min(S[arm], key=lambda s: S[arm][s]["KU"])),
                                     "er_mid_argmin": int(min(S[arm], key=lambda s: S[arm][s]["er_mid"]))}
                               for arm in sr.CONTROL_ARMS}}
    ct._jdump(out / "reading_v.json", res)
    print(json.dumps({"lean": res["lean"], **{k: {a_: c["label"] for a_, c in d.items()} for k, d in cells.items()}}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="c8_stats")
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("tables")
    q.add_argument("--out", required=True)
    q.add_argument("--vocab", type=int, default=50304)
    for name in ("measure", "updates"):
        q = sub.add_parser(name)
        q.add_argument("--out", required=True)
        q.add_argument("--arm", required=True, choices=ARMS)
        if name == "measure":
            q.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    q = sub.add_parser("read")
    q.add_argument("--out", required=True)
    a = p.parse_args(argv)
    return {"tables": tables, "measure": measure, "updates": updates, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
