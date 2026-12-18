"""
prompt_library/l2p.py — Library L′ (a): T5 U2's trajectories on the library with prefix statistics
kept, length against text (`prompt_library/design-L.md` "L′ (a)", frozen before any output; queue
row X11; `/challenge-pr` on #322, finding 2).

The same six trajectories, 180 checkpoints and 1024 `val` items as `l2.py`, one item per forward pass
(float32, eager, TF32 off). Both families are causal, so ρ over the first n tokens of a pass equals
ρ of the n-token text read alone (gate K2). Per item and state this keeps ρ and ρ⁻⁰ at every n of the
prefix set (the item's full length, the 7 v1 prompts' lengths under the trajectory's tokenizer, a grid)
and, for NeoX-tokenised models, at the item's span length: the NeoX tokens that end inside the text
Dodecahedron's 512 tokens cover. Prefix statistics come from cumulative sums of the unit rows.

Q1 (length or text): the share of the gap s7 − sL (the 7 against the library, at the step of the
largest gap) that reading each library item at the 7's lengths removes. Q2 (the families' prefix):
Δ(span) − Δ(full) on each NeoX-tokenised model. Rules and thresholds are placed in the design.
Tier 1, description.
    METS_DATA=<main>/data python -m prompt_library.l2p known --out <dir>
    METS_DATA=<main>/data python -m prompt_library.l2p run --out <dir> [--trajs ...] [--steps ...]
    METS_DATA=<main>/data python -m prompt_library.l2p read --out <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from core import library
from prompt_library import l2
from trackA_force.a1a import DATA, REPO, V1
from trackT_timaeus import t5c

SPLIT = "val"
K = 1024
MAX_TOKENS = 512
GRID = (32, 64, 128, 192, 256, 320, 384, 448)          # design-L.md "L′ (a)": the grid of prefix lengths
KEYS = ("rho", "rho_no0")
L2_DIR = "library/u2/2026-11-07"                       # l2.py's records (K1)
KNOWN_TOL = l2.KNOWN_TOL                               # 1e-6, l2.py's bar (K1)
CAUSAL_TOL = 1e-4                                      # placed (design K2): 200 times below the 0.02 the labels turn on
CAUSAL_NS = (64, 242)
GAP_MIN = 0.03                                         # placed (design Q1): below the 0.024 step jitter
SHARE_LENGTH = 0.67                                    # placed (design Q1): thirds
SHARE_TEXT = 0.33                                      # placed (design Q1): thirds
LEN_BAR = 0.02                                         # placed (design Q2): about the step jitter
PLANT_SHARES = (0.0, 0.5, 1.0)                         # K4
PLANT_DRAWS = 200
PLANT_MIN = 0.90
SPAN_MIN = 10
KNOWN_LIB_ITEMS = 8
NEOX = "neox"


class L2pRefused(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for f in ("prompt_library/l2p.py", "prompt_library/l2.py", "core/library.py", "trackT_timaeus/t5c.py",
              "trackT_timaeus/t5.py", "trackT_timaeus/t2.py", "trackC_writeup/c2_aniso.py"):
        h.update((REPO / f).read_bytes())
    h.update(prompts_hash().encode())                   # the 7 v1 texts the mix of lengths comes from
    return h.hexdigest()[:12]


def prompts_hash() -> str:
    """T5 U2's hash of the 7 v1 prompt texts (`t5.prompts_hash`); a run refuses unless it is T5 U2's own."""
    h = t5c.t5.prompts_hash()
    if h != t5c.t5.PROMPTS_HASH:
        raise L2pRefused(f"prompts_hash {h} != {t5c.t5.PROMPTS_HASH}: the seven texts changed")
    return h


# ---------------------------------------------------------------- prefix statistics (pure numpy)

def prefix_rho_np(X: np.ndarray, ns: Sequence[int]) -> tuple:
    """ρ and ρ⁻⁰ of the first n rows of ``X`` (N, d), for each n in ``ns`` (3 ≤ n ≤ N), from cumulative
    sums of the unit rows: ρ = (|Σ u|² − n) / (n (n − 1)); ρ⁻⁰ the same on rows 1 … n − 1."""
    X = np.asarray(X, np.float64)
    ns = np.asarray(ns, np.int64)
    if ns.size and (ns.min() < 3 or ns.max() > X.shape[0]):
        raise L2pRefused(f"prefix lengths {ns.min()}..{ns.max()} outside 3..{X.shape[0]}")
    nrm = np.linalg.norm(X, axis=1)
    if nrm.min() < l2.MIN_NORM:
        raise L2pRefused(f"a row of norm {nrm.min():.3g}: no direction")
    U = X / nrm[:, None]

    def mc(V, ms):
        S = np.cumsum(V, 0)
        q = (S * S).sum(1)
        ms = ms.astype(np.float64)
        return (q[ms.astype(np.int64) - 1] - ms) / (ms * (ms - 1.0))
    return mc(U, ns), mc(U[1:], ns - 1)


def item_ns(prefix_set: Sequence[int], n_item: int, n_span: Optional[int]) -> List[int]:
    """The prefix lengths one item is read at: each of the set capped at the item's own length, then the span."""
    ns = [min(int(n), int(n_item)) for n in prefix_set]
    return ns + ([int(n_span)] if n_span is not None else [])


def prefix_set_of(seven: Sequence[int]) -> List[int]:
    """Sorted unique prefix lengths: the grid, the 7's lengths (capped at 512) and 512 (= the item's full length)."""
    return sorted({*GRID, MAX_TOKENS, *(min(int(n), MAX_TOKENS) for n in seven)})


def span_sha(n_c: Sequence[int]) -> str:
    return hashlib.sha256(json.dumps([int(n) for n in n_c]).encode()).hexdigest()[:12]


def span_of(neox_ends: Sequence[int], cut: int) -> int:
    """The number of NeoX tokens whose end offset is ≤ ``cut`` (the end of Dodecahedron's 512th token)."""
    return int(sum(1 for e in neox_ends if e <= cut))


# ---------------------------------------------------------------- the reading's arithmetic (pure numpy)

def mid_of(A: np.ndarray) -> float:
    """ρ_mid of one step's (items, states): the median over the middle states of the item mean."""
    return float(np.median(np.asarray(A, np.float64).mean(0)[1:-1]))


def boot_counts(n: int, rng: np.random.Generator, n_boot: int = t5c.N_BOOT) -> np.ndarray:
    return l2.counts_of(rng.integers(0, n, (n_boot, n)), n) / n


def boot_delta(A: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Δ = first − min over steps of ρ_mid, for each resample of ``C`` (n_boot, items); ``A`` (steps, items, states)."""
    M = np.einsum("bn,tns->tbs", C, np.asarray(A, np.float64), optimize=True)
    B = np.median(M[..., 1:-1], -1)
    return B[0] - B.min(0)


def share_of(F: np.ndarray, M: np.ndarray, s7: float, C: np.ndarray) -> dict:
    """Q1 at one step. ``F``, ``M`` (items, states): the library at full length and at the 7's lengths;
    ``s7`` the 7's ρ_mid at that step; ``C`` the resample counts. G = s7 − sL, share = (sM − sL)/G."""
    sL, sM = mid_of(F), mid_of(M)
    G = s7 - sL
    if G < GAP_MIN:
        return {"G": G, "sL": sL, "sM": sM, "share": None, "label": "no gap to explain"}
    share = (sM - sL) / G
    bF = np.median(np.einsum("bn,ns->bs", C, np.asarray(F, np.float64))[:, 1:-1], -1)
    bM = np.median(np.einsum("bn,ns->bs", C, np.asarray(M, np.float64))[:, 1:-1], -1)
    sh = (bM - bF) / G                                        # the interval is conditional on the point G and t*
    p5, p95 = (float(x) for x in np.percentile(sh, [5, 95]))
    Gb = s7 - bF                                              # beside: the ratio bootstrap, G retaken in each resample
    ok = Gb >= GAP_MIN
    ratio = None
    if ok.sum() >= 0.9 * ok.size:
        r5, r95 = (float(x) for x in np.percentile((bM - bF)[ok] / Gb[ok], [5, 95]))
        ratio = {"p5": r5, "p95": r95, "kept": float(ok.mean()), "label": share_label(r5, r95)}
    return {"G": G, "sL": sL, "sM": sM, "share": float(share), "p5": p5, "p95": p95,
            "label": share_label(p5, p95), "ratio_bootstrap_beside": ratio}


def share_label(p5: float, p95: float) -> str:
    if p5 > SHARE_LENGTH:
        return "length"
    if p95 < SHARE_TEXT:
        return "text"
    if p5 >= SHARE_TEXT and p95 <= SHARE_LENGTH:
        return "both"
    return "not told apart"


def length_label(p5: float, p95: float) -> str:
    if p5 > LEN_BAR or p95 < -LEN_BAR:
        return "length matters"
    if p5 >= -LEN_BAR and p95 <= LEN_BAR:
        return "length does not matter"
    return "not told apart"


def planted_share(true_share: float, G: float, s: float, s_d: float, rng: np.random.Generator,
                  C: np.ndarray, n_items: int, mu: float = 0.35) -> str:
    """K4: one synthetic draw at one step, through `share_of`. Items' full-length ρ ~ N(μ, s²) in one middle
    state; the matched reading adds the planted part of the gap and noise s_d; the 7's value is the
    realised library mean plus G."""
    F = np.zeros((n_items, 3))
    F[:, 1] = mu + rng.normal(0.0, s, n_items)
    M = np.zeros((n_items, 3))
    M[:, 1] = F[:, 1] + true_share * G + rng.normal(0.0, s_d, n_items)
    return share_of(F, M, mid_of(F) + G, C)["label"]


def planted_gate(G: float, s: float, s_d: float, C: np.ndarray, n_items: int, seed: int) -> dict:
    want = {0.0: "text", 0.5: "both", 1.0: "length"}
    rng = np.random.default_rng(seed)
    out = {}
    for sh in PLANT_SHARES:
        labels = [planted_share(sh, G, s, s_d, rng, C, n_items) for _ in range(PLANT_DRAWS)]
        out[str(sh)] = {"want": want[sh], "rate": labels.count(want[sh]) / PLANT_DRAWS,
                        "labels": {k: labels.count(k) for k in sorted(set(labels))}}
    out["pass"] = all(v["rate"] >= PLANT_MIN for v in out.values())
    return out


# ---------------------------------------------------------------- reading a model

def prefix_stats_torch(hs, ns) -> Dict[str, np.ndarray]:
    """`prefix_rho_np` for a model's hidden states ``hs`` (S, N, d), on their device in float64, every state at once."""
    import torch
    X = hs.to(torch.float64)
    nrm = torch.linalg.vector_norm(X, dim=2)
    if float(nrm.min()) < l2.MIN_NORM:
        raise L2pRefused(f"a row of norm {float(nrm.min()):.3g}: no direction")
    U = X / nrm[..., None]
    n = torch.as_tensor(ns, dtype=torch.int64, device=X.device)
    if int(n.min()) < 3 or int(n.max()) > X.shape[1]:
        raise L2pRefused(f"prefix lengths {int(n.min())}..{int(n.max())} outside 3..{X.shape[1]}")

    def mc(V, ms):
        S = torch.cumsum(V, 1)
        q = (S * S).sum(2)
        m = ms.to(torch.float64)
        return ((q[:, ms - 1] - m) / (m * (m - 1.0))).cpu().numpy()
    return {"rho": mc(U, n), "rho_no0": mc(U[:, 1:], n - 1)}


def read_text(model, tok, text: str, device, prefix_set: Sequence[int], n_span: Optional[int]) -> tuple:
    """One text as `l2.read_text`; per-state ρ and ρ⁻⁰ at the prefix set (+ the span): (stats (S, P), n_tokens)."""
    import torch
    enc = tok(text, return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
    n_item = int(enc["input_ids"].shape[1])
    with torch.no_grad():
        o = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True)
        hs = torch.stack([h[0] for h in o.hidden_states])
        st = prefix_stats_torch(hs, item_ns(prefix_set, n_item, n_span))
    return st, n_item


def read_texts(model, tok, texts: Sequence[str], device, prefix_set: Sequence[int],
               n_span: Optional[Sequence[int]] = None) -> dict:
    per, ntok = [], []
    for i, t in enumerate(texts):
        st, n = read_text(model, tok, t, device, prefix_set, None if n_span is None else n_span[i])
        per.append(st)
        ntok.append(n)
    P = len(prefix_set)
    arr = {k: np.stack([s[k] for s in per]) for k in KEYS}            # (items, states, P [+ 1])
    L = model.config.num_hidden_layers + 1
    if arr["rho"].shape[:2] != (len(texts), L) or not all(np.all(np.isfinite(v)) for v in arr.values()):
        raise L2pRefused(f"record not populated: {arr['rho'].shape}, expected ({len(texts)}, {L}, ·)")
    rec = {k: v[..., :P] for k, v in arr.items()}
    if n_span is not None:
        rec.update({k + "_span": v[..., P] for k, v in arr.items()})
        rec["n_span"] = np.asarray(n_span, np.int64)
    rec["n_tokens"] = np.asarray(ntok, np.int64)
    return rec


def seven_lengths(tok) -> List[int]:
    """The 7 v1 prompts' lengths under ``tok``, capped at 512 (as `c2_aniso.states` reads them)."""
    from core.config import PROMPTS
    return [min(len(tok(PROMPTS[p], add_special_tokens=False)["input_ids"]), MAX_TOKENS) for p in V1]


def spans(texts: Sequence[str], neox_tok, dodeca_tok) -> dict:
    """Per item: the end offset of Dodecahedron's 512th token, and the NeoX tokens ending inside it (K3's inputs)."""
    cut, n_c, last_in, first_out = [], [], [], []
    for t in texts:
        d = dodeca_tok(t, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        if len(d) < MAX_TOKENS:
            raise L2pRefused(f"an item has {len(d)} Dodecahedron tokens, fewer than {MAX_TOKENS}")
        c = int(d[MAX_TOKENS - 1][1])
        ends = [int(e[1]) for e in neox_tok(t, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]]
        n = span_of(ends, c)
        cut.append(c)
        n_c.append(n)
        last_in.append(ends[n - 1] if n else -1)
        first_out.append(ends[n] if n < len(ends) else 10 ** 9)
    return {"cut": cut, "n_c": n_c, "last_in": last_in, "first_out": first_out}


# ---------------------------------------------------------------- commands

def _setup():
    return l2._setup()


def _rec_paths(out: Path, name: str, s: int) -> tuple:
    return out / name / f"step{s}.npz", out / name / f"step{s}.json"


def known(a) -> int:
    """K1, K2, K3 (design-L.md "L′ (a)"). K4 is the reader's (it needs the real records)."""
    import torch
    from core.config import PROMPTS
    torch_, device = _setup()
    roots = a.hf_roots
    u2 = Path(a.u2_dir)
    l2dir = Path(a.l2_dir)
    items = library.load(SPLIT, a.k)
    lib_texts = [it.text for it in items]
    neox = t5c.tokenizer_of(NEOX, roots)
    d32 = t5c.tokenizer_of("32m", roots)
    d67 = t5c.tokenizer_of("67m", roots)
    sp32, sp67 = spans(lib_texts, neox, d32), spans(lib_texts, neox, d67)
    k3 = {"n_c_min": min(sp32["n_c"]), "n_c_max": max(sp32["n_c"]), "n_items": len(lib_texts),
          "range_ok": all(SPAN_MIN <= n <= MAX_TOKENS for n in sp32["n_c"]),
          "inside_ok": all(li <= c for li, c in zip(sp32["last_in"], sp32["cut"])),
          "next_outside_ok": all(fo > c for fo, c in zip(sp32["first_out"], sp32["cut"])),
          "32m_equals_67m": sp32["n_c"] == sp67["n_c"]}
    k3["pass"] = all(v for k, v in k3.items() if k.endswith("_ok") or k == "32m_equals_67m")
    texts7 = [PROMPTS[p] for p in V1]
    k1_7, k1_lib, k2 = {}, {}, {}
    for name, steps in l2.KNOWN.items():
        tk = t5c.TRAJ[name][2]
        tok = t5c.tokenizer_of(tk, roots)
        l2.check_tokenizer(tok, texts7[0])
        seven = seven_lengths(tok)
        pset = prefix_set_of(seven)
        for s in steps:
            m, _ = t5c.load(name, s, roots, device)
            got7 = read_texts(m, tok, texts7, device, pset)
            ref = json.loads((u2 / name / f"step{s}.json").read_text())
            i512 = pset.index(MAX_TOKENS)
            d = max(float(np.max(np.abs(got7["rho"][..., i512] - np.asarray(ref["rho_per_prompt"])))),
                    float(np.max(np.abs(got7["rho_no0"][..., i512] - np.asarray(ref["rho_no0_per_prompt"])))))
            if got7["n_tokens"].tolist() != ref["n_tokens"]:
                d = math.inf
            k1_7[f"{name}@{s}"] = d
            old = np.load(l2dir / name / f"step{s}.npz")
            sub = lib_texts[:KNOWN_LIB_ITEMS]
            span_sub = sp32["n_c"][:KNOWN_LIB_ITEMS] if tk == NEOX else None
            gotl = read_texts(m, tok, sub, device, pset, span_sub)
            d2 = max(float(np.max(np.abs(gotl["rho"][..., i512] - old["rho"][:KNOWN_LIB_ITEMS]))),
                     float(np.max(np.abs(gotl["rho_no0"][..., i512] - old["rho_no0"][:KNOWN_LIB_ITEMS]))))
            if gotl["n_tokens"].tolist() != old["n_tokens"][:KNOWN_LIB_ITEMS].tolist():
                d2 = math.inf
            k1_lib[f"{name}@{s}"] = d2
            # K2: the prefix of the long pass against the same tokens fed alone
            worst = 0.0
            probes = [(t, None) for t in texts7] + [(t, n) for t, n in zip(sub[:3], (span_sub or [None] * 3)[:3])]
            for ti, (t, nsp) in enumerate(probes):
                enc = tok(t, return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
                N = int(enc["input_ids"].shape[1])
                ns = sorted({n for n in (*CAUSAL_NS, nsp) if n is not None and 3 <= n <= N})
                long_ = read_texts(m, tok, [t], device, ns)
                for j, n in enumerate(ns):
                    with torch.no_grad():
                        o = m(input_ids=enc["input_ids"][:, :n].to(device), output_hidden_states=True)
                        alone = [l2.stats_torch(h[0]) for h in o.hidden_states]
                    for key, ak in (("rho", "rho"), ("rho_no0", "rho_no0")):
                        diff = np.abs(long_[key][0, :, j] - np.asarray([x[ak] for x in alone]))
                        worst = max(worst, float(diff.max()))
            k2[f"{name}@{s}"] = worst
            del m
            torch.cuda.empty_cache()
    res = {"code": code_sha(), "k": a.k, "library_hash": library.library_hash(SPLIT, a.k),
           "span_sha": span_sha(sp32["n_c"]), "prompts_hash": prompts_hash(), "K1_7_max_diff": k1_7, "K1_library_max_diff": k1_lib, "K1_tol": KNOWN_TOL,
           "K2_max_diff": k2, "K2_tol": CAUSAL_TOL, "K3": k3,
           "pass": max(k1_7.values()) <= KNOWN_TOL and max(k1_lib.values()) <= KNOWN_TOL
                   and max(k2.values()) <= CAUSAL_TOL and k3["pass"]}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "known.json").write_text(json.dumps(res, indent=1) + "\n")  # json-writer: gate/sidecar file beside an npz record, as l2.py's
    print(json.dumps(res))
    return 0 if res["pass"] else 1


def run(a) -> int:
    torch, device = _setup()
    import transformers
    items = library.load(SPLIT, a.k)
    texts = [it.text for it in items]
    out = Path(a.out)
    roots = a.hf_roots
    neox = t5c.tokenizer_of(NEOX, roots)
    d32 = t5c.tokenizer_of("32m", roots)
    sp = spans(texts, neox, d32)
    meta = {"design": "prompt_library/design-L.md", "unit": "L′ (a)", "code": code_sha(), "split": SPLIT, "k": a.k,
            "library_hash": library.library_hash(SPLIT, a.k), "max_tokens": MAX_TOKENS, "dtype": "float32",
            "stats_dtype": "float64", "tf32": False, "device": torch.cuda.get_device_name(0),
            "torch": torch.__version__, "transformers": transformers.__version__, "hf_roots": list(roots),
            "grid": list(GRID), "span_sha": span_sha(sp["n_c"]), "prompts_hash": prompts_hash()}
    same = ("code", "library_hash", "k", "device", "torch", "transformers", "span_sha", "prompts_hash")
    if (out / "meta.json").exists():
        prev = json.loads((out / "meta.json").read_text())
        diff = {k: (prev.get(k), meta[k]) for k in same if prev.get(k) != meta[k]}
        if diff:
            raise L2pRefused(f"{out}: meta.json differs from this run in {diff}")
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=1) + "\n")  # json-writer: gate/sidecar file beside an npz record, as l2.py's
    tmp.replace(out / "meta.json")
    (out / "span.json").write_text(json.dumps({"n_c": sp["n_c"], "cut": sp["cut"]}) + "\n")  # json-writer: gate/sidecar file beside an npz record, as l2.py's
    t0 = time.time()
    toks = {}
    for name in a.trajs:
        repo, steps, tk = t5c.TRAJ[name]
        if tk not in toks:
            toks[tk] = t5c.tokenizer_of(tk, roots)
            l2.check_tokenizer(toks[tk], texts[0])
        pset = prefix_set_of(seven_lengths(toks[tk]))
        span = sp["n_c"] if tk == NEOX else None
        for s in (a.steps or steps):
            if s not in steps:
                raise L2pRefused(f"{name}: step {s} is not on U2's list")
            p, pj = _rec_paths(out, name, s)
            if p.exists() and pj.exists() and not a.force:
                continue
            m, info = t5c.load(name, s, roots, device)
            t1 = time.time()
            rec = read_texts(m, toks[tk], texts, device, pset, span)
            l2._write_npz(p, rec)
            pj.write_text(json.dumps({"trajectory": name, "model": repo, "step": s, **info, "code": meta["code"],  # json-writer: gate/sidecar file beside an npz record, as l2.py's
                                      "library_hash": meta["library_hash"], "prefix_set": pset,
                                      "seven_lengths": seven_lengths(toks[tk]), "read_s": round(time.time() - t1, 1),
                                      "n_tokens_min": int(rec["n_tokens"].min()), "n_tokens_max": int(rec["n_tokens"].max())},
                                     indent=1) + "\n")
            i512 = pset.index(MAX_TOKENS)
            print(json.dumps({"wrote": f"{name}/step{s}", "rho_mid_full": round(mid_of(rec["rho"][..., i512]), 4),
                              "read_s": round(time.time() - t1, 1), "t": round(time.time() - t0)}), flush=True)
            del m
            torch.cuda.empty_cache()
    print(json.dumps({"done": True, "wall_s": round(time.time() - t0, 1)}))
    return 0


def collect(out: Path, k: int) -> Dict[str, dict]:
    meta = json.loads((out / "meta.json").read_text())
    if meta["library_hash"] != library.library_hash(SPLIT, k) or meta["k"] != k:
        raise L2pRefused(f"{out}: records are on library {meta['library_hash'][:12]} k {meta['k']}, not k {k}")
    recs = {}
    for name, (_, steps, tk) in t5c.TRAJ.items():
        missing = [s for s in steps if not _rec_paths(out, name, s)[0].exists() or not _rec_paths(out, name, s)[1].exists()]
        if missing:
            raise L2pRefused(f"{name}: {len(missing)} of {len(steps)} steps missing, e.g. {missing[:3]}")
        zs = [np.load(_rec_paths(out, name, s)[0]) for s in steps]
        js = [json.loads(_rec_paths(out, name, s)[1].read_text()) for s in steps]
        if {j["code"] for j in js} != {meta["code"]}:
            raise L2pRefused(f"{name}: records from another code version")
        if len({tuple(j["prefix_set"]) for j in js}) != 1:
            raise L2pRefused(f"{name}: the prefix set differs between steps")
        r = {"steps": list(steps), "prefix_set": js[0]["prefix_set"], "seven_lengths": js[0]["seven_lengths"],
             "tokenizer": tk, "n_tokens": np.stack([z["n_tokens"] for z in zs])}
        for key in (*KEYS, *(k2 + "_span" for k2 in KEYS if tk == NEOX)):
            r[key] = np.stack([z[key] for z in zs])
        recs[name] = r
    return recs


def gate(known_path: Path, meta: dict) -> dict:
    """The known answer counts only if it ran on the records' code, k, library, span and seven texts
    (`/challenge-pr` on #482 round 7 and CodeRabbit, round 5: a known answer for a shorter library prefix or other texts is refused)."""
    kn = json.loads(known_path.read_text()) if known_path.exists() else {"pass": False, "missing": str(known_path)}
    bad = {k: (kn.get(k), meta.get(k)) for k in ("code", "k", "library_hash", "span_sha", "prompts_hash") if kn.get(k) != meta.get(k)}
    if bad:
        kn = {**kn, "pass": False, "refused": f"known.json differs from the records in {bad}"}
    return kn


def _label(A: np.ndarray, steps: Sequence[int], C_rng_seed: int = t5c.BOOT_SEED) -> dict:
    sp = l2.count_spread(A, np.random.default_rng(C_rng_seed))
    sp["argmin_step"] = steps[sp["argmin"]]
    return sp


def reading(recs: Dict[str, dict], u2_reading: dict) -> dict:
    res = {}
    n_items = next(iter(recs.values()))["rho"].shape[1]
    C = boot_counts(n_items, np.random.default_rng(t5c.BOOT_SEED))
    deltas = {}
    for name, r in recs.items():
        steps, pset = r["steps"], r["prefix_set"]
        idx = {n: i for i, n in enumerate(pset)}
        seven_idx = [idx[min(n, MAX_TOKENS)] for n in r["seven_lengths"]]
        out_t = {"seven_lengths": r["seven_lengths"], "prefix_set": pset, "no0": {}}
        for key, tag in (("rho", "rho"), ("rho_no0", "rho_no0")):
            P = r[key]                                                       # (steps, items, states, prefixes)
            A_full = P[..., idx[MAX_TOKENS]]
            A_match = P[..., seven_idx].mean(-1)
            u2 = u2_reading[name]["series"]["rho_mid" if key == "rho" else "rho_mid_no0"]
            s7 = np.asarray(u2, np.float64)
            sL, sM = t5c.mid_series(A_full), t5c.mid_series(A_match)
            gap = s7 - sL
            ts = int(np.argmax(gap))
            q1 = share_of(A_full[ts], A_match[ts], float(s7[ts]), C)
            q1["t_star_step"] = steps[ts]
            beside = {"labels": {"full": _label(A_full, steps), "matched_to_the_7": _label(A_match, steps)},
                      "per_n": {str(n): _label(P[..., idx[n]], steps) for n in GRID},
                      "series": {"step": steps, "s7": s7.tolist(), "sL": sL.tolist(), "sM": sM.tolist(),
                                 "gap": gap.tolist(), "gap_matched": (s7 - sM).tolist()}}
            if r["tokenizer"] == NEOX:
                A_sp = r[key + "_span"]
                d_full, d_sp = boot_delta(A_full, C), boot_delta(A_sp, C)
                dd = d_sp - d_full
                pt = _label(A_sp, steps)
                dpt = float(t5c.mid_series(A_sp)[0] - t5c.mid_series(A_sp).min()
                            - (t5c.mid_series(A_full)[0] - t5c.mid_series(A_full).min()))
                p5, p95 = (float(x) for x in np.percentile(dd, [5, 95]))
                q2 = {"delta_span": pt["delta"], "delta_full": beside["labels"]["full"]["delta"], "dd": dpt,
                      "p5": p5, "p95": p95, "label": length_label(p5, p95), "label_span": pt["label"]}
                beside["labels"]["span"] = pt
                deltas[(name, key)] = {"full": beside["labels"]["full"]["delta"], "span": pt["delta"]}
            else:
                q2 = None
                deltas[(name, key)] = {"full": beside["labels"]["full"]["delta"]}
            rec = {"q1": q1, "q2": q2, "beside": beside}
            if key == "rho":
                out_t.update(rec)
            else:
                out_t["no0"] = rec
        res[name] = out_t
    for name in ("dodecahedron-32m", "dodecahedron-67m"):             # beside: how much of the family difference the span removes
        for y in ("pythia-70m", "pythia-160m", "pythia-410m", "gpt-2-small"):
            dD, dy = deltas[(name, "rho")]["full"], deltas[(y, "rho")]
            den = dD - dy["full"]
            res[y].setdefault("family_share_beside", {})[name] = {
                "delta_dodeca": dD, "delta_y_full": dy["full"], "delta_y_span": dy["span"],
                "share": (dy["span"] - dy["full"]) / den if abs(den) > 1e-9 else None}
    return res


def k4(res: Dict[str, dict], recs: Dict[str, dict], C: np.ndarray, u2_reading: dict) -> dict:
    """K4 on each trajectory with a gap: s = the item SD of ρ_mid at t*, s_d the item SD of (matched − full)."""
    out = {}
    for name, r in recs.items():
        q1 = res[name]["q1"]
        if q1["share"] is None:
            out[name] = {"skipped": q1["label"]}
            continue
        pset = r["prefix_set"]
        idx = {n: i for i, n in enumerate(pset)}
        ts = r["steps"].index(q1["t_star_step"])
        F = r["rho"][ts][..., idx[MAX_TOKENS]]
        M = r["rho"][ts][..., [idx[min(n, MAX_TOKENS)] for n in r["seven_lengths"]]].mean(-1)
        item = lambda A: np.median(A[:, 1:-1], 1)                           # (items,)
        s, s_d = float(np.std(item(F), ddof=1)), float(np.std(item(M) - item(F), ddof=1))
        out[name] = {"G": q1["G"], "s": s, "s_d": s_d,
                     **planted_gate(q1["G"], s, s_d, C, F.shape[0], t5c.BOOT_SEED)}
    out["pass"] = all(v.get("pass", True) for v in out.values() if isinstance(v, dict))
    return out


def read(a) -> int:
    out = Path(a.out)
    recs = collect(out, a.k)
    meta = json.loads((out / "meta.json").read_text())
    code = meta["code"]
    u2meta = Path(a.u2_dir) / "meta.json"
    # fail closed: a U2 directory without its meta.json (or its prompts_hash) carries no prompt provenance
    # (CodeRabbit on #486; U2's own meta.json records prompts_hash, 976b62d677bc)
    if not u2meta.exists() or json.loads(u2meta.read_text()).get("prompts_hash") != meta["prompts_hash"]:
        raise L2pRefused("T5 U2's records are on other or unrecorded prompt texts than these records")
    kn = gate(out / "known.json", meta)
    res = {"code": code, "reader": code_sha(), "library_hash": library.library_hash(SPLIT, a.k), "k": a.k,
           "gate": {"known": kn}}
    if kn.get("pass"):
        u2 = json.loads((Path(a.u2_dir) / "reading.json").read_text())["reading"]
        rd = reading(recs, u2)
        C = boot_counts(a.k, np.random.default_rng(t5c.BOOT_SEED))
        g4 = k4(rd, recs, C, u2)
        res["gate"]["K4"] = g4
        res["gate"]["pass"] = bool(g4["pass"])
        if g4["pass"]:
            res["reading"] = rd
        else:
            res["refused"] = "K4 failed: no share is read (design-L.md 'L′ (a)'; back to the user)"
    else:
        res["gate"]["pass"] = False
        res["refused"] = "the known answer failed: no share is read (design-L.md 'L′ (a)'; back to the user)"
    (out / "reading.json").write_text(json.dumps(res, indent=1) + "\n")  # json-writer: gate/sidecar file beside an npz record, as l2.py's
    show = {"gate": {"known": kn.get("pass"), "K4": res["gate"].get("K4", {}).get("pass")}}
    if "reading" in res:
        show["q1"] = {n: (v["q1"]["label"], v["q1"].get("share"), v["q1"].get("p5"), v["q1"].get("p95"),
                          v["q1"]["G"], v["q1"]["t_star_step"]) for n, v in res["reading"].items()}
        show["q2"] = {n: (v["q2"]["label"], v["q2"]["dd"], v["q2"]["p5"], v["q2"]["p95"])
                      for n, v in res["reading"].items() if v["q2"]}
    print(json.dumps(show, indent=1))
    return 0 if res["gate"]["pass"] else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("known", "run", "read"):
        sp = sub.add_parser(cmd)
        sp.add_argument("--out", required=True)
        sp.add_argument("--hf-roots", nargs="+", default=list(t5c.DEFAULT_ROOTS))
        sp.add_argument("--u2-dir", default=str(DATA / l2.U2_DIR))
        sp.add_argument("--l2-dir", default=str(DATA / L2_DIR))
        sp.add_argument("--k", type=int, default=K)
        if cmd == "run":
            sp.add_argument("--trajs", nargs="+", default=list(t5c.TRAJ), choices=list(t5c.TRAJ))
            sp.add_argument("--steps", nargs="*", type=int, default=None)
            sp.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    return {"known": known, "run": run, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
