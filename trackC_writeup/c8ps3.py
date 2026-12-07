"""
trackC_writeup/c8ps3.py — C8′ (s1′a) the six MLPs as a partition, and (s2″) the Hessian's spectral
density at the onsets (`design-C8ps3.md`). (s1′a) reuses (s1)'s builder, forward path and rules
(`c8ps1`); (s2″) is stochastic Lanczos quadrature with full reorthogonalisation on U2's batch.
Rules: ``spec_p``, ``slq_stats``, ``r_saddle`` (tested in `tests/test_trackC_c8ps3.py`).

    python -m trackC_writeup.c8ps3 records --out <s1 dir>/p    # ≈ 35 GPU-min
    python -m trackC_writeup.c8ps3 slq --out <dir>              # ≈ 15 GPU-min
    python -m trackC_writeup.c8ps3 read --out <s1 dir>/p --slq <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c8ps1 as s1
from trackC_writeup import c8ps2 as s2

M_STEPS, SEED = 40, 0
DELTA = 0.01
SLQ_JOBS = (("T", 256), ("T", 272), ("T", 288), ("T", 304), ("E", 272), ("E", 288), ("L", 304))
LAM_KNOWN = {("T", 256): 100.41, ("T", 272): 22.07, ("T", 288): 12.85, ("E", 272): 11.45, ("E", 288): 10.79,
             ("L", 304): 10.61}
LAM_RTOL = 0.03
MORE, LESS, COMPARABLE = ("the early arm's state is more saddle-like", "the early arm's state is less saddle-like",
                          "comparable")
CHECK_FAILED = s1.CHECK_FAILED
# The hybrid records and ka.json were written by this file at 4ec118d; ``read`` checks them against
# that pinned hash, so a later edit to the reader does not orphan them (#472 review 2, finding 4).
RECORDS_CODE = "5240dfb217b0"
DELTAS_BESIDE = (0.005, 0.01, 0.05)


class C8ps3Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8ps3.py").read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- (s1′a) the partition (pure)

def spec_p(keys: Sequence[str]) -> Dict[str, Dict[str, object]]:
    out: Dict[str, Dict[str, object]] = {}
    for k in keys:
        b, kind = s1.where(k)
        if kind == "MLP":
            out.setdefault(f"M{b}", {})[k] = None
    return out


# ---------------------------------------------------------------- (s2″) SLQ (pure on the tridiagonal)

def slq_stats(alpha: Sequence[float], beta: Sequence[float], delta: float = DELTA) -> dict:
    """Ritz values and weights of the Lanczos tridiagonal; N₋, N₊ beyond δ·λ_top, ν₋."""
    T = np.diag(alpha) + np.diag(beta, 1) + np.diag(beta, -1)
    th, Y = np.linalg.eigh(T)
    tau = Y[0, :] ** 2
    top, bot = float(th[-1]), float(th[0])
    d = delta * top
    nm, npos = float(tau[th < -d].sum()), float(tau[th > d].sum())
    return {"ritz": th.tolist(), "weights": tau.tolist(), "top": top, "bottom": bot, "N_neg": nm, "N_pos": npos,
            "nu_neg": nm / (nm + npos) if nm + npos > 0 else float("nan")}


def r_saddle(ok: bool, nuE: Mapping[int, float], nuT: Mapping[int, float]) -> str:
    steps = (272, 288)
    if not ok or not all(np.isfinite(d[s]) for d in (nuE, nuT) for s in steps):
        return CHECK_FAILED
    if all(nuE[s] >= 2 * nuT[s] for s in steps):
        return MORE
    if all(nuE[s] <= 0.5 * nuT[s] for s in steps):
        return LESS
    return COMPARABLE


def lanczos(op, like, m: int = M_STEPS, seed: int = SEED):
    """m steps of Lanczos from a Rademacher probe, full reorthogonalisation against vectors kept on
    the CPU; returns (alpha, beta) of the tridiagonal (beta of length m − 1)."""
    import torch
    g = torch.Generator().manual_seed(seed)
    v = [(torch.randint(0, 2, t.shape, generator=g).float() * 2 - 1) for t in like]
    n = float(sum((x * x).sum() for x in v)) ** 0.5
    v = [x / n for x in v]
    flat = lambda xs: torch.cat([x.reshape(-1) for x in xs])
    shapes = [t.shape for t in like]
    sizes = [t.numel() for t in like]
    dev = like[0].device

    def unflat(f):
        return [c.reshape(s).to(dev) for c, s in zip(torch.split(f, sizes), shapes)]
    V = [flat(v).cpu()]
    al, be = [], []
    for j in range(m):
        w = flat([x.detach() for x in op(unflat(V[-1]))]).cpu().double()
        a = float(w @ V[-1].double())
        al.append(a)
        for q in V:                                   # full reorthogonalisation (twice is enough)
            w -= (w @ q.double()) * q.double()
        for q in V:
            w -= (w @ q.double()) * q.double()
        b = float(w.norm())
        if j == m - 1 or b < 1e-10:
            break
        be.append(b)
        V.append((w / b).float())
    return al, be


# ---------------------------------------------------------------- (s1′a) records and read

def ka(out: Path) -> dict:
    """(s1)'s known answer through this file, and in(all six) equal to (s1)'s in(MLP) state dict."""
    import torch
    from trackC_writeup import c8pm as cm
    torch_, device, tok, cr = cm._setup()
    A, B = s1._sd(s1.A_ROOT, s1.KA_STATE), s1._sd(s1.B_ROOT, s1.KA_STATE)
    keys = [k for k in A if s1.where_safe(k)]
    sp = spec_p(keys)
    mlp_keys = [k for k in keys if s1.where(k)[1] == "MLP"]
    cov = s1.coverage(sp, {k: tuple(A[k].shape) for k in keys})
    if sorted(cov) != sorted(mlp_keys) or sorted(sp) != [f"M{b}" for b in range(6)]:
        raise C8ps3Refused("P_MLP does not cover every MLP parameter once")
    h_all = s1.hybrid(B, A, s1._union(sp))
    h_mlp = s1.hybrid(B, A, s1.spec("M", keys)["MLP"])
    if any(not torch.equal(h_all[k], h_mlp[k]) for k in keys):
        raise C8ps3Refused("in(all six MLPs) differs from (s1)'s in(MLP)")
    model = s1._model(device)
    s1._load(model, A)
    err = 0.0
    for it in s1._items()[:s1.KA_N]:
        e, ids = s1.e1c_of(model, tok, device, it.text)
        r = s1.stored(s1.ARM, s1.KA_STATE, it.key)
        err = max(err, float(np.max(np.abs(np.subtract(e, r["e1c"])) / np.abs(r["e1c"]))))
        if ids != r["ids_sha"]:
            raise C8ps3Refused("ids differ")
    if err > cm.KA_RTOL:
        raise C8ps3Refused(f"known answer rel err {err:.2e}")
    rec = {"code": code_sha(), "max_rel_err": err, "groups": sorted(sp), "in_all_equals_in_MLP": True}
    out.mkdir(parents=True, exist_ok=True)
    (out / "ka.json").write_text(json.dumps(rec) + "\n")  # json-writer: the known answer, read back by read
    return rec


def path(out: Path, d: str, g: str, s: int) -> Path:
    return out / "records" / f"{d}_{g}" / f"step{s}.json"


def records(a) -> int:
    from trackC_writeup import c8pm as cm
    out = Path(a.out).resolve()
    k0 = ka(out)
    print(json.dumps({"ka": "pass", **k0}), flush=True)
    items = s1._items()
    torch, device, tok, cr = cm._setup()
    model = s1._model(device)
    first = True
    for s in s1.STATES:
        A, B = s1._sd(s1.A_ROOT, s), s1._sd(s1.B_ROOT, s)
        keys = [k for k in A if s1.where_safe(k)]
        sp = spec_p(keys)
        for g in sorted(sp):
            for d in s1.DIRS:
                f = path(out, d, g, s)
                if f.exists():
                    continue
                s1._load(model, s1.hybrid(B, A, sp[g]) if d == "in" else s1.hybrid(A, B, sp[g]))
                t0 = time.time()
                e1c = {it.key: s1.e1c_of(model, tok, device, it.text)[0] for it in items}
                f.parent.mkdir(parents=True, exist_ok=True)
                raw = {"code": code_sha(), "dir": d, "group": g, "step": s,
                       "item_sha": {it.key: it.sha256 for it in items}, "e1c": e1c}
                tmp = f.with_suffix(".tmp")
                tmp.write_text(json.dumps(raw) + "\n")  # json-writer: one hybrid's raw e1c, read back by read
                os.replace(tmp, f)
                k0_ = items[0].key
                print(f"{'first hybrid populated: ' if first else ''}{d}_{g} {s} n {len(e1c)} "
                      f"e1c[0][:2] {[round(x, 6) for x in e1c[k0_][:2]]} ({time.time() - t0:.0f} s)", flush=True)
                first = False
    return 0


def _counts(out: Path, d: str, g: str, items) -> dict:
    c = {k: np.zeros((len(items), len(s1.STATES)), int) for k in s1.TAUS}
    v = np.zeros((len(items), 6), int)
    for i, s in enumerate(s1.STATES):
        r = json.loads(path(out, d, g, s).read_text())
        if r["code"] != RECORDS_CODE:
            raise C8ps3Refused(f"{d}_{g} {s}: other code")
        for j, it in enumerate(items):
            if r["item_sha"][it.key] != it.sha256:
                raise C8ps3Refused("item differs")
            for k in s1.TAUS:
                c[k][j, i] = s1.count_of(r["e1c"][it.key], k)
            v[j] += s1.outside_vio(r["e1c"][it.key], s1.BAR_TAU)
    return {"c": c, "vio": v}


# ---------------------------------------------------------------- (s2″) runs

def slq(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from trackC_writeup import c4_read as cr
    from trackC_writeup import c4_train as ct
    from trackC_writeup import c8_sharp as sh
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "slq.jsonl"
    done = {(r["run"], r["step"]) for r in map(json.loads, f.read_text().splitlines())} if f.exists() else set()
    torch, device = ct._torch()
    x, xh = sh.held_batch(device)
    with f.open("a") as fh:
        for run, s in SLQ_JOBS:
            if (run, s) in done:
                continue
            ck = s2.ORIG["T"] / "ckpt" / "step256" if s == 256 else s2.run_dir(run) / "ckpt" / f"step{s}"
            m = cr.load_local(ck, device)
            for p in m.parameters():
                p.requires_grad_(True)
            op, params = sh.hvp_fn(m, x)
            t0 = time.time()
            al, be = lanczos(op, params)
            st = slq_stats(al, be)
            rec = {"run": run, "step": s, "ckpt": str(ck), "batch_sha256": xh, "code": code_sha(), "m": len(al),
                   "alpha": al, "beta": be, **st, "seconds": round(time.time() - t0, 1)}
            fh.write(json.dumps(rec) + "\n")  # json-writer: per-state SLQ JSONL, read back by read
            fh.flush()
            print(json.dumps({k: rec[k] for k in ("run", "step", "top", "bottom", "N_neg", "N_pos", "nu_neg",
                                                 "seconds")}), flush=True)
            del m, op, params
            torch.cuda.empty_cache()
    return 0


def read(a) -> int:
    from core.records import write_record
    from trackC_writeup import c8po as co
    out = Path(a.out).resolve()
    k0 = json.loads((out / "ka.json").read_text())
    items = s1._items()
    base = s1.base_counts(items)
    cA, cB = base[s1.ARM]["c"], base[s1.TWIN]["c"]
    pinned = co._pinned(str((s1.P_OUT / "reading.json").relative_to(s1.DATA)), s1.P_READING_SHA)
    S_A = {k: (cA[k] - cB[k]).sum(axis=1).astype(float) for k in s1.TAUS}
    s_ok = all(np.array_equal(S_A[k], np.asarray(pinned["S"][s1.ARM][k], float)) for k in s1.TAUS)
    ok = bool(s_ok and k0["code"] == RECORDS_CODE and k0["max_rel_err"] <= 1e-5)
    groups = [f"M{b}" for b in range(6)]
    S_in, S_out, trans = {k: {} for k in s1.TAUS}, {k: {} for k in s1.TAUS}, {}
    for g in groups:
        h = {d: _counts(out, d, g, items) for d in s1.DIRS}
        for k in s1.TAUS:
            S_in[k][g] = (h["in"]["c"][k] - cB[k]).sum(axis=1).astype(float)
            S_out[k][g] = (h["out"]["c"][k] - cB[k]).sum(axis=1).astype(float)
        trans[g] = {d: (h[d]["vio"] - base[s1.TWIN]["vio"]).mean(axis=0).tolist() for d in s1.DIRS}
    res = s1.read_rules(S_A, S_in, S_out, ok)
    body = {"design": "trackC_writeup/design-C8ps3.md", "code": code_sha(), "s1_code": s1.code_sha(), "pass": ok,
            "checks": {"S_A_equals_p": s_ok, "ka": k0}, "P_MLP": {**res, "per_transition": {
                "A": (base[s1.ARM]["vio"] - base[s1.TWIN]["vio"]).mean(axis=0).tolist(), **trans}}}
    if a.slq:
        fs = Path(a.slq) / "slq.jsonl"
        raw_rows = [json.loads(x) for x in fs.read_text().splitlines() if x.strip()]
        rows = {(r["run"], r["step"]): r for r in raw_rows}
        if len(rows) != len(raw_rows) or set(rows) != set(SLQ_JOBS):
            raise C8ps3Refused(f"{fs}: duplicate or missing states")
        chk = {f"{r}{s}": abs(rows[(r, s)]["top"] - lam) <= LAM_RTOL * lam for (r, s), lam in LAM_KNOWN.items()}
        sok = all(chk.values())
        nuE = {s: rows[("E", s)]["nu_neg"] for s in (272, 288)}
        nuT = {s: rows[("T", s)]["nu_neg"] for s in (272, 288)}
        beside = {f"{r}{s}": {"bottom_over_top": v["bottom"] / v["top"],
                              "nu_neg_by_delta": {str(dd): slq_stats(v["alpha"], v["beta"], dd)["nu_neg"]
                                                  for dd in DELTAS_BESIDE}} for (r, s), v in rows.items()}
        body["slq"] = {"input": {"path": str(fs), "sha256": hashlib.sha256(fs.read_bytes()).hexdigest()[:12],
                                 "codes": sorted({r["code"] for r in raw_rows})},
                       "beside": beside, "checks": chk, "pass": sok, "R_saddle": r_saddle(sok, nuE, nuT),
                       "per_state": {f"{r}{s}": {k: v[k] for k in ("top", "bottom", "N_neg", "N_pos", "nu_neg", "m")}
                                     for (r, s), v in rows.items()}}
    write_record(out / "reading.json", body, require=(("P_MLP",),),
                 allow_constant={"checks": "every check is True when it passes"})
    sh = res["shares"][s1.BAR_TAU]
    print(json.dumps({"pass": ok, "R_loc": res["R_loc"], "sum_sigma": round(res["sum_sigma"][s1.BAR_TAU], 3),
                      "sum_nu": round(res["sum_nu"][s1.BAR_TAU], 3),
                      "shares": {g: [round(v["sigma"], 3), round(v["nu"], 3)] for g, v in sh.items()},
                      "slq": {k: v for k, v in body.get("slq", {}).items() if k != "per_state"}}))
    return 0


def split_probs(a) -> int:
    """(s1)'s design check 3 as written: block 0's attention *probabilities* for one item at 288.
    (s1)'s `ka` compared the fused qkv projection outputs instead (CodeRabbit on #472): its equalities
    imply these, its "in(QK) differs" does not (a joint sign flip of q and k leaves q·kᵀ). Beside (s1)."""
    import torch
    from trackC_writeup import c8pm as cm
    torch_, device, tok, cr = cm._setup()
    A, B = s1._sd(s1.A_ROOT, s1.KA_STATE), s1._sd(s1.B_ROOT, s1.KA_STATE)
    keys = [k for k in A if s1.where_safe(k)]
    spM = s1.spec("M", keys)
    model = s1._model(device)
    model.config._attn_implementation = "eager"
    for blk in model.gpt_neox.layers:
        blk.attention.config._attn_implementation = "eager"
    enc = tok(s1._items()[0].text, return_tensors="pt", truncation=True, max_length=512)
    pr = {}
    for name, sd in (("B", B), ("A", A), ("in_OV", s1.hybrid(B, A, spM["OV"])), ("in_QK", s1.hybrid(B, A, spM["QK"])),
                     ("out_OV", s1.hybrid(A, B, spM["OV"]))):
        s1._load(model, sd)
        with torch.no_grad():
            o = model(**{k: v.to(device) for k, v in enc.items()}, output_attentions=True)
        if o.attentions is None or o.attentions[0] is None:
            raise C8ps3Refused("no attention probabilities returned")
        pr[name] = o.attentions[0][0].float().cpu()
    d = lambda x, y: float((pr[x] - pr[y]).abs().max())
    res = {"in_OV_equals_B": d("in_OV", "B") == 0.0, "in_QK_differs_B": d("in_QK", "B") > 1e-4,
           "out_OV_equals_A": d("out_OV", "A") == 0.0,
           "max_abs": {"in_OV_B": d("in_OV", "B"), "in_QK_B": d("in_QK", "B"), "out_OV_A": d("out_OV", "A"),
                       "A_B": d("A", "B")}}
    rec = {"code": code_sha(), "state": s1.KA_STATE, "item": s1._items()[0].key, "block": 0, **res,
           "pass": res["in_OV_equals_B"] and res["in_QK_differs_B"] and res["out_OV_equals_A"]}
    out = Path(a.out)
    (out / "split_probs.json").write_text(json.dumps(rec) + "\n")  # json-writer: one check, read by the status line
    print(json.dumps(rec))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="c8ps3")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("records", "slq", "read", "split_probs"):
        q = sub.add_parser(n)
        q.add_argument("--out", required=True)
        if n == "read":
            q.add_argument("--slq")
    a = ap.parse_args(argv)
    return {"records": records, "slq": slq, "read": read, "split_probs": split_probs}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
