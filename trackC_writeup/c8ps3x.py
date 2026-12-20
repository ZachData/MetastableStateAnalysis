"""
trackC_writeup/c8ps3x.py — C8′ (s3x) Stage 1 (`design-C8ps3x.md`, frozen by the user 2026-12-20 16:15 with "orders" =
|ρ| ≥ 0.9 over six; Blocked 255 (b)). Description, tier 1.

For each of six Adam states X (E, XA, F, G, H, I) the carried direction d_X = m̂ / (√v̂ + ε) at the state's own step
count (`c8ps3f_beside.direction`, unchanged), mapped through the optimiser's own parameter order
(`c8ps3f_beside.optimizer_names`), at **A0's 256 weights** on U2's 64 held rows (`c8_sharp.held_batch`, `hvp_fn`,
fp32, eager attention, as C8′ (c)):

    K1  q  = dᵀHd / dᵀd                         the curvature along the foreign step
    K2  a  = −gᵀd / (‖g‖ ‖d‖)                   how far it points downhill
    K3  ΔL = −η gᵀd + ½ η² dᵀHd                 one bumped step's second-order loss change

η is **the arms' rate at update 257: FACTOR × PEAK = 1.58e-3** (`c8ps3v_train.rate`; the design's "1.58 × A0's lr at
257" read as the rate the bumped arms ran at, fixed here before any output; K3 at 1.58 × `lr_pythia(256)` is beside).

Read: Spearman's ρ of each with S over the six states and over the four rebuilt; a candidate **orders** if |ρ| ≥ 0.9
over all six (`ORDERS_AT`; chance bound 0.05 by `tools/math_checks/s3x_orders_bound.py`). Description: a candidate
that orders is nominated for Stage 2, which is the user's.

Known answers (each refuses): the HVP's symmetry |vᵀHu − uᵀHv| / ‖Hu‖ ≤ 1e-3 (U2's definition, unit u, v); the HVP
against a central difference of the gradient along each unit d (fp32, step FD_EPS) within 1 %; g finite and equal
over two micro-batch splits (1 row and 2 rows; 8 rows ran out of GPU memory) within 1e-4; every d finite and shaped as its parameter, every
parameter mapped once; the state files at their step, H's and I's sha256 equal to their arms' `meta.json`; S read
from the reads' pinned records. Beside (not gated): K1–K3 by group, ‖d‖/‖d_E‖, K1′ under the state's own
preconditioner, λmax(D_X H) from 20 Lanczos steps (U2's operator and `power`), K3 at A0's own rate.

    export METS_DATA=/run/media/system/WDS_500/Mets/data
    python -m trackC_writeup.c8ps3x preflight          # CPU: planted ordering through the same reductions
    python -m trackC_writeup.c8ps3x run                # GPU ≈ 30 min, one record per state (resumable)
    python -m trackC_writeup.c8ps3x read               # CPU
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from trackA_force.a1a import REPO

DESIGN = "trackC_writeup/design-C8ps3x.md"
STATES = ("E", "XA", "F", "G", "H", "I")
REBUILT = ("F", "G", "H", "I")
CANDIDATES = ("K1", "K2", "K3")
ORDERS_AT = 0.9                    # the user's amendment (255 (b)); used in `read`
SYM_TOL, FD_TOL, G_TOL = 1e-3, 1e-2, 1e-4
FD_EPS = 1e-3                      # the central difference's step along a unit d (fp32)
LANCZOS_STEPS = 20
SYM_SEED = 20261220
BIG_ROWS = 64                      # U2's A ∪ B
OUT_REL = "trackC/c8p/2026-12-20-s3x"
#: (record, its sha256, path to S inside it); S_E and S_A (XA) from (s3f)'s read
READS = {"E": ("trackC/c8p/2026-12-12-s3f/read.json",
               "4ec7d20299211b28ee5b4670de58bade0ecf7f91317e3de2817c604d1a08cd18", ("R_f", "S_E")),
         "XA": ("trackC/c8p/2026-12-12-s3f/read.json",
                "4ec7d20299211b28ee5b4670de58bade0ecf7f91317e3de2817c604d1a08cd18", ("R_f", "S_A")),
         "F": ("trackC/c8p/2026-12-12-s3f/read.json",
               "4ec7d20299211b28ee5b4670de58bade0ecf7f91317e3de2817c604d1a08cd18", ("R_f", "S_F")),
         "G": ("trackC/c8p/2026-12-14-s3g/read.json",
               "5abe228112d9a62efe1f733935f1ef98db8a112df56f0cdc83f2252a656bee3b", ("R_g", "S_G")),
         "H": ("trackC/c8p/2026-12-18-s3h/read.json",
               "17a4641d34954cc332213b292beb3c99df143ef63d11d86b02eed8d403808385", ("R_h", "S_H")),
         "I": ("trackC/c8p/2026-12-20-s3i/read.json",
               "9c83bd872925139368f13eb4d615311fdacd2e1bf5b290fb6bd2cb9298c6d6c7", ("R_i", "S_I"))}


class C8ps3xRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8ps3x.py").read_bytes()).hexdigest()[:12]


def _data() -> Path:
    return Path(os.environ.get("METS_DATA", "/run/media/system/WDS_500/Mets/data"))


# ---------------------------------------------------------------- pure (tested)

def ranks(x: Sequence[float]) -> np.ndarray:
    """Average ranks (1-based)."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x: Sequence[float], y: Sequence[float]) -> Tuple[float, bool]:
    """Spearman's ρ (Pearson on average ranks) and whether either side has ties."""
    rx, ry = ranks(x), ranks(y)
    ties = len(set(np.asarray(x, float))) < len(x) or len(set(np.asarray(y, float))) < len(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float(rx @ ry / np.sqrt((rx @ rx) * (ry @ ry))), ties


def orders(rho: float) -> bool:
    return abs(rho) >= ORDERS_AT


def reductions(dHd: float, gd: float, gg: float, dd: float, eta: float) -> Dict[str, float]:
    """K1, K2, K3 from the four scalars."""
    return {"K1": dHd / dd, "K2": -gd / np.sqrt(gg * dd), "K3": -eta * gd + 0.5 * eta ** 2 * dHd}


def read_table(table: Dict[str, Dict[str, float]], S: Dict[str, float]) -> Dict:
    """ρ of each candidate (and each beside column present in every row) with S, over six and over the four."""
    cols = sorted(set.intersection(*(set(v) for v in table.values())))
    out: Dict = {"rho_six": {}, "rho_four": {}, "ties": {}}
    for c in cols:
        r6, t6 = spearman([table[x][c] for x in STATES], [S[x] for x in STATES])
        r4, _ = spearman([table[x][c] for x in REBUILT], [S[x] for x in REBUILT])
        out["rho_six"][c], out["rho_four"][c], out["ties"][c] = r6, r4, t6
    out["orders"] = {c: orders(out["rho_six"][c]) for c in CANDIDATES}
    out["strict"] = {c: abs(out["rho_six"][c]) == 1.0 for c in CANDIDATES}
    out["nominated"] = [c for c in CANDIDATES if out["orders"][c]]
    out["statement"] = ("nominates " + ", ".join(out["nominated"])) if out["nominated"] else "none orders"
    return out


def preflight(seed: int = 0) -> Dict:
    """A planted problem through the same reductions and read: a known quadratic (H = Q diag(λ) Qᵀ, n = 40, g known),
    six d's whose curvature rises with a planted S, so K1 must order and a shuffled column must not; the list-op
    measurement (`measure`) against closed forms in float64."""
    import torch
    rng = np.random.default_rng(seed)
    n = 40
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    lam = np.linspace(-1.0, 10.0, n)
    H = Q @ np.diag(lam) @ Q.T
    g = rng.standard_normal(n)
    S = dict(zip(STATES, [5.0, 0.46, 0.97, 2.93, 3.17, 1.64]))
    order = sorted(STATES, key=lambda x: S[x])
    table, worst = {}, 0.0
    Ht = torch.from_numpy(H)
    op = lambda v: [(Ht @ v[0].reshape(-1)).reshape(v[0].shape)]        # noqa: E731
    for k, x in enumerate(order):
        w = np.linspace(0, 1, n) ** (1 + 6 * k / 5)                       # weight shifts to the top eigenvalues as k grows
        d = Q @ (w * rng.choice([-1, 1], n))
        dt, gt = [torch.from_numpy(d).reshape(5, 8)], [torch.from_numpy(g).reshape(5, 8)]
        got = measure(op, gt, dt, eta=1.58e-3)
        want = reductions(float(d @ H @ d), float(g @ d), float(g @ g), float(d @ d), 1.58e-3)
        worst = max(worst, max(abs(got[c] - want[c]) / max(abs(want[c]), 1e-300) for c in CANDIDATES))
        table[x] = {**got, "shuffled": float(rng.standard_normal())}
    r = read_table(table, S)
    ok = worst < 1e-10 and r["orders"]["K1"] and abs(r["rho_six"]["K1"] - 1.0) < 1e-12
    return {"max_rel_err": worst, "rho_six": r["rho_six"], "K1_orders": r["orders"]["K1"], "pass": bool(ok)}


def measure(op: Callable, g: List, d: List, eta: float) -> Dict[str, float]:
    """The three candidates from one H·d (``op`` on lists of tensors shaped as the parameters)."""
    hd = op(d)
    dot = lambda a, b: float(sum((x.double() * y.double()).sum() for x, y in zip(a, b)))   # noqa: E731
    return reductions(dot(d, hd), dot(g, d), dot(g, g), dot(d, d), eta)


# ---------------------------------------------------------------- inputs

def read_S(data: Path) -> Dict[str, float]:
    S = {}
    for x, (rel, sha, path) in READS.items():
        p = data / rel
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if got != sha:
            raise C8ps3xRefused(f"{p}: sha256 {got[:12]}, pinned {sha[:12]}")
        r = json.loads(p.read_text())
        for k in path:
            r = r[k]
        S[x] = float(r)
    return S


def state_file(x: str) -> Tuple[Optional[Path], int, Optional[str]]:
    """(file, its step, the sha256 its arm recorded or None); E is A0's own (`c4pdf_bk._moments`)."""
    from trackC_writeup import c8pforeign_train as tf
    from trackC_writeup import c8ps3v_train as tv
    if x == "E":
        from trackC_writeup import c4pdf_bk as bk
        return bk.REBUILD / "A0" / "resume.pt", 256, None
    if x == "XA":
        return tv.ROOT / tv.REPLAY / "state288.pt", 288, None
    root = tf.ROOT_OF(x)
    meta = json.loads((root / f"X{x}_3" / "meta.json").read_text())
    return root / f"{x}256" / "state256.pt", 256, meta.get("state256_sha256")


def load_state(x: str) -> Tuple[dict, dict]:
    import torch
    f, step, pin = state_file(x)
    info = {"file": str(f), "sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "step": step, "pinned": pin}
    if pin is not None and info["sha256"] != pin:
        raise C8ps3xRefused(f"{x}: {f} sha256 {info['sha256'][:12]}, its arm recorded {pin[:12]}")
    if x == "E":
        from trackC_writeup import c4pdf_bk as bk
        opt = bk._moments("cpu")                         # checks step 256 and A0's code
    else:
        st = torch.load(f, map_location="cpu", weights_only=False)
        if int(st["step"]) != step:
            raise C8ps3xRefused(f"{x}: {f} at step {st['step']}")
        opt = st["opt"]
    steps = {int(float(s["step"])) for s in opt["state"].values()}
    if steps != {step}:
        raise C8ps3xRefused(f"{x}: optimiser steps {steps}, not {step}")
    return opt, info


def directions(opt: dict, opt_names: List[str], named: List[Tuple[str, Tuple[int, ...]]]) -> Tuple[Dict, Dict, Dict]:
    """Per parameter name: d = m̂/(√v̂+ε) (`c8ps3f_beside.direction`), √P = (√v̂+ε)^(-1/2) for K1′, and U2's
    D^(1/2) = ((1−β₁^k)(√v̂+ε))^(-1/2), zero where v = 0 (`c8_sharp.precond_d`), all float64 numpy."""
    from trackC_writeup import c8ps3f_beside as fb
    st = opt["state"]
    if len(opt_names) != len(st) or sorted(opt_names) != sorted(n for n, _ in named):
        raise C8ps3xRefused("optimiser state does not map one-to-one onto the parameters")
    shape = dict(named)
    d, sp, dh = {}, {}, {}
    for i, n in enumerate(opt_names):
        s = st[i]
        m = np.asarray(s["exp_avg"].double().cpu())
        v = np.asarray(s["exp_avg_sq"].double().cpu())
        if m.shape != shape[n] or v.shape != shape[n]:
            raise C8ps3xRefused(f"{n}: state shaped {m.shape}, parameter {shape[n]}")
        k = int(float(s["step"]))
        dn = fb.direction(m, v, k)
        if not np.isfinite(dn).all():
            raise C8ps3xRefused(f"{n}: non-finite carried direction")
        vh = np.sqrt(v / (1 - fb.BETA2 ** k)) + fb.EPS
        d[n], sp[n] = dn, vh ** -0.5
        dd = ((1 - fb.BETA1 ** k) * vh) ** -0.5
        dd[v == 0] = 0.0
        dh[n] = dd
    return d, sp, dh


# ---------------------------------------------------------------- GPU

def run(out: Path) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    import torch.nn.functional as F
    from core.records import write_record
    from trackC_writeup import c4_read as cr
    from trackC_writeup import c4_train as ct
    from trackC_writeup import c4pdf_train as pt
    from trackC_writeup import c8_sharp as cs
    from trackC_writeup import c8_sharp_rules as sr
    from trackC_writeup import c8ps3f_beside as fb
    from trackC_writeup import c8ps3v_train as tv
    torch_, device = ct._torch()
    out.mkdir(parents=True, exist_ok=True)
    S = read_S(_data())
    eta, eta_a0 = tv.FACTOR * ct.PEAK, tv.FACTOR * ct.lr_pythia(256)
    src = ct.ckpt_dir(pt.C4_ROOT, "A0", 256)
    m = cr.load_local(src, device)
    sd = pt._sd(src)
    bad = [k for k, v in m.state_dict().items() if k in sd and not np.array_equal(v.detach().cpu().numpy(), sd[k])]
    if bad or set(sd) - set(m.state_dict()):
        raise C8ps3xRefused(f"A0's 256 weights differ from {src}: {bad[:3]}")
    for p in m.parameters():
        p.requires_grad_(True)
    named = [(n, tuple(p.shape)) for n, p in m.named_parameters()]
    params = [p for _, p in m.named_parameters()]
    opt_names = fb.optimizer_names(m, ct.make_opt(m))
    group = [fb.group_of_name(n) for n, _ in named]
    x, xsha = cs.held_batch(device, BIG_ROWS)
    op, _ = cs.hvp_fn(m, x)
    dot = lambda a, b: float(sum((p.double() * q.double()).sum() for p, q in zip(a, b)))  # noqa: E731
    nrm = lambda a: dot(a, a) ** 0.5                                                     # noqa: E731

    def grad(mb: int) -> List:
        tot = [torch.zeros_like(p) for p in params]
        for k in range(0, x.shape[0], mb):
            r = x[k:k + mb]
            lg = m(input_ids=r[:, :-1]).logits.float()
            loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), r[:, 1:].reshape(-1))
            for t, gg in zip(tot, torch.autograd.grad(loss, params)):
                t.add_(gg, alpha=r.shape[0] / x.shape[0])
        return tot

    common = out / "common.json"
    g = grad(1)
    if not all(bool(torch.isfinite(t).all()) for t in g):
        raise C8ps3xRefused("g is not finite")
    g8 = grad(2)
    g_rel = nrm([a - b for a, b in zip(g, g8)]) / nrm(g)
    del g8
    if g_rel > G_TOL:
        raise C8ps3xRefused(f"g differs over micro-batch splits: {g_rel:.2e}")
    gen = torch.Generator().manual_seed(SYM_SEED)
    u = cs._normed([torch.randn(p.shape, generator=gen).to(device) for p in params])
    v = cs._normed([torch.randn(p.shape, generator=gen).to(device) for p in params])
    hu, hv = op(u), op(v)
    sym = abs(dot(v, hu) - dot(u, hv)) / nrm(hu)
    del hu, hv, u, v
    if sym > SYM_TOL:
        raise C8ps3xRefused(f"HVP not symmetric: {sym:.2e}")
    base = {"design": DESIGN, "code": code_sha(), "c8_sharp": cs.code_sha(), "weights": str(src),
            "batch_sha256": xsha, "rows": BIG_ROWS, "ctx": sr.CTX, "eta": eta, "eta_a0_beside": eta_a0,
            "g_norm": nrm(g), "g_split_rel": g_rel, "sym_rel": sym, "S": S}
    write_record(common, base, require=(("S",),))
    w0 = [p.detach().clone() for p in params]
    d_E_norm = None
    for xname in STATES:
        f = out / f"{xname}.json"
        if f.exists():
            rec = json.loads(f.read_text())
            d_E_norm = rec["d_norm"] if xname == "E" else d_E_norm
            continue
        t0 = time.time()
        opt, info = load_state(xname)
        dn, spn, dhn = directions(opt, opt_names, named)
        del opt
        to = lambda dct: [torch.from_numpy(dct[n]).float().to(device) for n, _ in named]   # noqa: E731
        d, sp, dh = to(dn), to(spn), to(dhn)
        del dn, spn, dhn
        hd = op(d)
        dHd, gd, gg, dd = dot(d, hd), dot(g, d), dot(g, g), dot(d, d)
        K = reductions(dHd, gd, gg, dd, eta)
        # known answer: H·d against a central difference along the unit d
        dn_ = nrm(d)
        du = [t / dn_ for t in d]
        with torch.no_grad():
            for p, a, t in zip(params, w0, du):
                p.copy_(a + FD_EPS * t)
        gp = grad(1)
        with torch.no_grad():
            for p, a, t in zip(params, w0, du):
                p.copy_(a - FD_EPS * t)
        gm = grad(1)
        with torch.no_grad():
            for p, a in zip(params, w0):
                p.copy_(a)
        fd = (dot(du, gp) - dot(du, gm)) / (2 * FD_EPS)
        q = dHd / dd
        fd_rel = abs(fd - q) / abs(q)
        del gp, gm, du
        if fd_rel > FD_TOL:
            raise C8ps3xRefused(f"{xname}: H·d against a central difference {fd_rel:.2e} (fd {fd:.4g}, q {q:.4g})")
        # beside: groups, K1′, λmax(D H), K3 at A0's own rate
        groups = {}
        for gname in ("mlp", "attn", "other"):
            dg = [t if gr == gname else torch.zeros_like(t) for t, gr in zip(d, group)]
            gG = [t if gr == gname else torch.zeros_like(t) for t, gr in zip(g, group)]
            if dot(dg, dg) == 0:
                continue
            hg = op(dg)                                   # K2 by group uses the group's own ‖g_G‖
            groups[gname] = {**reductions(dot(dg, hg), dot(gG, dg), dot(gG, gG), dot(dg, dg), eta),
                             "share_dd": dot(dg, dg) / dd}
            del hg, dg, gG
        up = [a * b for a, b in zip(d, sp)]
        K1p = dot(up, op(up)) / dd
        del up
        lam = cs.power(cs.precond_op(op, dh), params, seed=sr.SEED, n_min=LANCZOS_STEPS, n_max=LANCZOS_STEPS)
        rec = {"state": xname, "S": S[xname], **info, **K, "K3_at_eta_a0": reductions(dHd, gd, gg, dd, eta_a0)["K3"],
               "dHd": dHd, "gd": gd, "dd": dd, "d_norm": dn_, "fd": {"fd": fd, "q": q, "rel": fd_rel, "eps": FD_EPS},
               "K1p": K1p, "lam_DH": {**lam, "over_thresh": lam["mu"] / sr.THRESH}, "groups": groups,
               "code": code_sha(), "seconds": round(time.time() - t0, 1)}
        if xname == "E":
            d_E_norm = dn_
        write_record(f, rec, require=(("K1",), ("K2",), ("K3",)))
        print(json.dumps({k: rec[k] for k in ("state", "S", "K1", "K2", "K3", "K1p", "seconds")}
                         | {"lam": lam["mu"], "fd_rel": fd_rel}), flush=True)
        del d, sp, dh, hd
        torch.cuda.empty_cache()


def read(out: Path) -> Dict:
    from core.records import write_record
    common = json.loads((out / "common.json").read_text())
    recs = {x: json.loads((out / f"{x}.json").read_text()) for x in STATES}
    if {r["code"] for r in recs.values()} | {common["code"]} != {code_sha()}:
        raise C8ps3xRefused(f"records from other code: {sorted({r['code'] for r in recs.values()})}, now {code_sha()}")
    S = common["S"]
    dE = recs["E"]["d_norm"]
    table = {x: {"K1": r["K1"], "K2": r["K2"], "K3": r["K3"], "K1p": r["K1p"], "lam_DH": r["lam_DH"]["mu"],
                 "K3_at_eta_a0": r["K3_at_eta_a0"], "d_norm_over_E": r["d_norm"] / dE,
                 **{f"{c}_{gname}": gv[c] for gname, gv in r["groups"].items() for c in CANDIDATES}}
             for x, r in recs.items()}
    res = read_table(table, S)
    res.update({"design": DESIGN, "code": code_sha(), "S": S, "table": table, "orders_at": ORDERS_AT,
                "scored": list(CANDIDATES), "beside": sorted(set(res["rho_six"]) - set(CANDIDATES)),
                "inputs": {x: {"sha256": recs[x]["sha256"], "step": recs[x]["step"]} for x in STATES},
                "checks": {"sym_rel": common["sym_rel"], "g_split_rel": common["g_split_rel"],
                           "fd_rel": {x: recs[x]["fd"]["rel"] for x in STATES},
                           "lanczos_converged": {x: recs[x]["lam_DH"]["converged"] for x in STATES}}})
    write_record(out / "read.json", res, require=(("rho_six",), ("table",)))
    print(json.dumps({k: res[k] for k in ("rho_six", "rho_four", "orders", "statement")}, indent=1))
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("cmd", choices=("preflight", "run", "read"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else _data() / OUT_REL
    if a.cmd == "preflight":
        r = preflight()
        print(json.dumps(r, indent=1))
        if not r["pass"]:
            raise C8ps3xRefused("preflight failed")
        return 0
    if a.cmd == "run":
        if not (out / "preflight.json").exists():
            from core.records import write_record
            r = preflight()
            if not r["pass"]:
                raise C8ps3xRefused(f"preflight failed: {r}")
            write_record(out / "preflight.json", {**r, "code": code_sha()}, require=(("rho_six",),))
        run(out)
        return 0
    read(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
