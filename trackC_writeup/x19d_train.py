"""
trackC_writeup/x19d_train.py — X19d's 70m pilot (`design-X19d.md` "The 70m pilot, frozen"): train
`pythia-70m` with the heads kept from turning repulsive, beside C4's A0 (same init, data, optimizer,
precision; `c4_train`'s own step function).

Each head's core is C = V_h O_h (`c9_u2.head_cores`); its repulsive share is the energy share of
eigenvalues with Re λ ≤ 0 (1 − E2).

- **Pi**, the projection: after every update (and once at step 0) O_h ← O_h + pinv(V_h) N, N the
  negative part of sym(C), so sym(C) is PSD (`tools/math_checks/x19d_psd_projection.py`).
- **Pen**, the penalty: λ · Σ_h (repulsive share of head h) added to the loss; λ from `sweep`.

Parts (commands, in this order):
    check   8 unconstrained updates must reproduce A0's logged losses (the harness's known answer)
    train   --arm Pi|Pen --until 1000, resumable
    sweep   16 updates from A0's resume state at each λ; the frozen rule picks λ from the
            repulsive share (manipulation only)

    HF_HOME=<HDD_1TB>/mets_data/hf python -m trackC_writeup.x19d_train check
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from core import train_guard as tg
from trackA_force.a1a import REPO
from trackC_writeup import c4_train as ct

ROOT = REPO / "data" / "trackC" / "x19d"
A0 = ct.ROOT / "A0"
ARMS = ("Pi", "Pen")
UNTIL = 1000
N_MICRO, COMPILE = 512, True                     # A0's own settings (its meta.json)
CHECK_STEPS, CHECK_TOL = 8, 1e-3                 # relative loss difference against A0's log
LAMBDAS = (0.0, 0.003, 0.03, 0.3, 3.0)
SWEEP_STEPS, SWEEP_LOSS_TOL = 16, 0.05
K3_EIG, K3_RES = 1e-6, 1e-5
DIVERGE_EVERY = 50


class X19dRefused(RuntimeError):
    pass


CODE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]   # once, at import


# ---------------------------------------------------------------- the cores, the two constraints

def cores(layer):
    """(V, O, C) as float64, batched over heads: V (H, dh, d), O (H, d, dh), C = V O (H, dh, dh).
    NeoX packs `query_key_value` per head as [q, k, v]."""
    a = layer.attention
    q, o = a.query_key_value.weight, a.dense.weight            # (3·H·dh, d), (d, H·dh)
    d = o.shape[0]
    H = a.num_attention_heads
    dh = o.shape[1] // H
    V = q.reshape(H, 3, dh, d)[:, 2].double()
    O = o.reshape(d, H, dh).permute(1, 0, 2).double()
    return V, O, V @ O


def shares(model) -> List[List[float]]:
    """Every head's repulsive share, by C10's producer (1 − `attractive_fraction`)."""
    import torch
    from trackC_writeup.c9_u2 import attractive_fraction
    with torch.no_grad():
        return [[1.0 - attractive_fraction(c) for c in cores(l)[2].cpu().numpy()]
                for l in model.gpt_neox.layers]


def project(model) -> dict:
    """Π in place on every head, with K3: after it, min eig sym(C) ≥ −1e-6·‖C‖ and
    ‖V ΔO − N‖ ≤ 1e-5·‖N‖ for every head, else refuse."""
    import torch
    removed, moved, worst_eig = [], [], 0.0
    with torch.no_grad():
        for li, layer in enumerate(model.gpt_neox.layers):
            V, O, C = cores(layer)
            w, Q = torch.linalg.eigh((C + C.mT) / 2)
            N = (Q * torch.clamp(-w, min=0.0).unsqueeze(-2)) @ Q.mT
            dO = V.mT @ torch.linalg.solve(V @ V.mT, N)
            nN, nC = torch.linalg.norm(N, dim=(-2, -1)), torch.linalg.norm(C, dim=(-2, -1))
            res = torch.linalg.norm(V @ dO - N, dim=(-2, -1))
            if not bool(torch.all(res <= K3_RES * nN + 1e-12 * nC)):
                raise X19dRefused(f"K3 layer {li}: residual {(res / nN.clamp_min(1e-300)).max():.2e}")
            o = layer.attention.dense.weight
            o.add_(dO.permute(1, 0, 2).reshape(o.shape).to(o.dtype))
            C2 = cores(layer)[2]
            ratio = torch.linalg.eigvalsh((C2 + C2.mT) / 2)[:, 0] / torch.linalg.norm(C2, dim=(-2, -1))
            if not bool(torch.all(ratio >= -K3_EIG)):
                raise X19dRefused(f"K3 layer {li}: min eig sym(C) / ‖C‖ = {ratio.min():.2e}")
            worst_eig = min(worst_eig, float(ratio.min()))
            removed += (nN / nC).tolist()
            moved += (torch.linalg.norm(dO, dim=(-2, -1)) / torch.linalg.norm(O, dim=(-2, -1))).tolist()
    return {"removed_med": float(np.median(removed)), "removed_max": float(np.max(removed)),
            "moved_max": float(np.max(moved)), "min_eig_ratio": worst_eig}


def penalty(model):
    """Σ over heads of Σ_{Re λ<0} |λ|² / Σ |λ|² (differentiable; float64 on the CPU)."""
    import torch
    tot = 0.0
    for layer in model.gpt_neox.layers:
        lam = torch.linalg.eigvals(cores(layer)[2].cpu())
        e = lam.real ** 2 + lam.imag ** 2
        tot = tot + ((e * (lam.real < 0)).sum(-1) / e.sum(-1).clamp_min(1e-300)).sum()
    return tot


def penalised_step(model, fwd, opt, rows, lr: float, lam: float, n_micro: int = N_MICRO) -> dict:
    """λ·penalty's gradient accumulated first, then `c4_train.step_once` adds the loss's, clips the
    sum and steps."""
    import torch
    extra = {}
    if lam:
        p = penalty(model)
        (lam * p).backward()
        g = [x.grad for x in model.parameters() if x.grad is not None]
        extra = {"pen": float(p.detach()), "pen_grad_norm": float(torch.linalg.norm(
            torch.stack([torch.linalg.norm(t) for t in g])))}
    return {**ct.step_once(fwd, opt, rows, lr, n_micro), **extra}


def pick_lambda(rows: Sequence[dict]) -> dict:
    """The frozen rule on the sweep's end values (each {lam, share_med, loss}; lam 0 first): among
    λ whose loss stays within 5 % of λ = 0's, the smallest that at least halves the median
    repulsive share; if none halves it, the largest within the loss bound, `met` false."""
    base = rows[0]
    if base["lam"] != 0.0:
        raise X19dRefused("the sweep's first row is not λ = 0")
    ok = [r for r in rows[1:] if math.isfinite(r["loss"]) and r["loss"] <= (1 + SWEEP_LOSS_TOL) * base["loss"]]
    if not ok:
        raise X19dRefused("no λ keeps the loss within the bound")
    for r in sorted(ok, key=lambda r: r["lam"]):
        if r["share_med"] <= 0.5 * base["share_med"]:
            return {"lam": r["lam"], "met": True}
    return {"lam": max(r["lam"] for r in ok), "met": False}


# ---------------------------------------------------------------- the runs

def _setup():
    os.environ["HF_HUB_OFFLINE"] = "1"
    torch, device = ct._torch()
    model = ct.build(device)
    from trackC_writeup.c9_u2 import head_cores
    for layer in model.gpt_neox.layers:                 # the cores are C10's cores
        want = np.stack(head_cores(layer, "neox", model.config.num_attention_heads))
        got = cores(layer)[2].detach().cpu().numpy()
        if not np.allclose(got, want, rtol=1e-12, atol=1e-15):
            raise X19dRefused("cores() differs from c9_u2.head_cores")
    return torch, device, model


def _batch(rows, i: int, device):
    import torch
    return torch.from_numpy(ct.batch_of(rows, i).astype(np.int64)).to(device, non_blocking=True)


def check(a) -> int:
    torch, device, model = _setup()
    opt, rows = ct.make_opt(model), ct.open_rows(ct.ROOT)
    want = {}
    for line in (A0 / "train_log.jsonl").read_text().splitlines():
        r = json.loads(line)
        if "step" in r:
            want[int(r["step"])] = float(r["loss"])
    fwd = torch.compile(model)
    out = []
    for s in range(1, CHECK_STEPS + 1):
        r = ct.step_once(fwd, opt, _batch(rows, s - 1, device), ct.lr_pythia(s - 1), N_MICRO)
        rel = abs(r["loss"] - want[s]) / want[s]
        out.append({"step": s, "loss": r["loss"], "a0": want[s], "rel": rel})
        print(json.dumps(out[-1]), flush=True)
    ok = all(x["rel"] <= CHECK_TOL for x in out)
    ct._jdump(ROOT / "check.json", {"code": CODE, "c4_train": ct.code_sha(), "tol": CHECK_TOL,
                                    "pass": ok, "steps": out})
    if not ok:
        raise X19dRefused(f"the harness does not reproduce A0 within {CHECK_TOL}")
    return 0


def sweep(a) -> int:
    torch, device, model = _setup()
    opt, rows = ct.make_opt(model), ct.open_rows(ct.ROOT)
    st = torch.load(A0 / "resume.pt", map_location="cpu", weights_only=False)
    start = int(st["step"])
    fwd = torch.compile(model)
    res = []
    for lam in LAMBDAS:
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        losses = []
        for k in range(SWEEP_STEPS):                    # A0's rows 0…15, at A0's rate from `start`
            r = penalised_step(model, fwd, opt, _batch(rows, k, device), ct.lr_pythia(start + k), lam)
            losses.append(r["loss"])
        sh = np.asarray(shares(model))
        res.append({"lam": lam, "share_med": float(np.median(sh)), "share_mean": float(sh.mean()),
                    "loss": float(np.mean(losses[-4:])), "pen_grad_norm": r.get("pen_grad_norm"),
                    "grad_norm": r["grad_norm"]})
        print(json.dumps(res[-1]), flush=True)
    pick = pick_lambda(res)
    ct._jdump(ROOT / "sweep.json", {"code": CODE, "from_step": start, "updates": SWEEP_STEPS,
                                    "rows": res, **pick})
    print(json.dumps(pick), flush=True)
    return 0


def train(a) -> int:
    arm = a.arm
    d = ROOT / arm
    (d / "ckpt").mkdir(parents=True, exist_ok=True)
    tg.refuse_if_marked(d)
    chk = json.loads((ROOT / "check.json").read_text())
    if not (chk["pass"] and chk["code"] == CODE):
        raise X19dRefused("no passing check.json from this code: run `check` first")
    lam = 0.0
    if arm == "Pen":
        sw = json.loads((ROOT / "sweep.json").read_text())
        if sw["code"] != CODE:
            raise X19dRefused("sweep.json is from other code")
        lam = float(sw["lam"])
    torch, device, model = _setup()
    opt, rows = ct.make_opt(model), ct.open_rows(ct.ROOT)
    state, start, losses = d / "resume.pt", 0, []
    log = (d / "train_log.jsonl").open("a")

    def note(rec: dict) -> None:
        log.write(json.dumps(rec) + "\n")  # json-writer: per-update JSONL log
        log.flush()

    def save_state(s: int) -> None:
        tmp = state.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": s, "code": CODE,
                    "losses": losses, "lam": lam}, tmp)
        tmp.replace(state)

    if state.exists():
        st = torch.load(state, map_location=device, weights_only=False)
        if st["code"] != CODE or st["lam"] != lam:
            raise X19dRefused(f"resume state from code {st['code']}, λ {st['lam']}; now {CODE}, {lam}")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        start, losses = int(st["step"]), list(st["losses"])
    else:
        ct._jdump(d / "meta.json", {"design": "trackC_writeup/design-X19d.md", "arm": arm, "code": CODE,
                                    "c4_train": ct.code_sha(), "lam": lam, "n_micro": N_MICRO,
                                    "compile": COMPILE, "until": UNTIL, "control": str(A0),
                                    "device": torch.cuda.get_device_name(0), "torch": torch.__version__})
        if arm == "Pi":
            note({"projected_at": 0, **project(model)})
        p0 = ct.ckpt_dir(ROOT, arm, 0)
        if not p0.exists():
            ct.save_ckpt(model, p0)
        note({"shares_at": 0, "shares": shares(model)})
    note({"segment": {"from": start, "until": UNTIL, "code": CODE,
                      "started": time.strftime("%Y-%m-%dT%H:%M:%S")}})
    for s in ct.SAVE_STEPS:                             # a checkpoint past the resume is from a cut segment
        p = ct.ckpt_dir(ROOT, arm, s)
        if s > start and p.exists():
            import shutil
            shutil.rmtree(p)
    fwd = torch.compile(model)
    t0, last = time.time(), start

    def refuse(bad: int, why: str, at: int) -> None:
        tg.mark_refused(d, first_bad=bad, reason=why, detected=at)
        log.close()
        raise tg.TrainRefused(f"{arm} step {at}: {why}")

    for s in range(start + 1, UNTIL + 1):
        r = penalised_step(model, fwd, opt, _batch(rows, s - 1, device), ct.lr_pythia(s - 1), lam)
        if not math.isfinite(r["loss"]):
            refuse(s, "non-finite loss", s)
        if arm == "Pi":
            try:
                r.update(project(model))
            except X19dRefused as e:
                refuse(s, str(e), s)
        note({"step": s, **r, "wall_s": round(time.time() - t0, 2)})
        losses.append(r["loss"])
        if s in ct.SAVE_STEPS:
            ct.save_ckpt(model, ct.ckpt_dir(ROOT, arm, s))
            sh = shares(model)
            note({"shares_at": s, "shares": sh})
            print(json.dumps({"arm": arm, "saved": s, "share_med": round(float(np.median(sh)), 4),
                              "share_max": round(float(np.max(sh)), 4)}), flush=True)
        if s in ct.SAVE_STEPS or s - last >= a.resume_every or s == UNTIL:
            save_state(s)
            last = s
        if s % DIVERGE_EVERY == 0 or s == UNTIL:
            bad = ct.diverged(losses)
            if bad is not None:
                save_state(s)
                refuse(bad + 1, "diverged", s)
        if s % 10 == 0 or s - start <= 3:
            print(json.dumps({"arm": arm, "step": s, "loss": round(r["loss"], 5),
                              "wall_s": r.get("wall_s", round(time.time() - t0, 2))}), flush=True)
    log.close()
    tg.mark_done(d, UNTIL)
    print(json.dumps({"done": arm, "until": UNTIL, "lam": lam, "wall_s": round(time.time() - t0)}), flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="x19d_train")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    sub.add_parser("sweep")
    q = sub.add_parser("train")
    q.add_argument("--arm", required=True, choices=ARMS)
    q.add_argument("--resume-every", type=int, default=25)
    a = p.parse_args(argv)
    return {"check": check, "sweep": sweep, "train": train}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
