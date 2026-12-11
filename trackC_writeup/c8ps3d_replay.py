"""
trackC_writeup/c8ps3d_replay.py — C8′ (s3d) (`design-C8ps3d.md`): the direction of XA's turned step.

Replays E (A0's 256 weights, B_K's 256 Adam state) and XA_3 (the same weights, T288_3's 288 state) over
updates 257–272 at 1.58 × peak with BK_3's recipe, keeping each update's Δw (all parameters, float32 on
the CPU), and reads the per-update cosines the design names. Nothing is trained past 272; nothing is
saved but the record. Pushed, with its tests, before any update.

    S3D_MEM_FRACTION=0.9 METS_DATA=<main>/data python -m trackC_writeup.c8ps3d_replay run   # ≈ 30 GPU-min, alone, after S4′ U2's queue
    METS_DATA=<main>/data python -m trackC_writeup.c8ps3d_replay beside                       # CPU, stored files

GPU sharing: refuses to start below ``FREE_MIN_GB`` free on the device and caps its own memory at
``MEM_FRACTION`` (env ``S3D_MEM_FRACTION``), so an out-of-memory error lands here, not in S4′ U2's queue.
Its launcher (`Mets_hdd_storage/c8p/s3d_run.sh`) pauses S4′'s trainer (SIGSTOP) while it runs and
resumes it on exit, after waiting for no S4′ reader cells to be running.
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

from trackA_force.a1a import REPO

DATA = Path(os.environ.get("METS_DATA", str(REPO / "data")))
OUT = DATA / "trackC" / "c8p" / "2026-12-10-s3d"
HDD = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8p")
STORED = {"RE": HDD / "p" / "BKd158_3", "RX": HDD / "s3v" / "XA_3"}
START_AS = {"RE": "T288_3", "RX": "XA_3"}      # c8ps3v_train._start_state's run: T288_3 = A0's 256 + B_K's 256
FIRST, LAST, FACTOR = 257, 272, 1.58
K1_TOL, K2_TOL, K3_TOL, C272_STORED = 1e-6, 0.01, 0.03, 0.646   # K2: 10× E's stored re-run gap (design)
RECOVER = 0.1                                  # placed, not calibrated (design)
FREE_MIN_GB, MEM_FRACTION = 3.5, float(os.environ.get("S3D_MEM_FRACTION", "0.36"))   # 3.5: refused at 4.5 with 3.8 free (14:25)


class C8ps3dRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8ps3d_replay.py").read_bytes()).hexdigest()[:12]


def cos(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0 or nb == 0:
        raise C8ps3dRefused("cosine of a zero vector")
    return float(a @ b / (na * nb))


def adam_direction(m: np.ndarray, v: np.ndarray, step: int, betas=(0.9, 0.95), eps: float = 1e-8) -> np.ndarray:
    """d = −m̂ / (√v̂ + ε), bias-corrected at ``step``: the step a stored Adam state alone points along
    (weight decay left out)."""
    b1, b2 = betas
    mh = np.asarray(m, dtype=np.float64) / (1 - b1 ** step)
    vh = np.asarray(v, dtype=np.float64) / (1 - b2 ** step)
    return -mh / (np.sqrt(vh) + eps)


def label(c_xm0: float, c_xe0: float, c_em0: float, c_xe: Sequence[float]) -> Dict:
    """The design's fixed reading: momentum-led iff c_Xm(257) > c_XE(257) and > c_Em(257); recovering iff
    mean c_XE over the last four updates exceeds the first four's by more than ``RECOVER``."""
    if len(c_xe) != LAST - FIRST + 1:
        raise C8ps3dRefused(f"{len(c_xe)} updates, not {LAST - FIRST + 1}")
    led = bool(c_xm0 > c_xe0 and c_xm0 > c_em0)
    rise = float(np.mean(c_xe[-4:]) - np.mean(c_xe[:4]))
    rec = bool(rise > RECOVER)
    lab = ("momentum-led, recovering" if rec else "momentum-led, not recovering") if led else "not momentum-led"
    return {"label": lab, "momentum_led": led, "recovering": rec, "c_xe_rise_last4_minus_first4": rise}


def _masks(names_sizes):
    mlp, att = [], []
    for n, k in names_sizes:
        mlp.append(np.full(k, ".mlp." in n))
        att.append(np.full(k, ".attention." in n))
    return np.concatenate(mlp), np.concatenate(att)


def _flat(model):
    import torch
    return torch.cat([p.detach().reshape(-1).float() for p in model.parameters()])


def _stored_loss(run: str, step: int) -> float:
    for line in (STORED[run] / "train_log.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("step") == step:
            return float(r["loss"])
    raise C8ps3dRefused(f"{run}: no stored loss at {step}")


def _stored_flat(run: str, names) -> np.ndarray:
    from safetensors.numpy import load_file
    sd = load_file(str(STORED[run] / "ckpt" / f"step{LAST}" / "model.safetensors"))
    miss = [n for n in names if n not in sd]
    if miss:
        raise C8ps3dRefused(f"{run}'s step{LAST}: missing {miss[:3]}")
    return np.concatenate([sd[n].reshape(-1).astype(np.float32) for n in names])


def n_micro(rec: Dict) -> int:
    """The recipe's n_micro unless ``S3D_N_MICRO`` overrides it: 1024 (one row a micro-batch) fits beside
    S4′'s paused trainer where 512 ran out of memory (14:27, before any update). The same mean
    gradient (equal micro-batches); only the rounding differs, which K2 measures."""
    n = int(os.environ.get("S3D_N_MICRO", rec["base_n_micro"]))
    if n not in (rec["base_n_micro"], 2 * rec["base_n_micro"]):
        raise C8ps3dRefused(f"n_micro {n}: the recipe's {rec['base_n_micro']} or twice it only")
    return n


def replay(run: str, a, d288_out: Optional[list] = None) -> Dict:
    """One replay; returns its per-update Δw (CPU float32), its first loss, w256 and w272."""
    import torch
    from trackC_writeup import c4_train as ct
    from trackC_writeup import c8pm_train as mt
    from trackC_writeup import c8ps3v_train as v
    rec = v.check_recipe(START_AS[run])
    torch_, device = ct._torch()
    rows = ct.open_rows(ct.ROOT)
    perm = mt.order(v.SEED_ORDER)
    hook = mt.check_hook(rows, perm)
    if hook["perm_sha256"] != rec["base_perm_sha256"]:
        raise C8ps3dRefused(f"order {hook['perm_sha256']} is not BK_3's")
    model, opt, swap = v._start_state(START_AS[run], device, v.ROOT)
    names = [n for n, _ in model.named_parameters()]
    sizes = [(n, p.numel()) for n, p in model.named_parameters()]
    if d288_out is not None:                       # RX: the carried 288 state's own direction, before any update
        parts = []
        for p in model.parameters():
            st = opt.state[p]
            parts.append(adam_direction(st["exp_avg"].detach().cpu().numpy().reshape(-1),
                                        st["exp_avg_sq"].detach().cpu().numpy().reshape(-1),
                                        int(float(st["step"])), ct.BETAS, ct.EPS))
        d288_out.append(np.concatenate(parts))
    fwd = torch.compile(model) if rec["base_compile"] else model
    w0 = _flat(model)
    w256 = w0.cpu().numpy().copy()
    deltas, losses = [], []
    t0 = time.time()
    for s in range(FIRST, LAST + 1):
        x = torch.from_numpy(mt.batch_of(rows, perm, s - 1).astype(np.int64)).to(device, non_blocking=True)
        r = ct.step_once(fwd, opt, x, FACTOR * ct.PEAK, n_micro(rec))
        if not math.isfinite(r["loss"]):
            raise C8ps3dRefused(f"{run} update {s}: loss {r['loss']}")
        w1 = _flat(model)
        deltas.append((w1 - w0).cpu().numpy())
        w0 = w1
        losses.append(r["loss"])
        print(json.dumps({"run": run, "step": s, "wall_s": round(time.time() - t0)}), flush=True)
    out = {"n_micro": n_micro(rec), "deltas": deltas, "losses": losses, "w256": w256, "w272": w0.cpu().numpy(), "names": names,
           "sizes": sizes, "swap": swap.get("swap")}
    del model, opt, fwd
    torch.cuda.empty_cache()
    return out


def run(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from core.records import write_record
    free, total = torch.cuda.mem_get_info()
    if free / 2 ** 30 < FREE_MIN_GB:
        raise C8ps3dRefused(f"{free / 2 ** 30:.1f} GB free on the GPU, below {FREE_MIN_GB}: S4′'s queue first")
    torch.cuda.set_per_process_memory_fraction(MEM_FRACTION)
    E = replay("RE", a)
    d = []
    X = replay("RX", a, d)
    d288 = d[0]
    if E["names"] != X["names"]:
        raise C8ps3dRefused("the two replays' parameters differ")
    k1 = {r: {"replay": R["losses"][0], "stored": _stored_loss(r, FIRST)} for r, R in (("RE", E), ("RX", X))}
    for r in k1:
        k1[r]["rel"] = abs(k1[r]["replay"] - k1[r]["stored"]) / abs(k1[r]["stored"])
    if np.abs(E["w256"] - X["w256"]).max() != 0:
        raise C8ps3dRefused("the replays do not share 256's weights")
    k2 = {}
    for r, R in (("RE", E), ("RX", X)):
        st = _stored_flat(r, R["names"])
        k2[r] = float(np.linalg.norm(R["w272"].astype(np.float64) - st) / np.linalg.norm(st.astype(np.float64) - R["w256"]))
    mlp, att = _masks(E["sizes"])
    rows: List[Dict] = []
    cx, ce = np.zeros_like(E["w256"], dtype=np.float64), np.zeros_like(E["w256"], dtype=np.float64)
    for i, s in enumerate(range(FIRST, LAST + 1)):
        dx, de = X["deltas"][i], E["deltas"][i]
        cx += dx
        ce += de
        rows.append({"step": s, "c_XE": cos(dx, de), "c_Xm": cos(dx, d288), "c_Em": cos(de, d288),
                     "r": float(np.linalg.norm(dx.astype(np.float64)) / np.linalg.norm(de.astype(np.float64))),
                     "C": cos(cx, ce), "c_XE_mlp": cos(dx[mlp], de[mlp]), "c_XE_attn": cos(dx[att], de[att])})
    c272 = rows[-1]["C"]
    k3 = {"C272": c272, "stored": C272_STORED, "err": abs(c272 - C272_STORED)}
    known = {"K1": k1, "K2": k2, "K3": k3,
             "pass": bool(all(v["rel"] <= K1_TOL for v in k1.values()) and all(x <= K2_TOL for x in k2.values())
                          and k3["err"] <= K3_TOL)}
    lab = label(rows[0]["c_Xm"], rows[0]["c_XE"], rows[0]["c_Em"], [r["c_XE"] for r in rows])
    res = {"design": "trackC_writeup/design-C8ps3d.md", "code": code_sha(), "known": known,
           "n_micro": {"RE": E["n_micro"], "RX": X["n_micro"]}, "mem_fraction": MEM_FRACTION,
           "reading": lab if known["pass"] else {"label": "refused: a known answer failed"},
           "per_update": rows, "c_XE": [r["c_XE"] for r in rows], "swap": X["swap"],
           "losses": {"RE": E["losses"], "RX": X["losses"]}}
    write_record(OUT / "read.json", res, require=["c_XE"])
    print(json.dumps({"known": known, "reading": res["reading"]}, indent=1))
    return 0 if known["pass"] else 1


def beside(a) -> int:
    """The design's B1–B4 from stored files (CPU, no update): whole-window 256 → 272 cosines against
    T288_3's carried direction d₂₈₈ and against its 256 → 288 path."""
    import torch
    from safetensors.numpy import load_file
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    from core.records import write_record
    from trackC_writeup import c4_train as ct
    t288 = HDD / "s3v" / "T288_3"
    named = list(GPTNeoXForCausalLM(GPTNeoXConfig.from_pretrained(str(t288 / "ckpt" / "step256"))).named_parameters())
    shapes = {n: tuple(p.shape) for n, p in named}
    names = [n for n, p in named if ct.decays(n, p)] + [n for n, p in named if not ct.decays(n, p)]
    o = torch.load(t288 / "state288.pt", map_location="cpu", weights_only=False)["opt"]
    idx = o["param_groups"][0]["params"] + o["param_groups"][1]["params"]
    if not len(idx) == len(names) == len(o["state"]):
        raise C8ps3dRefused("state288's optimiser does not map onto make_opt's groups")
    d, steps = {}, set()
    for i, n in zip(idx, names):
        st = o["state"][i]
        if tuple(st["exp_avg"].shape) != shapes[n]:
            raise C8ps3dRefused(f"{n}: state shape {tuple(st['exp_avg'].shape)}")
        steps.add(int(float(st["step"])))
        d[n] = adam_direction(st["exp_avg"].numpy().ravel(), st["exp_avg_sq"].numpy().ravel(),
                              int(float(st["step"])), ct.BETAS, ct.EPS)
    if steps != {288}:
        raise C8ps3dRefused(f"state288 at steps {steps}")
    order = [n for n, _ in named]

    def flat(p: Path) -> np.ndarray:
        sd = load_file(str(p / "model.safetensors"))
        return np.concatenate([sd[n].astype(np.float64).ravel() for n in order])
    D = np.concatenate([d[n] for n in order])
    w256 = flat(STORED["RE"] / "ckpt" / "step256")
    for r in (t288, STORED["RX"]):
        if not np.array_equal(w256, flat(r / "ckpt" / "step256")):
            raise C8ps3dRefused(f"{r.name}'s 256 differs from E's")
    xa = flat(STORED["RX"] / "ckpt" / f"step{LAST}") - w256
    e = flat(STORED["RE"] / "ckpt" / f"step{LAST}") - w256
    t = flat(t288 / "ckpt" / "step288") - w256
    res = {"design": "trackC_writeup/design-C8ps3d.md 'Beside, from stored files'", "code": code_sha(),
           "B1_XA_vs_d288": cos(xa, D), "B2_E_vs_d288": cos(e, D), "B3_XA_vs_T288_path": cos(xa, t),
           "B4_E_vs_T288_path": cos(e, t), "C272_XA_vs_E": cos(xa, e), "d288_vs_T288_path": cos(D, t)}
    write_record(OUT / "beside.json", res, require=["B1_XA_vs_d288", "B2_E_vs_d288"])
    print(json.dumps(res, indent=1))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("cmd", choices=("run", "beside"))
    a = ap.parse_args(argv)
    return {"run": run, "beside": beside}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
