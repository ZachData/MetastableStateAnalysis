"""
trackC_writeup/x19d160.py — X19d at 160m (`design-X19d.md` "The 160m run, frozen"): train `pythia-160m` from seed
0's released init on Pythia's data order, three arms to step 2000:

- **A0**, Pythia's own recipe (C4's harness, `c4_train`, at 160m's rate);
- **Pi**, A0 with every head's OV core projected to a positive semi-definite symmetric part after every update
  and once at step 0 (`x19d_train.project`);
- **PiR**, the sham: the same projection on a fixed random rotation of the core, C' = Rᵀ proj(R C), R one rotation
  (det +1) per head (`tools/math_checks/x19d_rotated_sham.py`).

Parts, in this order:
    check      H1 (step 0 bit-equal), H3 (4 updates' bias signs against the released run), H5 (the sham removes at
               step 0 what Pi removes)
    theta      seconds per update and peak memory at 160m
    controls   the released seeds 0–9's held-out loss (the noise bar), the static projections of released seed 0
               (the planted effect) and the planted null (released seed 0 read as an arm's state)
    gate       the reading rule on the planted null and effect; `train` refuses without it
    train      --arm A0|Pi|PiR, resumable
    probe      induction on every saved state of every arm (CPU)
    read       R0, R1, R2

    python -m trackC_writeup.x19d160 check
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

from core import train_guard as tg
from trackA_force.a1a import REPO
from trackC_writeup import c4_train as ct
from trackC_writeup import x19d_train as x19d

ROOT = REPO / "data" / "trackC" / "x19d" / "m160"
NAME = "EleutherAI/pythia-160m"
HUB_HDD = Path("/run/media/system/HDD_1TB/mets_data/hf/hub")          # seed 0
HUB_STORE = Path("/run/media/system/WDS_500/Mets_hdd_storage/hf/hub")  # seeds 1–9
PEAK, MIN_LR = 6e-4, 6e-5                        # gpt-neox configs/pythia/160M.yml; W and DECAY are c4_train's
ARMS = ("A0", "Pi", "PiR")
UNTIL = 2000
SAVE_STEPS = tuple(s for s in ct.SAVE_STEPS if s <= UNTIL)
N_MICRO = 512
HELD_BATCH = 2                                   # placed: what fits beside 160m on the 3080
SEED_R = 160                                     # the sham's rotations, drawn once
SEEDS = tuple(range(10))
CONTROL_STEPS = (1000, 2000)
STATIC_STEPS = (128, 512, 1000, 2000)
H3_STEPS, H5_TOL = (2, 4), 0.10                  # placed: the two medians within 10 %
SHAM_KEEPS = 0.5                                 # placed: PiR's repulsive share at the horizon ≥ half of A0's
IND_BAR = 0.5                                    # x13f's bar
NULL_TOL = 1e-4                                  # placed: the two loaders' held loss
SHAPE = (12, 768, 12)


class X19d160Refused(RuntimeError):
    pass


CODE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]   # once, at import
DEPS = {"c4_train": ct.code_sha(), "x19d_train": x19d.CODE}            # the step function and the projection, at import


def require_same_code(rec: Mapping, what: str) -> None:
    """A record or resume state must come from this file and from the same step function and projection."""
    if rec.get("code") != CODE or rec.get("deps") != DEPS:
        raise X19d160Refused(f"{what}: code {rec.get('code')} / {rec.get('deps')}; now {CODE} / {DEPS}")


# ---------------------------------------------------------------- pure

def lr160(i: int) -> float:
    """NeoX `AnnealingLR` at iteration ``i`` (0-based) with 160m's peak and floor."""
    if i < 0:
        raise X19d160Refused(f"iteration {i}")
    if i <= ct.W:
        return PEAK * i / ct.W
    return MIN_LR + (PEAK - MIN_LR) / 2 * (math.cos(math.pi * (i - ct.W) / (ct.DECAY - ct.W)) + 1)


def draw_rotation(rng, n: int) -> np.ndarray:
    Q = np.linalg.qr(rng.standard_normal((n, n)))[0]
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def r1(a0: float, pi: float, pir: float, released0: float, seeds: Sequence[float]) -> Dict:
    """The frozen reading of the held-out loss at the horizon. The bar is the larger of the released seeds' range
    and A0's distance from released seed 0 (the harness's gap)."""
    bar = max(max(seeds) - min(seeds), abs(a0 - released0))
    d, dr = pi - a0, pir - a0
    if dr - d > bar:
        label = "sham harder: no reading"
    elif d <= bar:
        label = "no cost larger than the bar"
    elif d - dr > bar:
        label = "costs, and more than the rotated constraint"
    elif dr > bar:
        label = "costs, as a constraint of that size does"
    else:
        label = "costs, not separated from the sham"
    return {"d_pi": d, "d_pir": dr, "bar": bar, "d_pi_over_bar": d / bar, "seed_range": max(seeds) - min(seeds), "gap": abs(a0 - released0),
            "label": label}


def r1_without_sham(a0: float, pi: float, released0: float, seeds: Sequence[float]) -> Dict:
    """R1 when PiR was lost or dropped: the same bar, and no attribution (nothing to set D against)."""
    bar = max(max(seeds) - min(seeds), abs(a0 - released0))
    d = pi - a0
    label = "no cost larger than the bar" if d <= bar else "costs; no sham, so no attribution"
    return {"d_pi": d, "bar": bar, "d_pi_over_bar": d / bar, "seed_range": max(seeds) - min(seeds),
            "gap": abs(a0 - released0), "label": label}


def onset_word(arm: Optional[int], a0: Optional[int]) -> str:
    if arm is None:
        return f"not formed by {UNTIL}"
    if a0 is None:
        return "formed, A0 not"
    return "same step" if arm == a0 else "later" if arm > a0 else "earlier"


def loader_null(arm_side: float, control_side: float, tol: float = NULL_TOL) -> Dict:
    """Planted null: the released state saved and read back the way an arm's state is read, against the same state
    read the way the controls are. A difference here (wrong rows, precision or file) would read as a cost."""
    rel = abs(arm_side - control_side) / control_side
    return {"arm_side": arm_side, "control_side": control_side, "rel": rel, "pass": rel <= tol}


def effect_gate(static_pi: float, static_pir: float, released0: float, seeds: Sequence[float]) -> Dict:
    """Planted effect: the static projection of released seed 0 must read as a cost (the rule can see one)."""
    r = r1(released0, static_pi, static_pir, released0, seeds)
    return {**r, "pass": r["d_pi"] > r["bar"]}


def held_loss(model, rows, device, batch: int = HELD_BATCH) -> float:
    """`c4_train.held_loss` on the same 64 rows, ``batch`` at a time and freeing the logits: at 160m's
    width eight rows do not fit the 10 GB card."""
    import torch
    import torch.nn.functional as F
    lo, hi = ct.HELD_OUT
    x_all = torch.from_numpy(np.asarray(rows[lo:hi]).astype(np.int64)).to(device)
    tot = 0.0
    with torch.no_grad():
        for k in range(0, len(x_all), batch):
            r = x_all[k:k + batch]
            lg = model(input_ids=r[:, :-1]).logits.float()
            tot += float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), r[:, 1:].reshape(-1))) * len(r)
            del lg
    return tot / len(x_all)


def held_of(path: Path, rows, device) -> float:
    """The held-out loss of a saved state: the one reader of an arm's loss."""
    import torch
    from transformers import GPTNeoXForCausalLM
    from core.models import from_pretrained_eager
    m = from_pretrained_eager(GPTNeoXForCausalLM, str(path), torch_dtype=torch.float32).to(device).eval()
    return held_loss(m, rows, device)


# ---------------------------------------------------------------- the model and the sham

def build(device, name: str = NAME, step: int = 0, hub: Path = HUB_HDD, attn: str = "sdpa"):
    import torch
    from transformers import GPTNeoXForCausalLM
    m = GPTNeoXForCausalLM.from_pretrained(name, revision=f"step{step}", cache_dir=str(hub), local_files_only=True,
                                           torch_dtype=torch.float32, attn_implementation=attn).to(device)
    c = m.config
    if (getattr(c, "attention_dropout", 0.0), getattr(c, "hidden_dropout", 0.0)) != (0.0, 0.0):
        raise X19d160Refused(f"dropout {c.attention_dropout}, {c.hidden_dropout}")
    if (c.num_hidden_layers, c.hidden_size, c.num_attention_heads, c.rotary_pct, c.use_parallel_residual,
            c.tie_word_embeddings, c.vocab_size) != (*SHAPE, 0.25, True, False, 50304):
        raise X19d160Refused("not Pythia-160M's config")
    return m


def rotations(model) -> List:
    """Per layer, (H, dh, dh) rotations on the model's device, drawn from (SEED_R, layer, head)."""
    import torch
    H = SHAPE[2]
    dh = SHAPE[1] // H
    dev = next(model.parameters()).device
    return [torch.from_numpy(np.stack([draw_rotation(np.random.default_rng([SEED_R, l, h]), dh)
                                       for h in range(H)])).to(dev) for l in range(SHAPE[0])]


def _negative_part(M):
    import torch
    w, Q = torch.linalg.eigh((M + M.mT) / 2)
    return (Q * torch.clamp(-w, min=0.0).unsqueeze(-2)) @ Q.mT


def removal(model, R=None) -> float:
    """The median over heads of ‖N‖/‖C‖, N the negative part of sym(C) (or of sym(R C))."""
    import torch
    out = []
    with torch.no_grad():
        for li, layer in enumerate(model.gpt_neox.layers):
            C = x19d.cores(layer)[2]
            M = C if R is None else R[li] @ C
            out += (torch.linalg.norm(_negative_part(M), dim=(-2, -1)) / torch.linalg.norm(C, dim=(-2, -1))).tolist()
    return float(np.median(out))


def project_rotated(model, R) -> dict:
    """The sham in place on every head: C' = C + Rᵀ N with N the negative part of sym(R C), with the known answer
    min eig sym(R C') ≥ −1e-6·‖C‖ and the residual bar of `x19d_train.project`."""
    import torch
    removed, moved, worst = [], [], 0.0
    with torch.no_grad():
        for li, layer in enumerate(model.gpt_neox.layers):
            V, O, C = x19d.cores(layer)
            N = _negative_part(R[li] @ C)
            target = R[li].mT @ N
            dO = V.mT @ torch.linalg.solve(V @ V.mT, target)
            nN, nC = torch.linalg.norm(N, dim=(-2, -1)), torch.linalg.norm(C, dim=(-2, -1))
            res = torch.linalg.norm(V @ dO - target, dim=(-2, -1))
            if not bool(torch.all(res <= x19d.K3_RES * nN + 1e-12 * nC)):
                raise X19d160Refused(f"K3 layer {li}: residual {(res / nN.clamp_min(1e-300)).max():.2e}")
            o = layer.attention.dense.weight
            o.add_(dO.permute(1, 0, 2).reshape(o.shape).to(o.dtype))
            M = R[li] @ x19d.cores(layer)[2]
            ratio = torch.linalg.eigvalsh((M + M.mT) / 2)[:, 0] / torch.linalg.norm(M, dim=(-2, -1))
            if not bool(torch.all(ratio >= -x19d.K3_EIG)):
                raise X19d160Refused(f"K3 layer {li}: min eig sym(R C) / ‖C‖ = {ratio.min():.2e}")
            worst = min(worst, float(ratio.min()))
            removed += (nN / nC).tolist()
            moved += (torch.linalg.norm(dO, dim=(-2, -1)) / torch.linalg.norm(O, dim=(-2, -1))).tolist()
    return {"removed_med": float(np.median(removed)), "removed_max": float(np.max(removed)),
            "moved_max": float(np.max(moved)), "min_eig_ratio": worst}


def constraint(arm: str, model, R) -> Optional[dict]:
    return None if arm == "A0" else x19d.project(model) if arm == "Pi" else project_rotated(model, R)


def _torch():
    os.environ["HF_HUB_OFFLINE"] = "1"
    return ct._torch()


def _batch(rows, i: int, device):
    import torch
    return torch.from_numpy(ct.batch_of(rows, i).astype(np.int64)).to(device, non_blocking=True)


def _floating(model) -> Dict[str, np.ndarray]:
    return {k: v.detach().cpu().float().numpy() for k, v in model.state_dict().items() if v.is_floating_point()}


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


# ---------------------------------------------------------------- the known answers

def check(a) -> int:
    torch, device = _torch()
    model = build(device).train()
    from safetensors.numpy import load_file
    snap = HUB_HDD / "models--EleutherAI--pythia-160m"
    rel0_dir = snap / "snapshots" / (snap / "refs" / "step0").read_text().strip()
    ours = _floating(model)
    p0 = ct.ckpt_dir(ROOT, "A0", 0)
    if not p0.exists():
        ct.save_ckpt(model, p0)
    saved = {k: v.astype(np.float32) for k, v in load_file(str(p0 / "model.safetensors")).items()}
    stale = [k for k, v in saved.items() if k not in ours or not np.array_equal(v, ours[k])]
    if stale:                                             # a checkpoint kept from an earlier check is not this build
        raise SystemExit(f"refusing: {p0} is not this build's step 0 ({len(stale)} tensors); move it aside")
    released = {}
    for s in (0, *H3_STEPS):
        m = build("cpu", step=s)
        released[s] = _floating(m)
        del m
    neq = sorted(k for k in set(saved) & set(released[0]) if not np.array_equal(saved[k], released[0][k]))
    h1 = {"tensors": len(set(saved) & set(released[0])), "not_equal": neq, "released_dir": str(rel0_dir),
          "pass": not neq and len(set(saved) & set(released[0])) > 100}
    R = rotations(model)
    pi0, pir0 = removal(model), removal(model, R)
    h5 = {"pi": pi0, "pir": pir0, "rel": abs(pir0 - pi0) / pi0, "pass": abs(pir0 - pi0) / pi0 <= H5_TOL}
    opt, rows = ct.make_opt(model), ct.open_rows(ct.ROOT)
    fwd = torch.compile(model)
    local, losses = {0: ours}, []
    for s in range(1, max(H3_STEPS) + 1):
        losses.append(ct.step_once(fwd, opt, _batch(rows, s - 1, device), lr160(s - 1), N_MICRO)["loss"])
        if s in H3_STEPS:
            local[s] = _floating(model)
    h3 = ct.h3_reading(released, local, H3_STEPS)
    out = {"code": CODE, "deps": DEPS, "h1": h1, "h3": h3, "h5": h5, "losses": losses,
           "pass": bool(h1["pass"] and h3["pass"] and h5["pass"])}
    ct._jdump(ROOT / "check.json", out)
    print(json.dumps({k: out[k] for k in ("h3", "h5", "losses", "pass")}), flush=True)
    if not out["pass"]:
        raise X19d160Refused("a known answer failed (check.json)")
    return 0


def theta(a) -> int:
    torch, device = _torch()
    model = build(device).train()
    opt, rows = ct.make_opt(model), ct.open_rows(ct.ROOT)
    R = rotations(model)
    fwd = torch.compile(model)
    times, extra = [], []
    for i in range(7):
        x = _batch(rows, i, device)
        torch.cuda.synchronize()
        t = time.time()
        ct.step_once(fwd, opt, x, lr160(i), a.n_micro)
        torch.cuda.synchronize()
        times.append(time.time() - t)
    for arm in ("Pi", "PiR"):
        t = time.time()
        constraint(arm, model, R)
        torch.cuda.synchronize()
        extra.append(time.time() - t)
    out = {"code": CODE, "n_micro": a.n_micro, "s_per_update": float(np.mean(times[3:])),
           "s_project": {"Pi": extra[0], "PiR": extra[1]}, "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30,
           "hours_per_arm": UNTIL * float(np.mean(times[3:])) / 3600}
    ct._jdump(ROOT / f"theta_{a.n_micro}.json", out)
    print(json.dumps(out), flush=True)
    return 0


# ---------------------------------------------------------------- the controls (released runs only)

def controls(a) -> int:
    torch, device = _torch()
    rows = ct.open_rows(ct.ROOT)
    path = ROOT / "controls.json"
    rec = _load(path) if path.exists() else {"code": CODE, "deps": DEPS, "seeds": {}, "static": {}}
    require_same_code(rec, str(path))

    def held(m) -> float:
        return held_loss(m.eval(), rows, device)

    for s in CONTROL_STEPS:
        for k in SEEDS:
            key = f"{s}.{k}"
            if key in rec["seeds"]:
                continue
            m = build(device, NAME if k == 0 else f"{NAME}-seed{k}", s, HUB_HDD if k == 0 else HUB_STORE, "eager")
            rec["seeds"][key] = held(m)
            del m
            torch.cuda.empty_cache()
            ct._jdump(path, rec)
            print(f"released seed {k} step {s}: held {rec['seeds'][key]:.4f}", flush=True)
    for s in STATIC_STEPS:
        for arm in ("released", "Pi", "PiR"):
            key = f"{s}.{arm}"
            if key in rec["static"]:
                continue
            m = build(device, step=s, attn="eager")
            info = constraint("A0" if arm == "released" else arm, m, rotations(m))
            rec["static"][key] = {"held": held(m), "removed_med": (info or {}).get("removed_med")}
            del m
            torch.cuda.empty_cache()
            ct._jdump(path, rec)
            print(f"static step {s} {arm}: held {rec['static'][key]['held']:.4f}", flush=True)
    p = ct.ckpt_dir(ROOT, "null", UNTIL)                  # the planted null: released seed 0, as an arm's state
    if not p.exists():
        m = build("cpu", step=UNTIL)
        p.parent.mkdir(parents=True, exist_ok=True)
        ct.save_ckpt(m, p)
        del m
    rec["null"] = held_of(p, rows, device)
    rec["done"] = True
    ct._jdump(path, rec)
    return 0


def seed_losses(rec: dict, step: int) -> List[float]:
    return [rec["seeds"][f"{step}.{k}"] for k in SEEDS]


def gate(a) -> int:
    rec = _load(ROOT / "controls.json")
    require_same_code(rec, "controls.json")
    if not rec.get("done"):
        raise X19d160Refused("controls.json is not finished")
    seeds = seed_losses(rec, UNTIL)
    st = rec["static"]
    out = {"code": CODE, "deps": DEPS, "null": loader_null(rec["null"], rec["seeds"][f"{UNTIL}.0"]),
           "effect": effect_gate(st[f"{UNTIL}.Pi"]["held"], st[f"{UNTIL}.PiR"]["held"],
                                 st[f"{UNTIL}.released"]["held"], seeds)}
    out["pass"] = bool(out["null"]["pass"] and out["effect"]["pass"])
    ct._jdump(ROOT / "gate.json", out)
    print(json.dumps(out), flush=True)
    return 0 if out["pass"] else 1


# ---------------------------------------------------------------- the training

def train(a) -> int:
    arm = a.arm
    d = ROOT / arm
    (d / "ckpt").mkdir(parents=True, exist_ok=True)
    tg.refuse_if_marked(d)
    for name in ("check.json", "gate.json"):
        r = _load(ROOT / name)
        require_same_code(r, name)
        if not r["pass"]:
            raise X19d160Refused(f"{name} did not pass")
    torch, device = _torch()
    model = build(device).train()
    R = rotations(model)
    R_sha = hashlib.sha256(np.stack([r.cpu().numpy() for r in R]).tobytes()).hexdigest()[:12]
    opt, rows = ct.make_opt(model), ct.open_rows(ct.ROOT)
    state, start, losses = d / "resume.pt", 0, []
    log = (d / "train_log.jsonl").open("a")

    def note(rec: dict) -> None:
        log.write(json.dumps(rec) + "\n")  # json-writer: per-update JSONL log
        log.flush()

    def save_state(s: int) -> None:
        tmp = state.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": s, "code": CODE,
                    "deps": DEPS, "losses": losses, "rotations": R_sha}, tmp)
        tmp.replace(state)

    if state.exists():
        # on the CPU, and freed below: a second copy of the state on the card does not fit beside 160m
        st = torch.load(state, map_location="cpu", weights_only=False)
        require_same_code(st, "resume state")
        if st["rotations"] != R_sha:
            raise X19d160Refused("resume state drew other rotations")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        start, losses = int(st["step"]), list(st["losses"])
        del st
    else:
        ct._jdump(d / "meta.json", {"design": "trackC_writeup/design-X19d.md", "arm": arm, "code": CODE,
                                    "deps": DEPS, "rotations": R_sha,
                                    "n_micro": N_MICRO, "until": UNTIL, "device": torch.cuda.get_device_name(0),
                                    "torch": torch.__version__})
        info = constraint(arm, model, R)
        if info:
            note({"projected_at": 0, **info})
        p0 = ct.ckpt_dir(ROOT, arm, 0)
        if not p0.exists():                              # A0's step 0 is `check`'s released init
            ct.save_ckpt(model, p0)
        note({"shares_at": 0, "shares": x19d.shares(model)})
    note({"segment": {"from": start, "until": UNTIL, "code": CODE,
                      "started": time.strftime("%Y-%m-%dT%H:%M:%S")}})
    for s in SAVE_STEPS:                                 # a checkpoint past the resume is from a cut segment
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
        r = ct.step_once(fwd, opt, _batch(rows, s - 1, device), lr160(s - 1), N_MICRO)
        if not math.isfinite(r["loss"]):
            refuse(s, "non-finite loss", s)
        try:
            info = constraint(arm, model, R)
        except (x19d.X19dRefused, X19d160Refused) as e:
            refuse(s, str(e), s)
        note({"step": s, **r, **(info or {}), "wall_s": round(time.time() - t0, 2)})
        losses.append(r["loss"])
        if s in SAVE_STEPS:
            ct.save_ckpt(model, ct.ckpt_dir(ROOT, arm, s))
            sh = x19d.shares(model)
            note({"shares_at": s, "shares": sh})
            print(json.dumps({"arm": arm, "saved": s, "share_med": round(float(np.median(sh)), 4)}), flush=True)
        if s in SAVE_STEPS or s - last >= a.resume_every or s == UNTIL:
            save_state(s)
            last = s
        if s % x19d.DIVERGE_EVERY == 0 or s == UNTIL:
            bad = ct.diverged(losses)
            if bad is not None:
                save_state(s)
                refuse(bad + 1, "diverged", s)
        if s % 10 == 0 or s - start <= 3:
            print(json.dumps({"arm": arm, "step": s, "loss": round(r["loss"], 5),
                              "wall_s": round(time.time() - t0, 2)}), flush=True)
    log.close()
    tg.mark_done(d, UNTIL)
    print(json.dumps({"done": arm, "until": UNTIL, "wall_s": round(time.time() - t0)}), flush=True)
    return 0


# ---------------------------------------------------------------- the readouts

def probe(a) -> int:
    """Induction (x13f's probe, max over heads) and the held-out loss on every saved state, CPU."""
    from trackC_writeup import x13f
    import torch
    batches = x13f.batches()
    rows = ct.open_rows(ct.ROOT)
    for arm in ARMS:
        path = ROOT / f"probe_{arm}.json"
        rec = _load(path) if path.exists() else {"code": CODE, "x13f": x13f.code_sha(), "states": {}}
        if rec["code"] != CODE or rec["x13f"] != x13f.code_sha():
            raise X19d160Refused(f"{path} was made by other code")
        for s in SAVE_STEPS:
            ck = ct.ckpt_dir(ROOT, arm, s)
            if str(s) in rec["states"] or not (ck / "model.safetensors").exists():
                continue
            r = x13f.measure(ck, *batches)
            row = {"ind": float(np.max(r["ind"])), "prev": float(np.max(r["prev"])), "copy_gain": r["l1"] - r["l2"]}
            if s in CONTROL_STEPS:
                row["held"] = held_of(ck, rows, "cuda" if torch.cuda.is_available() else "cpu")
            rec["states"][str(s)] = row
            ct._jdump(path, rec)
            print(arm, s, json.dumps(row), flush=True)
    return 0


def lost_arms(dropped: Sequence[str]) -> Dict[str, str]:
    """Why an arm has no horizon: a refusal marker (diverged, non-finite, a projection refused), or dropped by name.
    An arm that is merely unfinished is neither, and `read` refuses it."""
    out = {}
    for arm in ARMS:
        r = tg.refusal(ROOT / arm)
        if arm in dropped:
            out[arm] = "dropped"
        elif r is not None:
            out[arm] = f"refused from update {r['first_bad']}: {r['reason']}"
    return out


def read(a) -> int:
    from trackC_writeup import x13f
    ctl = _load(ROOT / "controls.json")
    require_same_code(ctl, "controls.json")
    lost = lost_arms(getattr(a, "without", None) or ())
    if "A0" in lost:
        raise X19d160Refused(f"no control, nothing to read: A0 {lost['A0']}")
    out = {"code": CODE, "lost": lost, "arms": {}}
    for arm in ARMS:
        path = ROOT / f"probe_{arm}.json"
        probe_rec = _load(path) if path.exists() else {"code": CODE, "states": {}}
        if probe_rec["code"] != CODE:
            raise X19d160Refused(f"probe_{arm}.json is from other code")
        st = {int(k): v for k, v in probe_rec["states"].items()}
        if arm in lost:                                   # description only: the states it did reach
            out["arms"][arm] = {"held": {str(s): st[s]["held"] for s in CONTROL_STEPS if s in st},
                                "last_state": max(st, default=None)}
            continue
        if not (ROOT / arm / "done.json").exists() or UNTIL not in st:
            raise X19d160Refused(f"{arm} has not reached {UNTIL} (nor been refused; --without {arm} drops it)")
        require_same_code(_load(ROOT / arm / "meta.json"), f"{arm}/meta.json")   # the arms ran the same step code
        lines = [json.loads(x) for x in (ROOT / arm / "train_log.jsonl").read_text().splitlines()]
        share = {r["shares_at"]: float(np.median(r["shares"])) for r in lines if "shares_at" in r}
        out["arms"][arm] = {"held": {str(s): st[s]["held"] for s in CONTROL_STEPS},
                            "onset": x13f.formed({s: v["ind"] for s, v in st.items()}, IND_BAR),
                            "share_med": share[UNTIL]}
        removed = [r["removed_med"] for r in lines if r.get("step", 0) > 100 and "removed_med" in r]
        if removed:                                       # R3: how much the constraint still removes per update
            out["arms"][arm]["removed_med_after_100"] = float(np.median(removed))
    A = out["arms"]
    rel0 = ctl["static"][f"{UNTIL}.released"]["held"]
    seeds = seed_losses(ctl, UNTIL)
    h4 = abs(A["A0"]["held"]["1000"] - ctl["seeds"]["1000.0"]) / ctl["seeds"]["1000.0"]
    out["h4"] = {"rel_diff": h4, "pass": h4 <= ct.H4_TOL}
    out["r0"] = {f"{arm.lower()}_share": A[arm].get("share_med") for arm in ARMS}
    out["r0"]["sham_keeps_the_sign"] = (None if "PiR" in lost
                                        else A["PiR"]["share_med"] >= SHAM_KEEPS * A["A0"]["share_med"])
    a0 = A["A0"]["held"][str(UNTIL)]
    if "Pi" in lost:
        res = {"label": f"no reading: Pi did not reach {UNTIL} ({lost['Pi']})"}
        if "PiR" not in lost:
            res["d_pir"] = A["PiR"]["held"][str(UNTIL)] - a0
    elif "PiR" in lost:
        res = r1_without_sham(a0, A["Pi"]["held"][str(UNTIL)], rel0, seeds)
    else:
        res = r1(a0, A["Pi"]["held"][str(UNTIL)], A["PiR"]["held"][str(UNTIL)], rel0, seeds)
        if not out["r0"]["sham_keeps_the_sign"] and res["label"].startswith("costs"):
            res = {**res, "label": f"costs; the sham removed the sign too, so no attribution ({res['label']} as computed)"}
    if not out["h4"]["pass"]:
        res = {**res, "label": f"refused: A0 is not the released run at 1000 ({res['label']} as computed)"}
    out["r1"] = res
    out["r2"] = {arm: lost[arm] if arm in lost else onset_word(A[arm]["onset"], A["A0"]["onset"])
                 for arm in ("Pi", "PiR")}
    ct._jdump(ROOT / "reading.json", out)
    print(json.dumps(out, indent=1), flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="x19d160")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("check", "controls", "gate", "probe"):
        sub.add_parser(name)
    sub.add_parser("read").add_argument("--without", action="append", choices=("Pi", "PiR"),
                                        help="an arm the user dropped; a refused arm needs no flag")
    q = sub.add_parser("theta")
    q.add_argument("--n-micro", type=int, default=N_MICRO)
    q = sub.add_parser("train")
    q.add_argument("--arm", required=True, choices=ARMS)
    q.add_argument("--resume-every", type=int, default=25)
    a = p.parse_args(argv)
    return {"check": check, "theta": theta, "controls": controls, "gate": gate, "train": train, "probe": probe,
            "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
