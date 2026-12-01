"""
trackC_writeup/c8pm_train.py — C8′ (m)'s replicate BKR (`design-C8pm.md` D5 (b), the user's, 2026-11-30):
B_K↑'s recipe from A0's 256 (the same init, moments, factor ``C_UP`` over 257–272, then the peak), on
**another data order**. Pushed, with its check, before any BKR checkpoint exists.

**The data order** (``order``): B_K↑ read C4's iterations 256–383 in order (``c4_train.batch_of``).
BKR reads the same 128 × 1024 rows, permuted with seed ``SEED_ORDER``; update s takes the s − 256th
block of 1024 (sorted within the block, for the memmap: the loss is a mean over the batch). So the
order and the batch composition change; the rows before 256, the init and the rate do not. It trains
to ``UNTIL_R`` = 352, the last state (m) reads, so at 352 it has seen 96 of the window's 128 blocks.

**The hook lives here, not in ``c4_train``** (the design said ``c4_train``): editing that file moves
``c4_train.code_sha()``, which eight modules record in, or check against, existing runs' metadata.

**The hook's check** (``check_hook``, run by ``train`` before any update and written to ``hook.json``):
1. the permutation is a bijection of the window's rows (same rows, nothing added or dropped);
2. with the identity order the hook returns ``c4_train.batch_of``'s batch for every iteration of the
   window (the indexing is B_K↑'s);
3. no BKR batch equals B_K↑'s at the same update; the per-batch overlap (rows shared with B_K↑'s
   batch) is reported, ≈ 1024 / 128 = 8 expected.

``hcheck`` (after training, beside, not a gate): BKR's drift at 272 from A0's 256, next to B_K↑'s
(``c8ph_rules.INC_UP``); a data order should move it little.

    bash <hdd>/c8p/m_bkr.sh        # python -m trackC_writeup.c8pm_train train; then hcheck --out …
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from trackA_force.a1a import REPO
from trackC_writeup import c4_train as ct
from trackC_writeup import c8ph_rules as rh
from trackC_writeup import c8pm_rules as rm

ROOT = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8p/m")
ARM = "BKR"
SEED_ORDER = 1                                  # placed; any seed ≠ the identity would do
WINDOW = (rh.BRANCH_FROM, rh.UNTIL)             # iterations 256 .. 383, B_K↑'s post-branch rows
UNTIL_R = max(rm.states(ARM))                   # 352
SAVES = (rh.UP_AT,) + tuple(rm.states(ARM))     # 272 (hcheck) and the six read states


class C8pmTrainRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8pm_train.py").read_bytes()).hexdigest()[:12]


def codes() -> dict:
    from trackC_writeup import c8_causal as cc8
    return {"c8pm_train": code_sha(), "c8pm_rules": rm.code_sha(), "c8ph_rules": rh.code_sha(),
            "c8_causal": cc8.code_sha(), "c4_train": ct.code_sha()}


def arm_dir(root: Path = ROOT) -> Path:
    return Path(root).resolve() / ARM


def ckpt(root: Path, s: int) -> Path:
    return arm_dir(root) / "ckpt" / f"step{s}"


# ---------------------------------------------------------------- the hook (pure)

def order(seed: Optional[int] = SEED_ORDER, window=WINDOW, batch: int = ct.BATCH) -> np.ndarray:
    """Row indices of the window, in BKR's order (``seed=None``: B_K↑'s own order)."""
    lo, hi = window[0] * batch, window[1] * batch
    idx = np.arange(lo, hi, dtype=np.int64)
    return idx if seed is None else np.random.default_rng(seed).permutation(idx)


def batch_rows(perm: np.ndarray, i: int, window=WINDOW, batch: int = ct.BATCH) -> np.ndarray:
    """The row indices iteration ``i`` reads (0-based; checkpoint i + 1 holds it), sorted."""
    if not window[0] <= i < window[1]:
        raise C8pmTrainRefused(f"iteration {i} outside the window {window}")
    j = i - window[0]
    return np.sort(perm[j * batch:(j + 1) * batch])


def batch_of(rows: np.ndarray, perm: np.ndarray, i: int, window=WINDOW, batch: int = ct.BATCH) -> np.ndarray:
    return np.asarray(rows[batch_rows(perm, i, window, batch)])


def check_hook(rows: np.ndarray, perm: np.ndarray, window=WINDOW, batch: int = ct.BATCH,
               ref_batch=ct.batch_of) -> dict:
    """The three checks of the docstring; refuses on the first two failing, or any identical batch."""
    lo, hi = window[0] * batch, window[1] * batch
    if len(perm) != hi - lo or not np.array_equal(np.sort(perm), np.arange(lo, hi)):
        raise C8pmTrainRefused("the order is not a permutation of the window's rows")
    ident = order(None, window, batch)
    for i in range(*window):
        if not np.array_equal(batch_of(rows, ident, i, window, batch), ref_batch(rows, i)):
            raise C8pmTrainRefused(f"identity order differs from c4_train.batch_of at iteration {i}")
    overlap = [int(np.intersect1d(batch_rows(perm, i, window, batch), batch_rows(ident, i, window, batch)).size)
               for i in range(*window)]
    if max(overlap) == batch:
        raise C8pmTrainRefused(f"a BKR batch equals B_K↑'s at iteration {window[0] + int(np.argmax(overlap))}")
    return {"window": list(window), "batch": batch, "bijection": True, "identity_is_batch_of": True,
            "overlap_mean": float(np.mean(overlap)), "overlap_max": int(max(overlap)),
            "overlap_expected": batch * batch / (hi - lo),
            "perm_sha256": hashlib.sha256(perm.astype("<i8").tobytes()).hexdigest()[:12]}


# ---------------------------------------------------------------- train

def train(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from trackC_writeup import c8_causal as cc8
    from trackC_writeup import c8p
    from trackC_writeup import c8ph
    from trackC_writeup import c4pdf_train as pt
    c8ph.check_inputs()                                       # C_UP is U3's accepted factor
    c, upto = rh.C_UP, a.until or UNTIL_R
    if upto > UNTIL_R:
        raise C8pmTrainRefused(f"BKR is read to {UNTIL_R}")
    torch, device = ct._torch()
    import transformers
    d = arm_dir(Path(a.root))
    (d / "ckpt").mkdir(parents=True, exist_ok=True)
    rows = ct.open_rows(ct.ROOT)
    perm = order()
    hook = check_hook(rows, perm)
    ct._jdump(d / "hook.json", {"code": codes(), "seed": SEED_ORDER, **hook})
    print(json.dumps({"hook": "pass", **hook}), flush=True)
    model, opt, s0 = cc8._init_state("BKup", device, d)        # A0's 256 + rebuilt moments, step-checked
    cs = codes()
    state, start = d / "resume.pt", s0
    if state.exists():
        r0 = torch.load(state, map_location=device, weights_only=False)
        if r0["code"] != cs:
            raise C8pmTrainRefused(f"resume state from code {r0['code']}, now {cs}")
        model.load_state_dict(r0["model"])
        opt.load_state_dict(r0["opt"])
        start = int(r0["step"])
    if upto <= start:
        print(json.dumps({"arm": ARM, "resume_step": start, "nothing_to_train": True}))
        return 0
    meta_p = d / "meta.json"
    if meta_p.exists():
        m0 = json.loads(meta_p.read_text())
        if m0["n_micro"] != a.n_micro or m0["compile"] != a.compile or m0["seed_order"] != SEED_ORDER:
            raise C8pmTrainRefused(f"BKR began with n_micro {m0['n_micro']}, compile {m0['compile']}, "
                                   f"seed {m0['seed_order']}")
    else:
        ct._jdump(meta_p, {"design": "trackC_writeup/design-C8pm.md", "arm": ARM, "code": cs, "factor": c,
                           "seed_order": SEED_ORDER, "perm_sha256": hook["perm_sha256"],
                           "n_micro": a.n_micro, "compile": a.compile, "attn": "sdpa",
                           "amp": "bf16 autocast, float32 master", "tf32": False,
                           "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
                           "transformers": transformers.__version__,
                           "init": ["A0", rh.BRANCH_FROM, "moments as B_K (c4pdf_bk._moments)"],
                           "rate": f"{c} x peak for {rh.BRANCH_FROM + 1}-{rh.UP_AT}, then peak",
                           "data": f"B_K↑'s iterations {WINDOW[0]}-{WINDOW[1] - 1}, rows permuted (seed {SEED_ORDER})",
                           "saves": list(SAVES)})
    fwd = torch.compile(model) if a.compile else model
    log = (d / "train_log.jsonl").open("a")
    log.write(json.dumps({"segment": {"from": start, "until": upto, "code": cs,
                                      "started": time.strftime("%Y-%m-%dT%H:%M:%S")}}) + "\n")
    c8p._drop_orphans(d, start, SAVES, log)
    if start == s0 and not (d / "ckpt" / f"step{s0}").exists():
        ct.save_ckpt(model, d / "ckpt" / f"step{s0}")
    t0, last, losses = time.time(), start, []

    def save_state(s):
        tmp = state.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": s, "code": cs}, tmp)
        tmp.replace(state)
    for s in range(start + 1, upto + 1):
        x = torch.from_numpy(batch_of(rows, perm, s - 1).astype(np.int64)).to(device, non_blocking=True)
        r = ct.step_once(fwd, opt, x, rh.rate_factor(s, c) * ct.PEAK, a.n_micro)
        if not math.isfinite(r["loss"]):
            raise C8pmTrainRefused(f"BKR step {s}: loss {r['loss']}")
        r = {"step": s, **r, "wall_s": round(time.time() - t0, 2)}
        log.write(json.dumps(r) + "\n")
        log.flush()
        losses.append(r["loss"])
        if s in SAVES:
            ct.save_ckpt(model, d / "ckpt" / f"step{s}")
        if s in SAVES or s - last >= a.resume_every or s == upto:
            save_state(s)
            last = s
        if s % pt.DIVERGE_EVERY == 0 or s == upto:
            dv = ct.diverged(losses)
            if dv is not None:
                save_state(s)
                log.close()
                raise C8pmTrainRefused(f"BKR diverged at update {dv} of this segment: stopped at {s}")
        if s % 10 == 0 or s == upto or s - s0 <= 2:
            print(json.dumps({"arm": ARM, "step": s, "lr": r["lr"]}), flush=True)   # no loss printed (unread)
    log.close()
    print(json.dumps({"done": ARM, "until": upto, "wall_s": round(time.time() - t0)}), flush=True)
    return 0


def hcheck(a) -> int:
    """Beside: BKR's drift at 272 from A0's 256, next to B_K↑'s (not a gate)."""
    from trackC_writeup import c8_causal as cc8
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    dr = cc8.drift(ckpt(Path(a.root), rh.UP_AT), cc8._a0_256())
    rec = {"code": codes(), "drift_272_BKR": dr, "drift_272_BKup": rh.INC_UP,
           "rel_diff": (dr - rh.INC_UP) / rh.INC_UP, "hook": json.loads((arm_dir(Path(a.root)) / "hook.json").read_text())}
    ct._jdump(out / "hcheck_BKR.json", rec)
    print(json.dumps({k: rec[k] for k in ("drift_272_BKR", "drift_272_BKup", "rel_diff")}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="c8pm_train")
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("train")
    q.add_argument("--root", default=str(ROOT))
    q.add_argument("--n-micro", type=int, default=512)
    q.add_argument("--no-compile", dest="compile", action="store_false")
    q.add_argument("--until", type=int)
    q.add_argument("--resume-every", type=int, default=25)
    q = sub.add_parser("hcheck")
    q.add_argument("--out", required=True)
    q.add_argument("--root", default=str(ROOT))
    a = p.parse_args(argv)
    return {"train": train, "hcheck": hcheck}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
