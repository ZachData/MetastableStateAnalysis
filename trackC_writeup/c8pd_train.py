"""
trackC_writeup/c8pd_train.py — C8′ (d): F⅒ continued 1000 → 4000 (`design-C8pd.md`, frozen 2026-12-21 by Claude,
delegated).

One arm, **Ft4**: F⅒'s own `resume.pt` at 1000 (`c4pdf_train` arm `Ft`, read-only), trained flat at 0.1 × the peak on
C4's batches (update s reads `c4_train.batch_of(rows, s − 1)`), C4's recipe called unchanged (`c4_train.step_once`,
`make_opt`, `build`, `save_ckpt`). States on grid E. The guards are `core/train_guard.py`'s: a refused run stays
refused, and `done.json` covers only a clean finish. The divergence window starts with F⅒'s logged losses 1–1000 and
is kept in the resume state (the guard's note: a window per segment misses a divergence across a resume).

**K1** (`k1`, run first by `train`): the resume is at 1000; its weights equal F⅒'s saved state at 1000 bit for bit;
its code dict is F⅒'s `meta.json` code. **K2**: the row hashes of C4's batches 1000, 1001 and 3999 (`hook.json`).

    python -m trackC_writeup.c8pd_train train        # ≈ 12 GPU-h (3000 updates at ≈ 14 s)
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

from core import train_guard as tg
from trackA_force.a1a import REPO
from trackC_writeup import c4_train as ct

FT = ct.HDD / "c4pdf" / "Ft"                      # F⅒'s arm (c4pdf_train.ROOT / "Ft"); read only
ROOT = Path("/run/media/system/WDS_500/mets_ckpt/c8pd")
ARM = "Ft4"
FROM, UNTIL = 1000, 4000
FACTOR = 0.1                                      # F⅒'s (c4pdf_rules.RATES["Ft"])
#: grid E (placed, design "The arm"): every 32 from 1032 to 2000, every 64 from 2064 to 4000, and 2048, the dose
#: band's lower edge (added 2026-12-21 at ≈ 1028, before any state past 1000 was saved or read: `/challenge-pr` on
#: #493, round 3, finding 1: a date first seen at 2064 would straddle the edge and read "neither")
GRID_E = tuple(sorted(set(range(1032, 2001, 32)) | {2000, 2048} | set(range(2064, 4001, 64)) | {4000}))
FT_CODE = {"c4pdf_train": "84662428cf73", "c4_train": "1c1e1d2df083", "c4pdf_rules": "284f0d10f5ba"}
DIVERGE_EVERY = 50


class C8pdRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8pd_train.py").read_bytes()).hexdigest()[:12]


def codes() -> dict:
    return {"c8pd_train": code_sha(), "c4_train": ct.code_sha()}


def ft_losses(ft: Path = FT) -> List[float]:
    """F⅒'s logged loss at updates 1..1000, the last line per update (its log repeats one update at its resume)."""
    by = {}
    for line in (ft / "train_log.jsonl").read_text().splitlines():
        r = json.loads(line)
        if "step" in r:
            by[int(r["step"])] = float(r["loss"])
    if sorted(by) != list(range(1, FROM + 1)):
        raise C8pdRefused(f"F⅒'s log covers {min(by)}–{max(by)} ({len(by)} updates), not 1–{FROM}")
    return [by[s] for s in range(1, FROM + 1)]


def first_bad(losses: Sequence[float]) -> Optional[int]:
    """The first update of a diverged run over the whole window (losses[0] is update 1), or None."""
    dv = ct.diverged(losses)
    return None if dv is None else 1 + dv - (ct.DIVERGE[1] - 1)


def bit_equal(a: Dict[str, np.ndarray], b: Dict[str, np.ndarray]) -> dict:
    """``b``'s every key is in ``a`` and equal bit for bit (``a`` may hold non-saved buffers)."""
    missing = sorted(set(b) - set(a))
    diff = [k for k in b if k in a and not np.array_equal(a[k], b[k])]
    return {"equal": not missing and not diff, "n": len(b), "missing": missing[:5], "differ": diff[:5]}


def k1(r0: dict, ft: Path = FT) -> dict:
    """The resume at 1000 is F⅒'s saved state at 1000, under F⅒'s code."""
    from safetensors.numpy import load_file
    if int(r0["step"]) != FROM:
        raise C8pdRefused(f"F⅒'s resume.pt is at {r0['step']}, not {FROM}")
    meta = json.loads((ft / "meta.json").read_text())
    if r0["code"] != meta["code"] or meta["code"] != FT_CODE:
        raise C8pdRefused(f"code: resume {r0['code']}, meta {meta['code']}, design {FT_CODE}")
    saved = load_file(str(ft / "ckpt" / f"step{FROM}" / "model.safetensors"))
    sd = {k: v.detach().cpu().numpy() for k, v in r0["model"].items()}
    eq = bit_equal(sd, saved)
    if not eq["equal"]:
        raise C8pdRefused(f"resume weights differ from step{FROM}: {eq}")
    return {"pass": True, "resume_step": FROM, "code": r0["code"], "tensors": eq["n"],
            "rate": meta["rate"], "n_micro": meta["n_micro"], "compile": meta["compile"]}


def k2(rows) -> dict:
    h = lambda x: hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:16]
    return {f"batch_{i}": h(ct.batch_of(rows, i)) for i in (FROM, FROM + 1, UNTIL - 1)}


def train(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    d = Path(a.root).resolve() / ARM
    (d / "ckpt").mkdir(parents=True, exist_ok=True)
    tg.refuse_if_marked(d)
    torch, device = ct._torch()
    import transformers
    cs = codes()
    state = d / "resume.pt"
    model = ct.build(device)
    opt = ct.make_opt(model)
    if state.exists():
        r0 = torch.load(state, map_location=device, weights_only=False)
        if r0["code"] != cs:
            raise C8pdRefused(f"resume state from code {r0['code']}, now {cs}")
        start, losses = int(r0["step"]), list(r0["losses"])
    else:
        r0 = torch.load(FT / "resume.pt", map_location=device, weights_only=False)
        chk = k1(r0)
        if chk["n_micro"] != a.n_micro or chk["compile"] != a.compile:
            raise C8pdRefused(f"F⅒ ran n_micro {chk['n_micro']}, compile {chk['compile']}")
        start, losses = FROM, ft_losses()
        if first_bad(losses) is not None:
            raise C8pdRefused(f"F⅒'s own losses read as diverged from update {first_bad(losses)}")
        rows = ct.open_rows(ct.ROOT)
        ct._jdump(d / "hook.json", {"code": cs, "K1": chk, "K2": k2(rows)})
        ct._jdump(d / "meta.json", {"design": "trackC_writeup/design-C8pd.md", "arm": ARM, "code": cs,
                                    "from": ["Ft", FROM, str(FT / "resume.pt")], "ft_code": FT_CODE,
                                    "rate": {"factor": FACTOR, "schedule": "flat"},
                                    "n_micro": a.n_micro, "compile": a.compile, "attn": "sdpa",
                                    "amp": "bf16 autocast, float32 master", "tf32": False,
                                    "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
                                    "transformers": transformers.__version__, "until": UNTIL,
                                    "saves": list(GRID_E)})
        print(json.dumps({"K1": "pass", "K2": "recorded", "arm": ARM}), flush=True)
    model.load_state_dict(r0["model"])
    opt.load_state_dict(r0["opt"])
    del r0
    if len(losses) != start:
        raise C8pdRefused(f"the loss window holds {len(losses)} updates at step {start}")
    if start >= UNTIL:
        bad = first_bad(losses)
        if bad is not None:
            tg.mark_refused(d, first_bad=bad, reason="diverged (found on a resume past the last step)", detected=start)
            raise tg.TrainRefused(f"{ARM} diverged from update {bad}: found on resume at {start}")
        tg.mark_done(d, start)
        print(json.dumps({"arm": ARM, "resume_step": start, "nothing_to_train": True}))
        return 0
    m0 = json.loads((d / "meta.json").read_text())
    if m0["code"] != cs or m0["n_micro"] != a.n_micro or m0["compile"] != a.compile:
        raise C8pdRefused(f"meta.json names code {m0['code']}, n_micro {m0['n_micro']}, compile {m0['compile']}")
    rows = ct.open_rows(ct.ROOT)
    fwd = torch.compile(model) if a.compile else model
    log = (d / "train_log.jsonl").open("a")
    log.write(json.dumps({"segment": {"from": start, "until": UNTIL, "code": cs,  # json-writer: per-update JSONL log
                                      "started": time.strftime("%Y-%m-%dT%H:%M:%S")}}) + "\n")
    for s in GRID_E:                                   # a state past the resume is an orphan of a cut segment
        p = d / "ckpt" / f"step{s}"
        if s > start and p.exists():
            import shutil
            shutil.rmtree(p)
            log.write(json.dumps({"orphan_removed": s, "resume_step": start}) + "\n")  # json-writer: per-update JSONL log
    t0, last, seg0 = time.time(), start, start

    def save_state(s):
        tmp = state.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": s, "code": cs,
                    "losses": losses}, tmp)
        tmp.replace(state)
    for s in range(start + 1, UNTIL + 1):
        x = torch.from_numpy(ct.batch_of(rows, s - 1).astype(np.int64)).to(device, non_blocking=True)
        r = ct.step_once(fwd, opt, x, FACTOR * ct.PEAK, a.n_micro)
        if not math.isfinite(r["loss"]):
            tg.mark_refused(d, first_bad=s, reason="non-finite loss")
            log.close()
            raise tg.TrainRefused(f"{ARM} step {s}: loss {r['loss']}")
        r = {"step": s, **r, "wall_s": round(time.time() - t0, 2)}
        log.write(json.dumps(r) + "\n")  # json-writer: per-update JSONL log
        log.flush()
        losses.append(r["loss"])
        if s in GRID_E:
            ct.save_ckpt(model, d / "ckpt" / f"step{s}")
        if s in GRID_E or s - last >= a.resume_every or s == UNTIL:
            save_state(s)
            last = s
        if s % DIVERGE_EVERY == 0 or s == UNTIL:
            bad = first_bad(losses)
            if bad is not None:
                save_state(s)
                tg.mark_refused(d, first_bad=bad, reason="diverged", detected=s)
                log.close()
                raise tg.TrainRefused(f"{ARM} diverged from update {bad}: stopped at {s}")
        if s % 10 == 0 or s == UNTIL or s - seg0 <= 2:
            print(json.dumps({"arm": ARM, "step": s, "lr": r["lr"], "wall_s": r["wall_s"]}), flush=True)
    log.close()
    tg.mark_done(d, UNTIL)
    print(json.dumps({"done": ARM, "until": UNTIL, "wall_s": round(time.time() - t0)}), flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="c8pd_train")
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("train")
    q.add_argument("--root", default=str(ROOT))
    q.add_argument("--n-micro", type=int, default=512)
    q.add_argument("--no-compile", dest="compile", action="store_false")
    q.add_argument("--resume-every", type=int, default=25)
    a = p.parse_args(argv)
    return {"train": train}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
