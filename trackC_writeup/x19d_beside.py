"""trackC_writeup/x19d_beside.py — the 70m pilot's beside rows (``design-X19d.md``: "Beside, as description only"),
on the saved checkpoints of A0 (control), Pi and Pen. CPU. No bar and no label: the pilot's readings are P1–P4
(``x19d_read``).

    python -m trackC_writeup.x19d_beside [--arms A0 Pi Pen] [--steps 0 128 …]     # resumes; one record per arm

Per state: **R1** the held-out loss (C4's 64 rows); **R2** induction, previous-token and copy gain by ``x13f``'s probe
(random repeated tokens), in place of A3's E3, whose members are 410m's heads; **R4** where each head's core C = V O
keeps its energy: repulsive (Re λ < 0), near the imaginary axis (|Re λ| ≤ 0.05 |λ|), and the skew part of C.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

ROOT = HERE / "data" / "trackC" / "x19d"
A0 = Path("/run/media/system/HDD_1TB/mets_data/c4/A0")
OUT = ROOT / "beside"
ARMS = {"A0": A0, "Pi": ROOT / "Pi", "Pen": ROOT / "Pen"}
STEPS = (0, 64, 128, 256, 384, 512, 768, 1000)
NEAR = 0.05                                  # placed: |Re λ| ≤ NEAR·|λ| counts as on the imaginary axis


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def core_shares(C: np.ndarray) -> Dict[str, float]:
    """One head's core: the eigenvalue-energy shares with Re λ < 0 and near Re λ = 0, and the skew share of ‖C‖²."""
    lam = np.linalg.eigvals(C)
    e = np.abs(lam) ** 2
    tot = e.sum()
    skew = (C - C.T) / 2
    return {"repulsive": float(e[lam.real < 0].sum() / tot),
            "near_zero": float(e[np.abs(lam.real) <= NEAR * np.abs(lam)].sum() / tot),
            "skew": float((skew ** 2).sum() / (C ** 2).sum())}


def measure(path: Path, probe) -> Dict:
    import torch
    from transformers import GPTNeoXForCausalLM
    from core.models import from_pretrained_eager
    from trackC_writeup import c4_train as ct
    from trackC_writeup import x13f
    from trackC_writeup.x19d_train import cores
    m = from_pretrained_eager(GPTNeoXForCausalLM, str(path), torch_dtype=torch.float32).eval()
    per_head = []
    with torch.no_grad():
        for layer in m.gpt_neox.layers:
            per_head += [core_shares(c) for c in cores(layer)[2].numpy()]
        held = ct.held_loss(m, ct.open_rows(ct.ROOT), "cpu")
    del m
    r = x13f.measure(path, *probe)
    return {"held_loss": held, "ind": float(np.max(r["ind"])), "prev": float(np.max(r["prev"])),
            "copy_gain": r["l1"] - r["l2"],
            **{k: float(np.median([h[k] for h in per_head])) for k in per_head[0]}}


def run(arms: Sequence[str], steps: Sequence[int], out: Path) -> None:
    from core.records import write_record
    from trackC_writeup import x13f
    probe = x13f.batches()
    out.mkdir(parents=True, exist_ok=True)
    for arm in arms:
        p = out / f"{arm}.json"
        rec = json.loads(p.read_text()) if p.exists() else {"arm": arm, "code": code_sha(),
                                                            "probe_code": x13f.code_sha(), "states": {}}
        if rec["code"] != code_sha() or rec["probe_code"] != x13f.code_sha():
            raise RuntimeError(f"{p} was made by other code; not resuming")
        rec.pop("_populated", None)
        for s in steps:
            ck = ARMS[arm] / "ckpt" / f"step{s}"
            if str(s) in rec["states"] or not (ck / "model.safetensors").exists():
                continue
            t0 = time.time()
            rec["states"][str(s)] = measure(ck, probe)
            write_record(p, rec, require=["states"])
            v = rec["states"][str(s)]
            print(f"{arm:3s} {s:5d}: held {v['held_loss']:.4f}  ind {v['ind']:.3f}  prev {v['prev']:.3f}  gain "
                  f"{v['copy_gain']:+.2f}  repulsive {v['repulsive']:.3f}  near-zero {v['near_zero']:.3f}  skew "
                  f"{v['skew']:.3f}  [{time.time() - t0:.0f}s]", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    ap.add_argument("--steps", nargs="*", type=int, default=list(STEPS))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    os.environ["HF_HUB_OFFLINE"] = "1"
    run(a.arms, a.steps, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
