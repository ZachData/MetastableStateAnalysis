"""trackC_writeup/x13f.py — X13 (f): when the previous-token heads form on C4/C8's arms, against each transient's
onset window (``design-X13f.md``). Forward passes on the saved states, CPU; tier 1, description.

    python -m trackC_writeup.x13f run     # one record per arm, saved after every state; resumes
    python -m trackC_writeup.x13f read    # gates, dates, the words -> reading.json

Per state and head: the mean attention from position i to i − 1 (random tokens: scored; held-out text: beside), the
induction score at +1 and the two copy losses (beside).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

HDD = Path("/run/media/system/HDD_1TB/mets_data")
OUT = HERE / "data" / "trackC" / "x13f" / "2026-12-24"
G3 = HERE / "data" / "trackC" / "c4peg" / "2026-11-23-close" / "g3_post_hoc.json"
ROOTS = {"F": (HDD / "c4", HDD / "c4pdf"), "A0": (HDD / "c4",), "BP": (HDD / "c4pdf",), "BK": (HDD / "c4pdf",),
         "BO": (HDD / "c4pdf",)}
NAMES = {"F": {"c4": "F", "c4pdf": "F1"}}      # F1 is F's recipe on the fine grid, bit for bit (C4pdf H-d)
N_SEQ, HALF = 16, 64
BAR, BESIDE = 0.5, (0.25, 0.7)                 # the design's bar and the two beside
INIT_BAR = 0.25                                # gate 2: the init reads below this
KNOWN_TOL = 2e-3                               # gate 1, against the GPU float32 record at 4000
TAUS = ("9.61e-05", "1e-04", "3e-04")
WINDOWS = {"F": {"9.61e-05": (32, 48), "1e-04": (32, 48), "3e-04": (48, 64)},
           "BP": {"9.61e-05": (264, 280), "1e-04": (264, 280), "3e-04": (264, 288)}}


class X13fError(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- pure

def states(arm: str) -> Dict[int, Path]:
    """Every saved state of an arm: step → checkpoint folder (the first root wins where both have it)."""
    out: Dict[int, Path] = {}
    for root in ROOTS[arm]:
        d = root / NAMES.get(arm, {}).get(root.name, arm) / "ckpt"
        if not d.is_dir():
            raise X13fError(f"no checkpoint folder {d}")
        for p in d.iterdir():
            if p.name.startswith("step"):
                out.setdefault(int(p.name[4:]), p)
    return dict(sorted(out.items()))


def scores(att: np.ndarray, half: int) -> Dict[str, np.ndarray]:
    """From attention (n, layers, heads, T, T): per head, attention i → i − 1 over 1 ≤ i < half, and (if the
    sequences are two copies, T = 2 half) the induction score at +1 over the second copy."""
    i = np.arange(1, half)
    out = {"prev": att[:, :, :, i, i - 1].mean((0, -1))}
    if att.shape[-1] == 2 * half:
        j = np.arange(half, 2 * half - 1)
        out["ind"] = att[:, :, :, j, j - half + 1].mean((0, -1))
    return out


def formed(series: Dict[int, float], bar: float) -> Optional[int]:
    """The first state at which the value is ≥ bar and stays so at every later state; None if never."""
    first = None
    for s in sorted(series):
        if series[s] >= bar:
            first = s if first is None else first
        else:
            first = None
    return first


def word(date: Optional[int], lo: int, hi: int, last: int) -> str:
    if date is None:
        return f"not formed by {last}"
    return "before" if date <= lo else "inside" if date <= hi else "after"


def head_name(a: np.ndarray) -> str:
    l, h = np.unravel_index(int(np.argmax(a)), a.shape)
    return f"L{l}H{h}"


# ---------------------------------------------------------------- the passes

def batches():
    from trackC_writeup import c4peg_g as g
    seq = g.induction_batch()[:N_SEQ]
    text = g.held_rows()[:N_SEQ, :HALF]
    return seq, text


def measure(path: Path, seq: np.ndarray, text: np.ndarray) -> Dict:
    import torch
    import torch.nn.functional as F
    from transformers import GPTNeoXForCausalLM
    from core.models import from_pretrained_eager
    m = from_pretrained_eager(GPTNeoXForCausalLM, str(path), torch_dtype=torch.float32).eval()
    with torch.no_grad():
        x = torch.from_numpy(seq)
        o = m(input_ids=x, output_attentions=True)
        att = torch.stack(o.attentions, 1).float().numpy()
        lg = o.logits.float()
        loss = [float(F.cross_entropy(lg[:, lo:hi].reshape(-1, lg.shape[-1]), x[:, lo + 1:hi + 1].reshape(-1)))
                for lo, hi in ((0, HALF - 1), (HALF, 2 * HALF - 1))]
        t = torch.stack(m(input_ids=torch.from_numpy(text), output_attentions=True).attentions, 1).float().numpy()
    a = scores(att, HALF)
    return {"prev": a["prev"].tolist(), "ind": a["ind"].tolist(), "prev_text": scores(t, HALF)["prev"].tolist(),
            "l1": loss[0], "l2": loss[1]}


def run(out: Path, arms: Sequence[str]) -> None:
    from core.records import write_record
    seq, text = batches()
    inputs = {"seq": hashlib.sha256(seq.tobytes()).hexdigest()[:12],
              "text": hashlib.sha256(text.tobytes()).hexdigest()[:12]}
    for arm in arms:
        p = out / f"{arm}.json"
        rec = json.loads(p.read_text()) if p.exists() else {"arm": arm, "code": code_sha(), "inputs": inputs,
                                                            "states": {}}
        if rec["code"] != code_sha() or rec["inputs"] != inputs:
            raise X13fError(f"{p} was made by other code or inputs; not resuming")
        rec.pop("_populated", None)
        for s, ck in states(arm).items():
            if str(s) in rec["states"]:
                continue
            r = measure(ck, seq, text)
            r["from"] = str(ck.relative_to(HDD))
            rec["states"][str(s)] = r
            write_record(p, rec, require=["states"])
            a, b = np.array(r["prev"]), np.array(r["ind"])
            print(f"{arm} {s:5d}: prev {a.max():.3f} {head_name(a)}  text {np.max(r['prev_text']):.3f}  ind "
                  f"{b.max():.3f}  copy gain {r['l1'] - r['l2']:+.2f}", flush=True)


# ---------------------------------------------------------------- read

def series(rec: Dict, key: str) -> Dict[int, float]:
    return {int(s): float(np.max(r[key])) for s, r in rec["states"].items()}


def known_answer(recs: Dict[str, Dict], g3: Dict) -> Dict:
    err = {a: float(np.abs(np.array(recs[a]["states"]["4000"]["prev"]) - np.array(g3["arms"][a]["prev_token"])).max())
           for a in ("F", "A0")}
    return {"err": err, "pass": bool(max(err.values()) <= KNOWN_TOL)}


def read_arm(rec: Dict, arm: str) -> Dict:
    out: Dict = {"last": max(int(s) for s in rec["states"])}
    for key in ("prev", "prev_text", "ind"):
        ser = series(rec, key)
        out[key] = {str(b): formed(ser, b) for b in (BAR,) + BESIDE}
    last = rec["states"][str(out["last"])]
    a = np.array(last["prev"])
    d = out["prev"][str(BAR)]
    out["head_at_last"], out["value_at_last"] = head_name(a), float(a.max())
    out["head_at_date"] = None if d is None else head_name(np.array(rec["states"][str(d)]["prev"]))
    gain = {int(s): r["l1"] - r["l2"] for s, r in rec["states"].items()}
    out["copy_gain_1"] = formed(gain, 1.0)                  # beside: first state from which the copy gain is ≥ 1 nat
    if arm in WINDOWS:
        out["words"] = {t: word(d, *WINDOWS[arm][t], out["last"]) for t in TAUS}
    return out


def read(out: Path) -> Dict:
    from core.records import write_record
    recs, shas = {}, {}
    for arm in ROOTS:
        body = (out / f"{arm}.json").read_bytes()
        shas[arm] = hashlib.sha256(body).hexdigest()[:12]
        recs[arm] = json.loads(body)
        if recs[arm]["code"] != code_sha():
            raise X13fError(f"{arm}.json was written by code {recs[arm]['code']}, not {code_sha()}")
        missing = [s for s in states(arm) if str(s) not in recs[arm]["states"]]
        if missing:
            raise X13fError(f"{arm}.json lacks {len(missing)} state(s), first {missing[0]}; `run` resumes")
    g3 = json.loads(G3.read_text())
    init = {a: float(np.max(recs[a]["states"]["0"]["prev"])) for a in ("F", "A0")}
    gates = {"known_answer": known_answer(recs, g3),
             "planted_null": {"init_max": init, "pass": bool(max(init.values()) < INIT_BAR)}}
    res = {"design": "trackC_writeup/design-X13f.md", "code": code_sha(), "records": shas, "gates": gates,
           "pass": all(g["pass"] for g in gates.values()), "arms": {a: read_arm(r, a) for a, r in recs.items()}}
    res["values_at_last"] = [v["value_at_last"] for v in res["arms"].values()]
    write_record(out / "reading.json", res, require=["values_at_last"])
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("run", "read"))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--arms", nargs="*", default=list(ROOTS))
    a = ap.parse_args(argv)
    if a.cmd == "run":
        os.environ["HF_HUB_OFFLINE"] = "1"
        a.out.mkdir(parents=True, exist_ok=True)
        run(a.out, a.arms)
        return 0
    res = read(a.out)
    print(json.dumps(res["gates"]), "pass", res["pass"])
    for arm, v in res["arms"].items():
        print(f"{arm}: prev {v['prev']}  text {v['prev_text']}  ind {v['ind']}  gain≥1 {v['copy_gain_1']}  "
              f"head {v['head_at_date']}→{v['head_at_last']} {v['value_at_last']:.2f}  {v.get('words', '')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
