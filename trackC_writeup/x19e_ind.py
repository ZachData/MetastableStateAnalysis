"""
X19e's P-OV4 producer (`design-X19e.md`): each head's induction score on the five CRFM GPT-2 small seeds at the 35
tags of `x19e_read.GRID`, one record per seed and tag, `data/trackC/x19e/ind/<seed>/step<s>.json`, `ind` (12, 12).

The score is C4's (`c4_read.induction_scores`): IND_N = 8 random sequences of IND_LEN = 64 tokens (ids 1000-50000,
`numpy.random.default_rng(IND_SEED)`), each repeated once, the mean attention from each second-copy position to the
token after its first copy; float32, eager attention, CPU. Written before any record is read and before the OV records
are opened; `x19e_read` reads P-OV4 from these records and the OV weights records together.

    HF_HOME=/run/media/system/HDD_1TB/mets_data/hf HF_HUB_OFFLINE=1 python -m trackC_writeup.x19e_ind produce
    python -m trackC_writeup.x19e_ind sha

It refuses to resume over a record of another code and prints only a populated-check line per record (the max score
is not printed, so running it does not read the answer before `x19e_read` does).
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from core.record_load import fingerprint
from core.records import write_record
from trackC_writeup.c4_read import IND_LEN, IND_N, IND_SEED, induction_scores

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "data" / "trackC" / "x19e" / "ind"
LAYERS, HEADS = 12, 12


class X19eIndRefused(RuntimeError):
    pass


def code_sha() -> str:
    return fingerprint(Path(__file__))


def sequences() -> np.ndarray:
    half = np.random.default_rng(IND_SEED).integers(1000, 50000, (IND_N, IND_LEN))
    return np.concatenate([half, half], 1)


def scores(attn: np.ndarray) -> np.ndarray:
    """(N, layers, heads, n, n) attention -> (layers, heads) mean induction score over the N sequences."""
    return np.mean([induction_scores(attn[i], IND_LEN) for i in range(attn.shape[0])], 0)


def produce(out: Path = OUT) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from trackC_writeup.c2_warmup import load
    from trackC_writeup.x19e_read import GRID, SEEDS
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    code = code_sha()
    seqs = torch.from_numpy(sequences())
    for seed in SEEDS:
        d = out / seed
        d.mkdir(parents=True, exist_ok=True)
        for s in GRID:
            f = d / f"step{s}.json"
            if f.exists():
                if json.loads(f.read_text()).get("code") != code:
                    raise X19eIndRefused(f"refusing to resume: {f} was written by other code")
                continue
            t0 = time.time()
            m = load(seed, s, "cpu")
            if getattr(m.config, "_attn_implementation", "eager") != "eager":
                raise X19eIndRefused(f"{seed} step {s}: attention is {m.config._attn_implementation}, not eager")
            with torch.no_grad():
                att = m(input_ids=seqs, output_attentions=True).attentions
            A = torch.stack(att, 1).float().numpy()
            sc = scores(A)
            if sc.shape != (LAYERS, HEADS) or not np.isfinite(sc).all():
                raise X19eIndRefused(f"{seed} step {s}: scores shape {sc.shape} or not finite")
            write_record(f, {"run": seed, "step": s, "code": code, "len": IND_LEN, "n": IND_N,
                             "seed": IND_SEED, "ind": sc.tolist()}, require=("ind",))
            print(json.dumps({"seed": seed, "step": s, "populated": int(np.isfinite(sc).sum()),
                              "s": round(time.time() - t0, 1)}), flush=True)
            del m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["produce", "sha"])
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    if a.cmd == "sha":
        print(code_sha())
    else:
        produce(a.out)


if __name__ == "__main__":
    main()
