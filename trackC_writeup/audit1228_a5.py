"""
Code and claim audit (the user's pick, 2026-12-28): P-A5 rebuilt from the weights by code that shares nothing
with the producer but the prompt texts. Its own forward read, E_1, fall count, date and K; then the stored
records and score are compared with it. Tier 1; scores nothing, the adjudication stands on its own record.

    python -m trackC_writeup.audit1228_a5 [--seeds 1 2 ...]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from core.config import PROMPTS
from core.record_load import fingerprint, load_record

REPO = Path(__file__).resolve().parent.parent
HUB = Path("/run/media/system/HDD_1TB/mets_data/hf/hub")          # the PolyPythias seeds' checkpoints
STORED = REPO / "data" / "trackA" / "a5" / "2026-10-20-u2"
OUT = REPO / "data" / "trackC" / "audit1228"
STEPS = (0, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000, 2000, 4000, 8000, 16000, 32000, 54000, 143000)
NAMES = ("camus_letranger", "hdbscan_code", "homer_iliad", "latex_monograph",
         "paper_excerpt", "sullivan_ballou", "wiki_paragraph")
TOL, WINDOW, MAX_TOKENS = 1e-3, (256, 512), 512


def e1(h: np.ndarray) -> float:
    """(1 / 2n^2) sum_ij exp(<x_i, x_j>) over the unit rows, self pairs in."""
    x = h.astype(np.float64)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return float(np.exp(x @ x.T).sum() / (2 * len(x) ** 2))


def falls(e) -> int:
    e = np.asarray(e)
    return int(((e[:-1] - e[1:]) / np.abs(e[:-1]) > TOL).sum())


def date(v: dict) -> tuple:
    """(plateau, first step at or above half of it); v: step -> count."""
    plateau = float(np.median([v[s] for s in (1000, 2000, 4000)]))
    return plateau, next((s for s in STEPS if v[s] >= plateau / 2), None) if plateau > 0 else None


def one_state(seed: int, step: int, ids: dict) -> dict:
    import torch
    from transformers import GPTNeoXForCausalLM
    model = GPTNeoXForCausalLM.from_pretrained(
        f"EleutherAI/pythia-410m-seed{seed}", revision=f"step{step}", cache_dir=str(HUB),
        local_files_only=True, torch_dtype=torch.float32).eval()
    out = {}
    with torch.no_grad():
        for name, x in ids.items():
            hs = model.gpt_neox(torch.tensor([x]), output_hidden_states=True, use_cache=False).hidden_states
            out[name] = [e1(h[0].numpy()) for h in hs]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 10)))
    a = ap.parse_args()
    from transformers import AutoTokenizer
    from core.records import write_record
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-410m", revision="step143000")
    ids = {n: tok(PROMPTS[n], truncation=True, max_length=MAX_TOKENS)["input_ids"] for n in NAMES}
    score = json.loads((STORED / "score.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        path = OUT / f"a5_seed{seed}.json"
        code = fingerprint(__file__)
        old = load_record(path, expect={"code": code, "seed": seed})          # refuses another code's record
        rec = {"seed": seed, "code": code, "e1": {}} if old is None else old
        rec.pop("_populated", None)                                           # the writer's own counts
        for step in STEPS:
            if str(step) not in rec["e1"]:
                rec["e1"][str(step)] = one_state(seed, step, ids)
                write_record(path, rec, require=("e1",))
                print("seed", seed, "step", step, flush=True)
        v = {s: sum(falls(rec["e1"][str(s)][n]) for n in NAMES) for s in STEPS}
        plateau, step = date(v)
        stored = {(s, n): json.loads((STORED / f"seed{seed}" / "records" / f"step{s}_{n}.json").read_text())["e1"]
                  for s in STEPS for n in NAMES}
        gap = max(float(np.max(np.abs(np.asarray(rec["e1"][str(s)][n]) - stored[s, n]) / np.abs(stored[s, n])))
                  for s, n in stored)
        was = score["notes"][str(seed)]["V"]
        rec.update(V=[v[s] for s in STEPS], plateau=plateau, step=step, inside=step in WINDOW,
                   max_rel_gap_e1=gap, stored_V=was, V_equal=[v[s] for s in STEPS] == [int(x) for x in was],
                   stored_step=score["per_seed"][str(seed)]["step"])
        write_record(path, rec, require=("e1", "V"))
        print(f"seed {seed}: V_equal {rec['V_equal']} step {step} (stored {rec['stored_step']}) "
              f"max rel E1 gap {gap:.1e}", flush=True)
    done = [json.loads((OUT / f"a5_seed{s}.json").read_text()) for s in range(1, 10)
            if (OUT / f"a5_seed{s}.json").exists()]
    done = [r for r in done if "inside" in r]
    print(f"K = {sum(r['inside'] for r in done)} of {len(done)} seeds read")


if __name__ == "__main__":
    main()
