"""
Code and claim audit (2026-12-28): C6's row, "with a ten times longer warmup, the mean-removed break comes
later", rebuilt from the released 70m weights by code that shares nothing with the producer but the prompt
texts. Its own forward read, both energies, fall counts and dates; then U1b's records are compared with it.
And, the same way, 410m seed 0's "second event" in the centred cloud (C2 unit 3's records). Tier 1; scores nothing.

    python -m trackC_writeup.audit1228_c6
"""
import json
from pathlib import Path

import numpy as np

from core.config import PROMPTS
from core.record_load import fingerprint, load_record

REPO = Path(__file__).resolve().parent.parent
HUB = Path("/run/media/system/HDD_1TB/mets_data/hf/hub")
STORED = REPO / "data" / "trackC" / "c6" / "2026-11-01-u1b"
OUT = REPO / "data" / "trackC" / "audit1228"
STEPS = (0, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000, 2000, 4000, 8000, 16000, 32000, 54000, 143000)
NAMES = ("camus_letranger", "hdbscan_code", "homer_iliad", "latex_monograph",
         "paper_excerpt", "sullivan_ballou", "wiki_paragraph")
C2U3 = REPO / "data" / "trackC" / "c2u3" / "2026-10-22-run" / "records"
#: short name -> (repo, checkpoint cache, the producer's records, the centred count's thresholds)
MODELS = {"seed0": ("EleutherAI/pythia-70m", HUB, STORED / "seed0" / "records", None),
          "run": ("EleutherAI/pythia-70m-warmup01", HUB, STORED / "run" / "records", None),
          "410m": ("EleutherAI/pythia-410m", REPO / "data" / "hf" / "hub", C2U3, (1e-3,))}
ARMS, TOL_U, MAX_TOKENS = (9.61e-05, 1e-4, 3e-4, 4.78e-3), 1e-3, 512


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def energies(h: np.ndarray) -> tuple:
    """(E_1, E_1 of the token-centred cloud) of one layer's states: (1 / 2n^2) sum exp(cos), self pairs in."""
    x = unit(h.astype(np.float64))
    c = unit(x - x.mean(0))
    return tuple(float(np.exp(y @ y.T).sum() / (2 * len(y) ** 2)) for y in (x, c))


def falls(e, tol: float) -> int:
    e = np.asarray(e)
    return int(((e[:-1] - e[1:]) / np.abs(e[:-1]) > tol).sum())


def date(v: list):
    """(plateau, first step at or above half the median over 1000-4000)."""
    p = float(np.median([v[STEPS.index(s)] for s in (1000, 2000, 4000)]))
    return p, next((s for s, x in zip(STEPS, v) if x >= p / 2), None) if p > 0 else None


def one_state(repo: str, hub: Path, step: int, ids: dict) -> dict:
    import torch
    from transformers import GPTNeoXForCausalLM
    model = GPTNeoXForCausalLM.from_pretrained(repo, revision=f"step{step}", cache_dir=str(hub),
                                               local_files_only=True, torch_dtype=torch.float32).eval()
    out = {}
    with torch.no_grad():
        for name, x in ids.items():
            hs = model.gpt_neox(torch.tensor([x]), output_hidden_states=True, use_cache=False).hidden_states
            e = [energies(h[0].numpy()) for h in hs]
            out[name] = {"e1": [a for a, _ in e], "e1c": [b for _, b in e]}
    return out


def main() -> None:
    import torch
    from transformers import AutoTokenizer
    from core.records import write_record
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-410m", revision="step143000")
    ids = {n: tok(PROMPTS[n], truncation=True, max_length=MAX_TOKENS)["input_ids"] for n in NAMES}
    OUT.mkdir(parents=True, exist_ok=True)
    result = {"code": fingerprint(__file__), "models": {}}
    for short, (repo, hub, records, arms) in MODELS.items():
        path = OUT / f"c6_{short}.json"
        old = load_record(path, expect={"code": result["code"]})
        rec = {"code": result["code"], "e": {}} if old is None else old
        rec.pop("_populated", None)
        for step in STEPS:
            if str(step) not in rec["e"]:
                rec["e"][str(step)] = one_state(repo, hub, step, ids)
                write_record(path, rec, require=("e",))
                print(short, "step", step, flush=True)
        stored = {(s, n): json.loads((records / f"step{s}_{n}.json").read_text())
                  for s in STEPS for n in NAMES}
        gap = {k: max(float(np.max(np.abs(np.asarray(rec["e"][str(s)][n][k]) / np.asarray(stored[s, n][k]) - 1)))
                      for s, n in stored) for k in ("e1", "e1c")}
        count = lambda src, k, t: [sum(falls(src(s, n)[k], t) for n in NAMES) for s in STEPS]   # noqa: E731
        mine, was = (lambda s, n: rec["e"][str(s)][n]), (lambda s, n: stored[s, n])
        counts = {}
        for key, k, t in [("u", "e1", TOL_U)] + [(f"{a:.3g}", "e1c", a) for a in (arms or ARMS)]:
            v = count(mine, k, t)
            plateau, step = date(v)
            counts[key] = {"V": v, "equals_stored": v == count(was, k, t), "plateau": plateau, "step": step,
                           "early_max": max(v[:STEPS.index(128) + 1])}
        result["models"][short] = {"max_rel_gap": gap, "counts": counts}
        for key, c in counts.items():
            print(short, key, "equal" if c["equals_stored"] else "DIFFERS", "date", c["step"],
                  "at 1000:", c["V"][STEPS.index(1000)], flush=True)
        print(short, "max rel gap", gap, flush=True)
    write_record(OUT / "c6.json", result, require=("models",))


if __name__ == "__main__":
    main()
