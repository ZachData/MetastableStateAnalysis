"""
Code and claim audit (2026-12-28): "at beta = 1 the energy's falls are falls of the tokens' mean" (C2 unit 5b),
recounted by separate code from the records (e1 and the mean off-diagonal cosine), with one state's ‖m‖² and
E_1 rebuilt from the weights to check what the records hold. 410m, seeds 0-9. CPU.

    python -m trackC_writeup.audit1228_mean
"""
import json
from pathlib import Path

import numpy as np

from core.config import PROMPTS

REPO = Path(__file__).resolve().parent.parent
TC = REPO / "data" / "trackC"
HUB = Path("/run/media/system/HDD_1TB/mets_data/hf/hub")
OUT = TC / "audit1228"
TOL, STEPS = 1e-3, (128, 256, 512, 1000)


def folder(seed: int) -> Path:
    return (TC / "c2u3" / "2026-10-22-run" / "records" if seed == 0 else
            TC / "c2u3s" / "2026-10-22-run" / f"seed{seed}" / "records")


def records(seed: int) -> dict:
    return {(int(f.name[4:].split("_", 1)[0]), f.name[:-5].split("_", 1)[1]): json.loads(f.read_text())
            for f in sorted(folder(seed).glob("step*_*.json"))}


def m2(r: dict) -> np.ndarray:
    n = r["n"]
    return (1 + (n - 1) * np.asarray(r["cos"])) / n


def forward_check(seed: int, step: int, recs: dict) -> dict:
    """The largest relative gap of E_1 and ‖m‖² between a fresh forward read and the records."""
    import torch
    from transformers import AutoTokenizer, GPTNeoXForCausalLM
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-410m", revision="step143000")
    model = GPTNeoXForCausalLM.from_pretrained(
        f"EleutherAI/pythia-410m-seed{seed}", revision=f"step{step}", cache_dir=str(HUB),
        local_files_only=True, torch_dtype=torch.float32).eval()
    gap_e = gap_m = 0.0
    for p in sorted({p for _, p in recs}):
        ids = tok(PROMPTS[p], truncation=True, max_length=512)["input_ids"]
        with torch.no_grad():
            hs = model.gpt_neox(torch.tensor([ids]), output_hidden_states=True, use_cache=False).hidden_states
        e, m = [], []
        for h in hs:
            x = h[0].double().numpy()
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            e.append(np.exp(x @ x.T).sum() / (2 * len(x) ** 2))
            m.append(float((x.mean(0) ** 2).sum()))
        r = recs[step, p]
        gap_e = max(gap_e, float(np.max(np.abs(np.asarray(e) - r["e1"]) / np.abs(r["e1"]))))
        gap_m = max(gap_m, float(np.max(np.abs(np.asarray(m) - m2(r)) / np.maximum(m2(r), 1e-12))))
    return {"seed": seed, "step": step, "max_rel_gap_e1": gap_e, "max_rel_gap_m2": gap_m}


def main() -> None:
    from core.records import write_record
    tot = {"drops": 0, "mean_falls_at_drops": 0, "mean_term_over_half": 0}
    same = {}
    for seed in range(10):
        recs = records(seed)
        if len({s for s, _ in recs}) != 18 or len({p for _, p in recs}) != 7 or len(recs) != 126:
            raise RuntimeError(f"seed {seed}: {len(recs)} records under {folder(seed)}, not 18 steps x 7 prompts")
        for (step, _), r in recs.items():
            e, m = np.asarray(r["e1"]), m2(r)
            de, dm = np.diff(e), 0.5 * np.diff(m)
            a = same.setdefault(step, [0, 0])
            a[0] += int((np.sign(de) == np.sign(dm)).sum())
            a[1] += de.size
            if step in STEPS:
                drop = -de / np.abs(e[:-1]) > TOL
                tot["drops"] += int(drop.sum())
                tot["mean_falls_at_drops"] += int((drop & (dm < 0)).sum())
                tot["mean_term_over_half"] += int((drop & (dm / np.where(drop, de, 1.0) > 0.5)).sum())
    share = {s: a / b for s, (a, b) in sorted(same.items())}
    out = {"drops_128_1000": tot, "same_direction_share_by_step": {str(s): v for s, v in share.items()},
           "same_direction_min": min(share.values()), "n_steps": len(share),
           "forward": forward_check(1, 512, records(1))}
    OUT.mkdir(parents=True, exist_ok=True)
    write_record(OUT / "mean.json", out, require=("same_direction_share_by_step",))
    print(json.dumps({k: v for k, v in out.items() if k != "same_direction_share_by_step"}, indent=1))


if __name__ == "__main__":
    main()
