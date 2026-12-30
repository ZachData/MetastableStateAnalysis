"""
Audit (2026-12-30, the user's "More audit"): the timeline's rows E2-E5 on pythia-410m seed 0 (the paper's section 5
table) rebuilt from the released weights by code that imports none of A3's or C9's: own forward passes (float32,
eager, CPU: the GPU is training), own head slicing for E2 (the 12-28 audit's `e2_heads`), own induction pairs, own
previous-token score, own effective rank, and the half-point locator written from its text in `a3.py`'s docstring
(no floor: the dates are compared, not the noise). Shared inputs: the released weights and the 7 prompt texts.
Compared with A3 unit 5's stored series (`a3_rows.json`), read only to compare. Tier 1; scores nothing.

E1, E1c (the 12-28 audit) and E10 (analytic) are already checked; E6u, E6b (the n-gram tables) and E8 (the power-law
fit) are not rebuilt here.

    python -m trackC_writeup.audit1230_order measure      # one record per step; resumes
    python -m trackC_writeup.audit1230_order read
"""
import argparse
import json
from pathlib import Path

import numpy as np

from core.config import PROMPTS
from core.record_load import fingerprint
from core.records import write_record
from trackC_writeup.audit1228_c6 import MAX_TOKENS, NAMES
from trackC_writeup.audit1228_ov import e2_heads

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "data" / "trackC" / "audit1230" / "order"
A3 = REPO / "data" / "trackA" / "a3" / "2026-10-20-A3u5" / "a3_rows.json"
MODEL = "EleutherAI/pythia-410m"
STEPS = (0, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000, 2000, 4000, 8000, 16000, 32000, 54000, 143000)
INDUCTION = ((8, 6), (11, 14))
PREV = (5, 2)
DIRECTION = {"E2": -1, "E3": 1, "E4": 1, "E5": -1}
PAPER = {"E5": 8, "E2": 512, "E3": 1000, "E4": 1000}


def strict_pairs(ids: list) -> list:
    """(query, key): the key follows an earlier copy of the query's token, key >= 1, query >= key + 2."""
    where: dict = {}
    out = []
    for q, t in enumerate(ids):
        out += [(q, j + 1) for j in where.get(t, []) if j + 1 >= 1 and q >= j + 3]
        where.setdefault(t, []).append(q)
    return out


def erank_on_sphere(h: np.ndarray) -> float:
    x = h / np.linalg.norm(h, axis=1, keepdims=True)
    s2 = np.linalg.svd(x.astype(np.float64), compute_uv=False) ** 2
    p = s2 / s2.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def one_step(step: int, ids: dict) -> dict:
    import torch
    from transformers import GPTNeoXForCausalLM
    model = GPTNeoXForCausalLM.from_pretrained(MODEL, revision=f"step{step}", torch_dtype=torch.float32,
                                               attn_implementation="eager").eval()
    sd = {k: v for k, v in model.state_dict().items() if "attention" in k}
    e2 = e2_heads(sd, model.config.to_dict())
    rec = {"e2_heads": e2.tolist(), "e2": float(np.median(e2)), "prompts": {}}
    with torch.no_grad():
        for name, x in ids.items():
            o = model.gpt_neox(torch.tensor([x]), output_hidden_states=True, output_attentions=True, use_cache=False)
            ranks = [erank_on_sphere(h[0].numpy()) for h in o.hidden_states]
            pairs = strict_pairs(x)
            ind = {f"L{l}H{h}": [float(o.attentions[l][0, h, q, k]) for q, k in pairs] for l, h in INDUCTION}
            a = o.attentions[PREV[0]][0, PREV[1]].numpy()
            rec["prompts"][name] = {"ranks": ranks, "min_rank": min(ranks), "n_pairs": len(pairs),
                                    "ind_sum": {k: sum(v) for k, v in ind.items()},
                                    "prev": float(np.mean([a[i, i - 1] for i in range(1, len(x))]))}
    return rec


def code_sha() -> str:
    here = Path(__file__)
    return fingerprint(__file__, here.with_name("audit1228_ov.py"), here.with_name("audit1228_c6.py"))


def measure() -> None:
    import torch
    from transformers import AutoTokenizer
    torch.set_num_threads(3)
    tok = AutoTokenizer.from_pretrained(MODEL, revision="step143000")
    ids = {n: tok(PROMPTS[n], truncation=True, max_length=MAX_TOKENS)["input_ids"] for n in NAMES}
    OUT.mkdir(parents=True, exist_ok=True)
    for step in STEPS:
        path = OUT / f"step{step}.json"
        if path.exists() and json.loads(path.read_text())["code"] == code_sha():
            continue
        write_record(path, {**one_step(step, ids), "code": code_sha()}, require=("e2", "prompts"))
        print(step, flush=True)


def half_point(series: list, sign: int) -> tuple:
    """(date, share done at 512): delta from step 0 in the row's direction; the reference is the largest delta at
    steps <= 4000; the date is the first step whose delta reaches half of it."""
    x = np.asarray(series) * sign
    d = x - x[0]
    upto = [i for i, s in enumerate(STEPS) if s <= 4000]
    ref = max(d[i] for i in upto)
    return next(STEPS[i] for i in upto if d[i] >= ref / 2), float(d[STEPS.index(512)] / ref)


def read() -> None:
    recs = [json.loads((OUT / f"step{s}.json").read_text()) for s in STEPS]
    if any(r["code"] != code_sha() for r in recs):
        raise SystemExit("a record is of another code; run `measure`")

    def e3(r):
        per = [sum(p["ind_sum"][h] for p in r["prompts"].values()) / sum(p["n_pairs"] for p in r["prompts"].values())
               for h in (f"L{l}H{h}" for l, h in INDUCTION)]
        return float(np.mean(per))

    series = {"E2": [r["e2"] for r in recs], "E3": [e3(r) for r in recs],
              "E4": [float(np.mean([p["prev"] for p in r["prompts"].values()])) for r in recs],
              "E5": [float(np.mean([p["min_rank"] for p in r["prompts"].values()])) for r in recs]}
    stored = json.loads(A3.read_text())["rows"]
    out: dict = {"code": code_sha(), "steps": STEPS, "rows": {}}
    for k, v in series.items():
        a3 = [float(y) for y in stored[k]["series"]]
        date, at512 = half_point(v, DIRECTION[k])
        a3_date, a3_512 = half_point(a3, DIRECTION[k])
        out["rows"][k] = {"series": v, "date": date, "share_at_512": at512, "a3_series": a3, "a3_date": a3_date,
                          "a3_share_at_512": a3_512, "paper_date": PAPER[k],
                          "max_abs_diff": float(np.max(np.abs(np.subtract(v, a3))))}
        print(k, "date", date, "A3", a3_date, "paper", PAPER[k], "| at 512", round(at512, 3), round(a3_512, 3),
              "| max |diff|", f"{out['rows'][k]['max_abs_diff']:.2e}", "| ends", round(v[0], 4), round(v[-1], 4))
    write_record(OUT.parent / "order.json", out, require=("rows",))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["measure", "read"])
    {"measure": measure, "read": read}[ap.parse_args().cmd]()


if __name__ == "__main__":
    main()
