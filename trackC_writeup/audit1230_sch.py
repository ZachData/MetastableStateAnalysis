"""
Audit (2026-12-30, the user's "More audit"): the registered schedule predictions P-SCH1-P-SCH5, P-SCH7 and
P-SCH8 re-read from the trained checkpoints by code that imports none of their producers. The inputs shared with
them are the checkpoints and the prompt texts. Own energies and counts, own induction score (on its own random
sequences), own dating rules written from the registry statements and the designs' rule text. Tier 1; scores
nothing. P-SCH6 and P-SCH9-12 are not rebuilt here.

    python -m trackC_writeup.audit1230_sch measure      # one record per (arm, step); resumes
    python -m trackC_writeup.audit1230_sch read
"""
import argparse
import json
from pathlib import Path

import numpy as np

from core.config import PROMPTS
from core.record_load import fingerprint
from core.records import write_record
from trackC_writeup.audit1228_c6 import MAX_TOKENS, NAMES, energies

REPO = Path(__file__).resolve().parent.parent
RUNS = Path("/run/media/system/HDD_1TB/mets_data")
OUT = REPO / "data" / "trackC" / "audit1230" / "sch"
GRID = (0, 1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 80, 96, 128, 160, 192, 256, 320, 384, 512, 640, 768, 1000, 1250,
        1500, 2000, 3000, 4000)
GRID_D = tuple(range(0, 129, 4)) + tuple(range(144, 657, 16)) + tuple(range(688, 977, 32)) + (1000,)
#: arm -> (checkpoint folder, grid). A0', F' are the reordered pair; Fh and Ft the flat half and tenth rates.
ARMS = {"A0": ("c4/A0", GRID), "F": ("c4/F", GRID), "A0p": ("c4pc/A0p", GRID), "Fp": ("c4pc/Fp", GRID),
        "Fh": ("c4pdf/Fh", GRID_D), "Ft": ("c4pdf/Ft", GRID_D)}
TAUS, TOL_V = (9.61e-05, 1e-4, 3e-4), 1e-3     # the centred arms the statements name as gated; V's threshold
W = 1430
PLATEAU = (1000, 2000, 4000)
N_SEQ, SEQ_LEN, SEQ_SEED = 8, 64, 20261230


def repeated_sequences() -> np.ndarray:
    """(8, 128): 64 random ids then the same 64 again; this audit's own draw."""
    first = np.random.default_rng(SEQ_SEED).integers(100, 50000, (N_SEQ, SEQ_LEN))
    return np.concatenate([first, first], 1)


def induction(attentions) -> np.ndarray:
    """(layers, heads): mean attention from each second-copy position i to position i - SEQ_LEN + 1."""
    i = np.arange(SEQ_LEN, 2 * SEQ_LEN)
    return np.stack([a.numpy()[:, :, i, i - SEQ_LEN + 1].mean((0, 2)) for a in attentions])


def one_state(path: Path, ids: dict) -> dict:
    import torch
    from transformers import GPTNeoXForCausalLM
    model = GPTNeoXForCausalLM.from_pretrained(str(path), torch_dtype=torch.float32,
                                               attn_implementation="eager").eval()
    e = {}
    with torch.no_grad():
        for name, x in ids.items():
            hs = model.gpt_neox(torch.tensor([x]), output_hidden_states=True, use_cache=False).hidden_states
            both = [energies(h[0].numpy()) for h in hs]
            e[name] = {"e1": [a for a, _ in both], "e1c": [b for _, b in both]}
        att = model.gpt_neox(torch.from_numpy(repeated_sequences()), output_attentions=True,
                             use_cache=False).attentions
    return {"e": e, "ind": induction(att).tolist()}


def code_sha() -> str:
    return fingerprint(__file__, Path(__file__).with_name("audit1228_c6.py"))


def measure() -> None:
    import torch
    from transformers import AutoTokenizer
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-410m", revision="step143000")
    ids = {n: tok(PROMPTS[n], truncation=True, max_length=MAX_TOKENS)["input_ids"] for n in NAMES}
    OUT.mkdir(parents=True, exist_ok=True)
    for arm, (folder, grid) in ARMS.items():
        for step in grid:
            path = OUT / f"{arm}_step{step}.json"
            if path.exists() and json.loads(path.read_text())["code"] == code_sha():
                continue
            rec = one_state(RUNS / folder / "ckpt" / f"step{step}", ids)
            write_record(path, {**rec, "code": code_sha()}, require=("e", "ind"))
            print(arm, step, flush=True)


def load(arm: str) -> dict:
    recs = {s: json.loads((OUT / f"{arm}_step{s}.json").read_text()) for s in ARMS[arm][1]}
    if any(r["code"] != code_sha() for r in recs.values()):
        raise SystemExit(f"{arm}: a record is of another code; run `measure`")
    return recs


def violated(recs, step: int, key: str, tol: float) -> np.ndarray:
    """(transitions,): the number of prompts whose energy drops by more than ``tol`` (relative) at each."""
    e = np.array([recs[step]["e"][n][key] for n in NAMES])
    return ((e[:, :-1] - e[:, 1:]) / np.abs(e[:, :-1]) > tol).sum(0)


def majority(recs, step: int, key: str, tol: float) -> set:
    return {int(i) for i in np.flatnonzero(violated(recs, step, key, tol) > 3.5)}


def half_rise(values: dict) -> tuple:
    """(plateau, date): the median at 1000, 2000, 4000 and the first grid step at or above half of it."""
    p = float(np.median([values[s] for s in PLATEAU]))
    if p <= 0 or values[0] >= p / 2:
        return p, None
    return p, next((s for s in sorted(values) if values[s] >= p / 2), None)


def count_date(recs, key: str, tol: float) -> tuple:
    return half_rise({s: int(violated(recs, s, key, tol).sum()) for s in recs})


def top_head(recs, step: int) -> tuple:
    a = np.array(recs[step]["ind"])
    layer, head = np.unravel_index(int(a.argmax()), a.shape)
    return float(a.max()), f"L{layer}H{head}", int(layer)


def rho_at(t: int) -> float:
    i = GRID.index(t)
    return max(1.25, t / GRID[i - 1], GRID[i + 1] / t)


def schedule_label(t_f: int, t_a0: int) -> str:
    r = rho_at(t_a0)
    lo, hi = t_a0 / r, t_a0 * r
    step, cum = lo <= t_f <= hi, lo * lo / (2 * W) <= t_f <= hi * hi / (2 * W)
    if hi > W or hi * hi / (2 * W) >= lo:
        return "A0 past the separable range"
    return "both" if step and cum else "consistent with step" if step else \
        "consistent with cumulative" if cum else "neither"


def transient_at_majority(recs, key: str, tol: float) -> list:
    """L7: the transitions majority-violated at some step <= 1000 and not in the 4000 majority set."""
    end = majority(recs, 4000, key, tol)
    return sorted(set().union(*(majority(recs, s, key, tol) for s in recs if s <= 1000)) - end)


def transient_run(recs, key: str, tol: float) -> list:
    """Rule T: (first, last) of each run of consecutive saved states with a transition outside {T1, T2} majority
    violated that spans >= 16 updates."""
    runs, cur = [], []
    for s in sorted(recs):
        if majority(recs, s, key, tol) - {1, 2}:
            cur.append(s)
            continue
        runs, cur = runs + [cur], []
    runs.append(cur)
    return [(r[0], r[-1]) for r in runs if r and r[-1] - r[0] >= 16]


def read() -> None:
    arms = {a: load(a) for a in ARMS}
    out: dict = {"code": code_sha()}

    dates = {a: {"V": count_date(arms[a], "e1", TOL_V),
                 **{f"{t:.3g}": count_date(arms[a], "e1c", t) for t in TAUS},
                 "induction": half_rise({s: top_head(arms[a], s)[0] for s in arms[a]})}
             for a in ("A0", "F", "A0p", "Fp")}
    out["dates"] = dates
    out["P-SCH1"] = {f"{t:.3g}": {"A0": dates["A0"][f"{t:.3g}"][1], "F": dates["F"][f"{t:.3g}"][1],
                                  "label": schedule_label(dates["F"][f"{t:.3g}"][1], dates["A0"][f"{t:.3g}"][1])}
                     for t in TAUS}
    labels = {v["label"] for v in out["P-SCH1"].values()}
    out["P-SCH1"]["holds"] = labels == {"consistent with cumulative"}

    l7 = {f"{t:.3g}": {a: {"transient": transient_at_majority(arms[a], "e1c", t),
                           "end": sorted(majority(arms[a], 4000, "e1c", t))} for a in ("A0p", "Fp")} for t in TAUS}
    out["P-SCH2"] = {**l7, "holds": all(c["Fp"]["transient"] and not c["A0p"]["transient"]
                                        and c["Fp"]["end"] == c["A0p"]["end"] == [1, 2] for c in l7.values())}

    l8 = {str(s): {a: sorted(majority(arms[a], s, "e1", TOL_V)) for a in ("A0p", "Fp")} for s in PLATEAU}
    out["P-SCH3"] = {**l8, "holds": all(c["A0p"] and c["Fp"] and min(c["Fp"]) == min(c["A0p"]) - 1
                                        for c in l8.values())}

    def m_cum(t):
        return t * t / (2 * W)

    ta, tf = dates["A0p"]["induction"][1], dates["Fp"]["induction"][1]
    d_ind = abs(np.log(tf / m_cum(ta)))
    cent = {f"{t:.3g}": float(abs(np.log(dates["Fp"][f"{t:.3g}"][1] / m_cum(dates["A0p"][f"{t:.3g}"][1]))))
            for t in TAUS}
    out["P-SCH4"] = {"t_A0p": ta, "t_Fp": tf, "bound_i": ta ** 1.5 / np.sqrt(2 * W), "d_induction": float(d_ind),
                     "d_centred": cent,
                     "holds": bool(tf < ta ** 1.5 / np.sqrt(2 * W) and all(d_ind < v for v in cent.values()))}

    heads = {a: top_head(arms[a], 4000)[1:] for a in ("A0", "F", "A0p", "Fp")}
    out["P-SCH5"] = {"top_at_4000": {a: h[0] for a, h in heads.items()},
                     "holds": heads["Fp"][1] == 2 and heads["A0p"][1] in (3, 4)}

    rt = {f"{t:.3g}": {a: transient_run(arms[a], "e1c", t) for a in ("Fh", "Ft")} for t in TAUS}
    out["P-SCH7"] = {**rt, "holds": all(bool(c["Fh"]) and not c["Ft"] for c in rt.values())}

    bar = float(np.median([dates[a]["induction"][0] for a in ("A0", "F", "A0p", "Fp")])) / 2
    steps = sorted(arms["Fh"])
    hit = next((s for s in steps if top_head(arms["Fh"], s)[0] >= bar), None)
    prev = None if hit is None or hit == steps[0] else steps[steps.index(hit) - 1]
    out["P-SCH8"] = {"bar": bar, "interval": [prev, hit],
                     "holds": bool(prev is not None and prev >= 409.6 and hit <= 800)}

    write_record(OUT.parent / "sch.json", out, require=("dates",),
                 allow_constant={"dates": "a date may coincide across arms"})
    for k in ("P-SCH1", "P-SCH2", "P-SCH3", "P-SCH4", "P-SCH5", "P-SCH7", "P-SCH8"):
        print(k, "holds" if out[k]["holds"] else "does not hold",
              json.dumps({a: b for a, b in out[k].items() if a != "holds"}))
    print("dates", json.dumps({a: {k: v[1] for k, v in d.items()} for a, d in dates.items()}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["measure", "read"])
    {"measure": measure, "read": read}[ap.parse_args().cmd]()


if __name__ == "__main__":
    main()
