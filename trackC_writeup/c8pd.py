"""
trackC_writeup/c8pd.py — C8′ (d)'s reader (`design-C8pd.md`, frozen 2026-12-21 by Claude, delegated): K3, the records,
heads and E2 on Ft4's states, and R1–R3 on F⅒'s series joined with Ft4's.

The instruments are called unchanged: C4's records (`c4_read._records_of`), the induction scores
(`c4pdf_read.heads`' sequences, seed and scorer: `c4_read.induction_scores`), C10's E2 (`c10_u1.head_e2`) and its
reader (`c10_u1.read_run`), and C4′ (d)+(f)'s rules (`c4pdf_rules`: `transient`, `runs`, `bar_date`,
`label_induction`, `previous`). Every Ft4 state is read only if `done.json` covers it (`check_readable`).

    METS_DATA=<main>/data python -m trackC_writeup.c8pd k3        # GPU, ≈ 1 min: the instruments at F⅒'s 1000
    METS_DATA=<main>/data python -m trackC_writeup.c8pd records    # GPU: records, heads; CPU: E2
    METS_DATA=<main>/data python -m trackC_writeup.c8pd read --upto 2000|4000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from core import train_guard as tg
from core.records import write_record
from trackA_force.a1a import DATA, REPO, V1
from trackC_writeup import c4_close as cc
from trackC_writeup import c4_read as cr
from trackC_writeup import c4pdf_rules as rl
from trackC_writeup import c8pd_train as t

OUT = DATA / "trackC" / "c8pd" / "2026-12-21"
U3C = DATA / "trackC" / "c4pdf" / "2026-11-25-u3c"          # F⅒'s records and heads, 0–1000
GATE = DATA / "trackC" / "c4pdf" / "2026-11-23-u1b" / "gate.json"
C10 = DATA / "trackC" / "c10" / "2026-12-10-u1" / "e2" / "Ft"
RULES_SHA = "284f0d10f5ba"
HEAD_TOL, E2_TOL = 1e-5, 1e-12
UPTOS = (2000, 4000)


class C8pdReadRefused(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for f in ("trackC_writeup/c8pd.py", "trackC_writeup/c8pd_train.py"):
        h.update((REPO / f).read_bytes())
    return h.hexdigest()[:12]


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ft4_dir(root: Path = t.ROOT) -> Path:
    return Path(root).resolve() / t.ARM


def gate() -> dict:
    g = json.loads(GATE.read_text())
    if not g["pass"] or g["rules"] != RULES_SHA or rl.code_sha() != RULES_SHA:
        raise C8pdReadRefused(f"gate pass {g['pass']}, gate rules {g['rules']}, rules now {rl.code_sha()}")
    return g


# ---------------------------------------------------------------- pure: joining and labelling

def joined_states(upto: int) -> List[int]:
    if upto not in UPTOS:
        raise C8pdReadRefused(f"--upto {upto}: the design reads at {UPTOS}")
    return list(rl.GRID_D) + [s for s in t.GRID_E if s <= upto]


def r1_label(tr: dict, states: Sequence[int], upto: int) -> dict:
    """R1 at one τ arm: the first qualifying run's extent; later qualifying runs listed."""
    if not tr["present"]:
        return {"label": "no transient", "runs": tr["runs"]}
    ok = [r for r in tr["runs"] if r[1] - r[0] >= rl.SPAN_MIN]
    later = [list(r) for r in ok[1:]]
    if tr["end"] >= states[-1]:
        return {"label": f"runs to {upto}", "onset": tr["onset"], "end": tr["end"], "later_runs": later}
    nxt = states[states.index(tr["end"]) + 1]
    return {"label": "ends", "onset": tr["onset"], "end": tr["end"], "ends_in": [tr["end"], nxt],
            "later_runs": later, "size": tr.get("size")}


def joint(labels: Dict[str, str]) -> str:
    v = set(labels.values())
    return v.pop() if len(v) == 1 else "mixed"


def outside_counts(mat: np.ndarray) -> List[int]:
    """Beside: per state, prompt-violations at transitions outside {T1, T2}."""
    mat = np.asarray(mat)
    keep = [j for j in range(mat.shape[1]) if j not in rl.END_SET]
    return [int(mat[i, keep].sum()) for i in range(len(mat))]


# ---------------------------------------------------------------- I/O

def _recs(rdir: Path, arm: str, states: Sequence[int]) -> Dict:
    out = {}
    for s in states:
        for p in V1:
            f = cr.rec_path(rdir, arm, s, p)
            if not f.exists():
                raise C8pdReadRefused(f"{f}: missing")
            out[(s, p)] = json.loads(f.read_text())
    return out


def mats(states: Sequence[int], arms: Sequence[str], out: Path = OUT) -> Dict[str, np.ndarray]:
    d_states = [s for s in states if s <= t.FROM]
    e_states = [s for s in states if s > t.FROM]
    rd, re = _recs(U3C, "Ft", d_states), _recs(out, t.ARM, e_states)
    return {k: np.vstack([cc.per_transition(rd, k, d_states), cc.per_transition(re, k, e_states)])
            if e_states else cc.per_transition(rd, k, d_states) for k in arms}


def heads_series(states: Sequence[int], out: Path = OUT) -> Dict[int, np.ndarray]:
    hd = json.loads((U3C / "heads_Ft.json").read_text())["per_step"]
    he = json.loads((out / f"heads_{t.ARM}.json").read_text())["per_step"] if (out / f"heads_{t.ARM}.json").exists() else {}
    res = {}
    for s in states:
        src = hd if s <= t.FROM else he
        if str(s) not in src:
            raise C8pdReadRefused(f"no head scores at {s}")
        res[s] = np.asarray(src[str(s)])
    return res


def e2_series(states: Sequence[int], out: Path = OUT) -> np.ndarray:
    """(heads, states): C10 U1's F⅒ records to 1000, this unit's after; each record's code must be the producer's
    now, or a legacy code C10 maps to it (`c10_u1.record_code_ok`)."""
    from trackC_writeup.c10_u1 import record_code_ok
    cols = []
    for s in states:
        f = (C10 if s <= t.FROM else out / "e2" / t.ARM) / f"step{s}.json"
        if not f.exists():
            raise C8pdReadRefused(f"no E2 record {f}")
        r = json.loads(f.read_text())
        if not record_code_ok(r["code"]):
            raise C8pdReadRefused(f"{f}: code {r['code']} is not the producer's")
        cols.append(np.ravel(r["e2"]))
    return np.array(cols).T


def _seqs(torch, device):
    g = np.random.default_rng(cr.IND_SEED)
    half = g.integers(1000, 50000, (cr.IND_N, cr.IND_LEN))
    return torch.from_numpy(np.concatenate([half, half], 1)).to(device)


def _head_scores(mdl, seqs, torch) -> np.ndarray:
    with torch.no_grad():
        att = mdl(input_ids=seqs, output_attentions=True).attentions
    A = torch.stack(att, 1).float().cpu().numpy()
    sc = np.mean([cr.induction_scores(A[i], cr.IND_LEN) for i in range(cr.IND_N)], 0)
    if not np.isfinite(sc).all():
        raise C8pdReadRefused("a head score is not finite")
    return sc


def k3(a) -> int:
    """The instruments at F⅒'s 1000 reproduce U3c's records and heads and C10's E2 (refuses otherwise)."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoTokenizer
    from trackC_writeup.c10_u1 import head_e2
    torch, device = cr.c._torch_setup()
    g = gate()
    out = Path(a.out) / "k3"
    src = t.FT / "ckpt" / f"step{t.FROM}"
    tok = AutoTokenizer.from_pretrained(cr.TOKENIZER[0], revision=cr.TOKENIZER[1])
    mdl = cr.load_local(src, device)
    cr._records_of(mdl, tok, device, out, "Ft", t.FROM, str(src))
    new, old = _recs(out, "Ft", [t.FROM]), _recs(U3C, "Ft", [t.FROM])
    rec = {k: bool(np.array_equal(cc.per_transition(new, k, [t.FROM]), cc.per_transition(old, k, [t.FROM])))
           for k in g["gated_arms"]}
    sc = _head_scores(mdl, _seqs(torch, device), torch)
    ref = np.asarray(json.loads((U3C / "heads_Ft.json").read_text())["per_step"][str(t.FROM)])
    hdiff = float(np.max(np.abs(sc - ref)))
    del mdl
    torch.cuda.empty_cache()
    e2 = np.asarray(head_e2(cr.load_local(src, "cpu")))
    e2_ref = np.asarray(json.loads((C10 / f"step{t.FROM}.json").read_text())["e2"])
    ediff = float(np.max(np.abs(e2 - e2_ref)))
    ok = all(rec.values()) and hdiff <= HEAD_TOL and ediff <= E2_TOL
    res = {"code": code_sha(), "pass": bool(ok), "records_equal": rec, "heads_max_abs": hdiff, "head_tol": HEAD_TOL,
           "e2_max_abs": ediff, "e2_tol": E2_TOL, "src": str(src)}
    write_record(Path(a.out) / "k3.json", res, require=(("records_equal",),),
                 allow_constant={"records_equal": "every τ arm's matrix equal to U3c's is the pass"})
    print(json.dumps({"K3": ok, "heads_max_abs": hdiff, "e2_max_abs": ediff, "records": rec}), flush=True)
    if not ok:
        raise C8pdReadRefused(f"K3 failed: {res}")
    return 0


def records(a) -> int:
    """Records, head scores and E2 on every Ft4 state ``done.json`` covers (resumes; refuses mixed code)."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoTokenizer
    from trackC_writeup.c10_u1 import head_e2
    if not (Path(a.out) / "k3.json").exists() or not json.loads((Path(a.out) / "k3.json").read_text())["pass"]:
        raise C8pdReadRefused("K3 has not passed")
    torch, device = cr.c._torch_setup()
    out, d = Path(a.out), ft4_dir(Path(a.root))
    tok = AutoTokenizer.from_pretrained(cr.TOKENIZER[0], revision=cr.TOKENIZER[1])
    seqs = _seqs(torch, device)
    hf = out / f"heads_{t.ARM}.json"
    heads = json.loads(hf.read_text())["per_step"] if hf.exists() else {}
    edir = out / "e2" / t.ARM
    edir.mkdir(parents=True, exist_ok=True)
    done = []
    for s in t.GRID_E:
        p = d / "ckpt" / f"step{s}"
        if not p.exists():
            continue
        tg.check_readable(d, s)
        need_rec = not all(cr.rec_path(out, t.ARM, s, q).exists() for q in V1)
        if need_rec or str(s) not in heads:
            mdl = cr.load_local(p, device)
            if need_rec:
                cr._records_of(mdl, tok, device, out, t.ARM, s, str(p))
            if str(s) not in heads:
                heads[str(s)] = _head_scores(mdl, seqs, torch).tolist()
            del mdl
            torch.cuda.empty_cache()
        ef = edir / f"step{s}.json"
        if not ef.exists():
            from trackC_writeup.c10_u1 import producer_sha
            write_record(ef, {"run": t.ARM, "step": s, "code": producer_sha(), "src": str(p),
                              "e2": head_e2(cr.load_local(p, "cpu"))}, require=(("e2",),), indent=None)
        done.append(s)
    write_record(hf, {"code": cc.code_sha(), "reader": code_sha(), "len": cr.IND_LEN, "n": cr.IND_N,
                      "seed": cr.IND_SEED, "model": t.ARM, "per_step": heads}, require=(("per_step",),))
    print(json.dumps({"arm": t.ARM, "states": len(done), "last": done[-1] if done else None}), flush=True)
    return 0


def beside_log(d: Path, upto: int) -> dict:
    """Beside (design "Readings"): Ft4's loss and pre-clip gradient norm, the last logged line per update."""
    by = {}
    for line in (d / "train_log.jsonl").read_text().splitlines():
        r = json.loads(line)
        if "step" in r:
            by[int(r["step"])] = (float(r["loss"]), float(r["grad_norm"]))
    want = range(t.FROM + 1, upto + 1)
    if any(s not in by for s in want):
        raise C8pdReadRefused(f"Ft4's log misses updates in {t.FROM + 1}–{upto}")
    def win(a, b):
        L = np.array([by[s][0] for s in range(a, b + 1)])
        G = np.array([by[s][1] for s in range(a, b + 1)])
        return {"loss_median": float(np.median(L)), "loss_last": float(L[-1]), "grad_norm_median": float(np.median(G))}
    return {"at_states": {str(s): list(by[s]) for s in t.GRID_E if s <= upto},
            "windows": {f"{a}-{b}": win(a, b) for a, b in ((1001, 2000), (2001, 4000)) if b <= upto}}


def known_answers(arms: Sequence[str], out: Path = OUT) -> dict:
    """K0 (refuses): on F⅒'s own series to 1000, rule T gives U3c's transient at every τ arm, and C10's reader
    gives C10 U1's d and s*."""
    from trackC_writeup.c10_u1 import read_run, RUN_INDEX, SEED
    d_states = list(rl.GRID_D)
    Md = mats(d_states, arms, out)
    u3c = json.loads((U3C / "reading.json").read_text())["d1"]["cells"]
    t_ok = {}
    for k in arms:
        mine, theirs = rl.transient(Md[k], d_states), u3c[k]["Ft"]["transient"]
        t_ok[k] = all(mine.get(x) == theirs.get(x) for x in ("present", "onset", "end", "size")) and \
            [list(r) for r in mine["runs"]] == [list(r) for r in theirs["runs"]]
    c10 = json.loads((C10.parent.parent / "read.json").read_text())["rows"]["Ft"]
    r = read_run(e2_series(d_states, out), d_states, [SEED, RUN_INDEX["Ft"]])
    c_ok = r["s_star"] == c10["s_star"] and abs(r["d"] - c10["d"]) <= 1e-12
    if not (all(t_ok.values()) and c_ok):
        raise C8pdReadRefused(f"K0: rule T {t_ok}; C10 s* {r['s_star']} / {c10['s_star']}, d {r['d']} / {c10['d']}")
    return {"pass": True, "rule_T_equal": t_ok, "c10": {"s_star": r["s_star"], "d": r["d"]}}


def read(a) -> int:
    """R1–R3 on the joined series cut at ``upto`` (2000: the interim description; 4000: the reading)."""
    from trackC_writeup.c10_u1 import read_run, RUN_INDEX, SEED
    g = gate()
    out, upto = Path(a.out), a.upto
    d = ft4_dir(Path(a.root))
    tg.check_readable(d, upto)
    states = joined_states(upto)
    arms = tuple(g["gated_arms"])
    k0 = known_answers(arms, out)
    M = mats(states, arms, out)
    r1 = {}
    for k in arms:
        tr = rl.transient(M[k], states)
        r1[k] = {**r1_label(tr, states, upto), "beside_outside_counts": outside_counts(M[k])}
    hs = heads_series(states, out)
    top = [float(np.max(hs[s])) for s in states]
    date = rl.bar_date(top, states, g["G-I"]["b"])
    prev = rl.previous(states, date) if date else None
    r2 = {**rl.label_induction(date, rl.RATES["Ft"], upto, prev=prev), "b": g["G-I"]["b"],
          "beside_no_crossing": (f"no crossing by {upto}" + (", the dose band's end" if upto == 4000 else ""))
          if date is None else None,
          "top_head_at_upto": list(map(int, np.unravel_index(int(np.argmax(hs[upto])), hs[upto].shape))),
          "beside_top_series": top}
    E = e2_series(states, out)
    r3 = read_run(E, states, [SEED, RUN_INDEX["Ft"]])     # C10 U1's seed convention
    res = {"design": "trackC_writeup/design-C8pd.md", "code": code_sha(), "rules": rl.code_sha(), "upto": upto,
           "interim": upto != 4000, "states": states,
           "input": {"gate": str(GATE), "gate_sha256": _sha(GATE), "u3c": str(U3C), "out": str(out),
                     "ft4": str(d), "k3_sha256": _sha(out / "k3.json")},
           "K0": k0, "R1": {"per_tau": r1, "joint": joint({k: v["label"] for k, v in r1.items()})},
           "R2": r2, "R3": r3, "beside_log": beside_log(d, upto)}
    write_record(out / f"reading_{upto}.json", res, require=(("R1",), ("R3", "m")))
    print(json.dumps({"upto": upto, "R1": res["R1"]["joint"], "R2": r2["label"], "R3": {"d": r3["d"],
                      "s_star": r3["s_star"], "readable": r3["readable"]}}), flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="c8pd")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("k3", "records", "read"):
        q = sub.add_parser(name)
        q.add_argument("--out", default=str(OUT))
        q.add_argument("--root", default=str(t.ROOT))
        if name == "read":
            q.add_argument("--upto", type=int, required=True, choices=UPTOS)
    a = p.parse_args(argv)
    return {"k3": k3, "records": records, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
