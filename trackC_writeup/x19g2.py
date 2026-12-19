"""X19g″: what `L7H8` does (`design-X19g2.md`, frozen before any output).

    METS_DATA=<main>/data python -m trackC_writeup.x19g2 pass     # GPU; one record per step
    METS_DATA=<main>/data python -m trackC_writeup.x19g2 gate     # CPU; the plants through the rule
    METS_DATA=<main>/data python -m trackC_writeup.x19g2 read     # CPU; needs the gate

Per head: the OV self-readout (S−, S+: share of sources whose own id is among the 10 most lowered / raised direct
logits), prediction-led attention R on the v1 prompts, attention classes on S2's repeated-token probe; a label by
the design's rule. Tier 1, unregistered, description.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from core.records import write_record
from trackB_circuit.b2a import REPO
from trackC_writeup import c10_u1 as u1

OUT = u1.DATA / "trackC" / "x19g2" / "2026-12-19"
W3_DIR = u1.DATA / "trackC" / "x19p" / "2026-12-17-g3"      # X19g′'s records of record (base NLL, W3)
STEPS = (1000, 2000, 4000, 8000, 16000, 32000, 143000)
READ_STEP = 8000
TARGET = "L7H8"
CONTROL = "L12H12"                                          # Dahiya & Blondin 2026's 410M suppressor
HEADS = tuple(f"L7H{h}" for h in range(16)) + ("L5H2", "L8H6", "L12H5", CONTROL)
KNOWN_LAYERS = (5, 7, 8, 12)
TOPK = 10                                                   # McDougall's top-10; also T_i's size
S_BAR, S_RATIO, R_BAR = 0.25, 2.0, 2.0                      # placed (design "The rule")
NULL_BAR = 0.01
P_REP = 96                                                  # S2's probe: 96 ids, repeated once
CLASSES = ("prev", "dup", "ind", "first", "self", "other")
KA_TOL, ROW_TOL, NLL_TOL = 1e-4, 1e-5, 1e-5
CHUNK = 256


class X19g2Error(RuntimeError):
    pass


def parse(name: str) -> Tuple[int, int]:
    l, h = name[1:].split("H")
    return int(l), int(h)


# ---------------------------------------------------------------- pure readouts (tested; the gate runs these too)


def self_ranks(logits: np.ndarray, ids: Sequence[int]) -> np.ndarray:
    """Ascending rank of each row's own id (0 = the most lowered logit). Ties count against the id (conservative)."""
    logits = np.asarray(logits)
    ids = np.asarray(ids)
    own = logits[np.arange(len(ids)), ids]
    return (logits < own[:, None]).sum(axis=1)


def s_pm(ranks: np.ndarray, V: int, k: int = TOPK) -> Tuple[float, float]:
    ranks = np.asarray(ranks)
    if ranks.size == 0:
        raise X19g2Error("no sources")
    return float(np.mean(ranks < k)), float(np.mean(ranks >= V - k))


def pred_sets(ids: Sequence[int], top: np.ndarray) -> List[np.ndarray]:
    """S_i = {1 ≤ j ≤ i : id_j ∈ T_i} for each destination i (S_0 empty)."""
    ids = np.asarray(ids)
    out = [np.zeros(0, int)]
    for i in range(1, len(ids)):
        hit = np.isin(ids[1:i + 1], top[i])
        out.append(np.nonzero(hit)[0] + 1)
    return out


def pred_PC(A: np.ndarray, S: List[np.ndarray]) -> Tuple[float, float]:
    """P (mass on predicted-token sources) and C (the head's non-first mass spread evenly over 1..i), summed over
    destinations with a non-empty S_i."""
    P = C = 0.0
    for i in range(1, A.shape[0]):
        if len(S[i]) == 0:
            continue
        P += float(A[i, S[i]].sum())
        C += float((1.0 - A[i, 0]) * len(S[i]) / i)
    return P, C


def probe_classes(A: np.ndarray, rep: int = P_REP) -> Dict[str, float]:
    """Mean mass per class over destinations i ∈ [rep+1, 2·rep−1] of one probe sequence's (2·rep, 2·rep) pattern."""
    n = A.shape[0]
    if n != 2 * rep:
        raise X19g2Error(f"probe length {n}, expected {2 * rep}")
    acc = {c: 0.0 for c in CLASSES}
    dst = range(rep + 1, n)
    for i in dst:
        idx = {"prev": i - 1, "dup": i - rep, "ind": i - rep + 1, "first": 0, "self": i}
        tot = 0.0
        for c, j in idx.items():
            acc[c] += float(A[i, j])
            tot += float(A[i, j])
        acc["other"] += float(A[i, :i + 1].sum()) - tot
    return {c: v / len(dst) for c, v in acc.items()}


def ov_class(sm: float, sp: float) -> str:
    if sm >= S_BAR and sm >= S_RATIO * sp:
        return "suppressor"
    if sp >= S_BAR and sp >= S_RATIO * sm:
        return "copier"
    return "neither"


def att_class(classes: Dict[str, float]) -> str:
    return max(CLASSES, key=lambda c: classes[c])


def label(sm: float, sp: float, R: float, classes: Dict[str, float]) -> str:
    """The design's rule, first match wins."""
    ov, cl = ov_class(sm, sp), att_class(classes)
    if ov == "suppressor" and R >= R_BAR:
        return "copy suppression"
    if ov == "suppressor" and cl == "ind":
        return "anti-induction"
    if ov == "suppressor":
        return "negative copying"
    if ov == "copier" and cl == "ind":
        return "induction (copying)"
    if ov == "copier":
        return "copying"
    return f"neither (attends: {cl})"


def readout_matrix(W_U: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """L: w ↦ W_U (γ ⊙ (w − mean w)), as a (V, d) matrix."""
    d = W_U.shape[1]
    C = np.eye(d) - np.ones((d, d)) / d
    return (W_U * gamma[None, :]) @ C


def minus_plant(L: np.ndarray, ids: Sequence[int], norm: float, Gp: np.ndarray = None) -> np.ndarray:
    """−c·L⁺e_id per id, each row scaled to ``norm`` (L⁺ = (LᵀL)⁺Lᵀ)."""
    if Gp is None:
        Gp = np.linalg.pinv(L.T @ L)
    W = -(L[np.asarray(ids)] @ Gp)                    # rows (L⁺ e_id)ᵀ = L[id] (LᵀL)⁺, Gp symmetric
    return W * (norm / np.linalg.norm(W, axis=1, keepdims=True))


# ---------------------------------------------------------------- code identity


def code_sha() -> str:
    h = hashlib.sha256()
    for p in ("trackC_writeup/x19g2.py", "trackS_subspace/s2.py"):
        h.update((REPO / p).read_bytes())
    return h.hexdigest()[:12]


def meas_sha() -> str:
    """The measurement: the pass and the readouts it calls, and the configuration. A reader-only edit leaves it."""
    h = hashlib.sha256((REPO / "trackS_subspace/s2.py").read_bytes())
    for f in (run, step_pass, head_writes, known_answers, self_ranks, s_pm, pred_sets, pred_PC, probe_classes,
              readout_matrix, minus_plant):
        h.update(inspect.getsource(f).encode())
    h.update(repr({"STEPS": STEPS, "HEADS": HEADS, "TOPK": TOPK, "P_REP": P_REP}).encode())
    return h.hexdigest()[:12]


# ---------------------------------------------------------------- the pass (GPU)


def head_writes(lay, x, h: int):
    """(n, d) w_j = W_O,h (W_V,h LN1(x_j) + b_V,h) for one layer input x (n, d), torch, S2's fused-QKV layout."""
    att = lay.attention
    k = att.head_size
    H = att.query_key_value.weight.shape[0] // (3 * k)
    z = lay.input_layernorm(x)
    W = att.query_key_value.weight.view(H, 3, k, -1)[h, 2]
    b = att.query_key_value.bias.view(H, 3, k)[h, 2]
    WO = att.dense.weight[:, h * k:(h + 1) * k]
    return (z @ W.T + b) @ WO.T


def known_answers(model, ids, step: int) -> Dict:
    """(i) the heads' writes, weighted by their patterns, plus the dense bias rebuild each known layer's attention
    output; (ii) rows sum to 1."""
    import torch
    layers = model.gpt_neox.layers
    caught = {}
    hooks = [layers[l].attention.register_forward_hook(
        lambda m, a, o, l=l: caught.__setitem__(l, o[0].detach())) for l in KNOWN_LAYERS]
    try:
        o = model(ids, output_hidden_states=True, output_attentions=True)
    finally:
        for hk in hooks:
            hk.remove()
    res = {"rebuild_rel": {}, "row_dev": 0.0}
    for l in KNOWN_LAYERS:
        lay, x, A = layers[l], o.hidden_states[l][0], o.attentions[l][0]
        H = A.shape[0]
        tot = lay.attention.dense.bias.clone().expand(x.shape[0], -1).clone()
        for h in range(H):
            tot = tot + A[h] @ head_writes(lay, x, h)
        ref = caught[l][0]
        res["rebuild_rel"][str(l)] = float((tot - ref).norm() / ref.norm())
    for A in o.attentions:
        res["row_dev"] = max(res["row_dev"], float((A.sum(-1) - 1).abs().max()))
    ok = max(res["rebuild_rel"].values()) <= KA_TOL and res["row_dev"] <= ROW_TOL
    res["ok"] = bool(ok)
    if not ok:
        raise X19g2Error(f"step {step}: known answers (i)/(ii) fail: {res}")
    return res


def step_pass(model, tok, inp, step: int) -> Dict:
    import torch
    V = len(tok)
    layers = model.gpt_neox.layers
    W_U = model.embed_out.weight[:V].detach()
    gam = model.gpt_neox.final_layer_norm.weight.detach()

    def readout(w):                                             # (n, d) → (n, V)
        return ((w - w.mean(-1, keepdim=True)) * gam) @ W_U.T

    def ranks_of(w, ids):
        out = []
        for a in range(0, w.shape[0], CHUNK):
            lg = readout(w[a:a + CHUNK])
            own = lg.gather(1, ids[a:a + CHUNK, None])
            out.append((lg < own).sum(1).cpu().numpy())
        return np.concatenate(out)

    rec = {"V": V, "heads": {}, "plants": {}, "nll": {}}
    acc = {n: {"r_v1": [], "r_probe": [], "P": 0.0, "C": 0.0, "wn": [], "cls": []} for n in HEADS}
    tgt = {"ids": [], "S": [], "A0": [], "pos": []}               # the target's own positions for the plants
    with torch.no_grad():
        for p, ids in inp.v1.items():
            o = model(ids, output_hidden_states=True, output_attentions=True)
            lp = torch.log_softmax(o.logits[0, :-1].float(), -1)
            rec["nll"][p] = float(-lp.gather(-1, ids[0, 1:, None]).mean())
            top = o.logits[0, :, :V].topk(TOPK, -1).indices.cpu().numpy()
            idn = ids[0].cpu().numpy()
            S = pred_sets(idn, top)
            for n in HEADS:
                l, h = parse(n)
                w = head_writes(layers[l], o.hidden_states[l][0], h)
                acc[n]["r_v1"].append(ranks_of(w[1:], ids[0, 1:]))
                acc[n]["wn"].append(w[1:].norm(dim=-1).cpu().numpy())
                A = o.attentions[l][0, h].double().cpu().numpy()
                P, C = pred_PC(A, S)
                acc[n]["P"] += P
                acc[n]["C"] += C
                if n == TARGET:
                    tgt["ids"].append(idn)
                    tgt["S"].append(S)
                    tgt["A0"].append(A[:, 0].copy())
            del o
        o = model(inp.probe, output_hidden_states=True, output_attentions=True)
        pid = inp.probe
        for n in HEADS:
            l, h = parse(n)
            x = o.hidden_states[l]
            for s in range(pid.shape[0]):
                w = head_writes(layers[l], x[s], h)
                acc[n]["r_probe"].append(ranks_of(w[1:], pid[s, 1:]))
                acc[n]["cls"].append(probe_classes(o.attentions[l][s, h].double().cpu().numpy()))
        del o
        # the plants' OV readouts (on the target's v1 source ids, norm-matched)
        Lm = readout_matrix(W_U.double().cpu().numpy(), gam.double().cpu().numpy())
        Gp = np.linalg.pinv(Lm.T @ Lm)
        src = np.concatenate([i[1:] for i in tgt["ids"]])
        norm = float(np.median(np.concatenate(acc[TARGET]["wn"])))
        dev = W_U.device
        minus = torch.as_tensor(minus_plant(Lm, src, norm, Gp), dtype=torch.float32, device=dev)
        src_t = torch.as_tensor(src, device=dev)
        g = torch.Generator(device="cpu").manual_seed(19122)
        null = torch.randn(len(src), Lm.shape[1], generator=g).to(dev)
        null = null * (norm / null.norm(dim=-1, keepdim=True))
        for nm, w in (("minus", minus), ("plus", -minus), ("null", null)):
            sm, sp = s_pm(ranks_of(w, src_t), V)
            rec["plants"][nm] = {"S_minus": sm, "S_plus": sp}
    # the attention plants on the target's positions
    Pp = Cp = Pe = Ce = 0.0
    for idn, S, a0 in zip(tgt["ids"], tgt["S"], tgt["A0"]):
        n = len(idn)
        Ap, Ae = np.zeros((n, n)), np.zeros((n, n))
        for i in range(n):
            Ap[i, 0] = Ae[i, 0] = a0[i]
            if i == 0:
                continue
            Ae[i, 1:i + 1] = (1 - a0[i]) / i
            if len(S[i]):
                Ap[i, S[i]] = (1 - a0[i]) / len(S[i])
        a, b = pred_PC(Ap, S)
        Pp, Cp = Pp + a, Cp + b
        a, b = pred_PC(Ae, S)
        Pe, Ce = Pe + a, Ce + b
    rec["plants"]["pred"] = {"P": Pp, "C": Cp, "R": Pp / Cp}
    rec["plants"]["even"] = {"P": Pe, "C": Ce, "R": Pe / Ce}
    for n in HEADS:
        a = acc[n]
        r1, r2 = np.concatenate(a["r_v1"]), np.concatenate(a["r_probe"])
        sm, sp = s_pm(r1, V)
        pm, pp = s_pm(r2, V)
        rec["heads"][n] = {"S_minus": sm, "S_plus": sp, "n_src": int(r1.size), "median_rank": float(np.median(r1)),
                           "P": a["P"], "C": a["C"], "R": a["P"] / a["C"],
                           "w_norm_median": float(np.median(np.concatenate(a["wn"]))),
                           "classes": {c: float(np.mean([d[c] for d in a["cls"]])) for c in CLASSES},
                           "S_minus_probe": pm, "S_plus_probe": pp}
    return rec


def w3_nll(step: int):
    path = W3_DIR / f"x19pg_{step}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())["known"]["W3"]["unhooked"]["nll"]


def run(out: Path) -> None:
    import gc
    import torch
    from core.lm_loading import resolve_lm_entry
    from trackS_subspace import s2
    out.mkdir(parents=True, exist_ok=True)
    for step in STEPS:
        path = out / f"x19g2_{step}.json"
        if path.exists():
            old = json.loads(path.read_text())
            if old.get("meas") != meas_sha():
                raise X19g2Error(f"{path} was written by another measurement ({old.get('meas')}); move it aside")
            continue
        t0 = time.time()
        model, tok = s2.load(step)
        inp = s2.Inputs(tok, "cuda")
        with torch.no_grad():
            ka = known_answers(model, next(iter(inp.v1.values())), step)
        rec = step_pass(model, tok, inp, step)
        nll = float(np.mean(list(rec["nll"].values())))
        ref = w3_nll(step)
        ka["nll"] = nll
        ka["nll_w3"] = ref
        if ref is not None and abs(nll - ref) > NLL_TOL:
            raise X19g2Error(f"step {step}: base NLL {nll} against X19g′'s W3 {ref} (known answer iii)")
        rec.update({"step": step, "code": code_sha(), "meas": meas_sha(), "known": ka,
                    "revision": s2.snapshot(resolve_lm_entry(f"pythia-410m-step{step}")), "seconds": time.time() - t0,
                    "device": torch.cuda.get_device_name(0), "torch": torch.__version__})
        write_record(path, rec, require=(("heads",), ("plants",)))
        print(f"step {step}: {TARGET} S− {rec['heads'][TARGET]['S_minus']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- gate and read (CPU)


def _records(out: Path) -> Dict[int, Dict]:
    recs = {}
    for step in STEPS:
        path = out / f"x19g2_{step}.json"
        if not path.exists():
            raise X19g2Error(f"missing {path}")
        r = json.loads(path.read_text())
        if r.get("meas") != meas_sha():
            raise X19g2Error(f"{path}: measurement {r.get('meas')} is not this code's {meas_sha()}")
        recs[step] = r
    return recs


def gate_step(r: Dict) -> Dict:
    pl = r["plants"]
    one = {c: 0.0 for c in CLASSES}
    ind, prev = dict(one, ind=1.0), dict(one, prev=1.0)
    m, p, nu = pl["minus"], pl["plus"], pl["null"]
    got = {"minus+pred+ind": label(m["S_minus"], m["S_plus"], pl["pred"]["R"], ind),
           "minus+even+ind": label(m["S_minus"], m["S_plus"], pl["even"]["R"], ind),
           "plus+even+ind": label(p["S_minus"], p["S_plus"], pl["even"]["R"], ind),
           "null+even+prev": label(nu["S_minus"], nu["S_plus"], pl["even"]["R"], prev)}
    want = {"minus+pred+ind": "copy suppression", "minus+even+ind": "anti-induction",
            "plus+even+ind": "induction (copying)", "null+even+prev": "neither (attends: prev)"}
    null_ok = nu["S_minus"] < NULL_BAR and nu["S_plus"] < NULL_BAR
    return {"got": got, "want": want, "null_below_bar": bool(null_ok),
            "passes": bool(null_ok and all(got[k] == want[k] for k in want))}


def gate(a) -> int:
    recs = _records(Path(a.out))
    res = {"design": "trackC_writeup/design-X19g2.md", "code": code_sha(), "meas": meas_sha(),
           "steps": {str(s): gate_step(r) for s, r in recs.items()},
           "record_sha256": {str(s): hashlib.sha256((Path(a.out) / f"x19g2_{s}.json").read_bytes()).hexdigest()
                             for s in recs}}
    res["n_pass"] = sum(v["passes"] for v in res["steps"].values())
    res["passes_read_step"] = bool(res["steps"][str(READ_STEP)]["passes"])
    write_record(Path(a.out) / "gate.json", res, require=(("n_pass",),), allow_constant={"n_pass": "one number"})
    print(json.dumps({s: v["passes"] for s, v in res["steps"].items()}))
    return 0 if res["passes_read_step"] else 1


def read(a) -> int:
    out = Path(a.out)
    g = json.loads((out / "gate.json").read_text())
    if g.get("meas") != meas_sha():
        raise X19g2Error("gate.json is another measurement's")
    recs = _records(out)
    for s in recs:
        if hashlib.sha256((out / f"x19g2_{s}.json").read_bytes()).hexdigest() != g["record_sha256"][str(s)]:
            raise X19g2Error(f"step {s}: the record changed after the gate")
    steps = {}
    for s, r in recs.items():
        ok = g["steps"][str(s)]["passes"]
        H = r["heads"]
        labels = {n: (label(v["S_minus"], v["S_plus"], v["R"], v["classes"]) if ok else "refused (gate)")
                  for n, v in H.items()}
        mates = [n for n in H if n.startswith("L7H")]
        rank = {k: int(sorted((H[n][k] for n in mates), reverse=(k == "R")).index(H[TARGET][k])) + 1
                for k in ("S_minus", "R")}
        steps[str(s)] = {"gate": ok, "labels": labels, "target": H[TARGET], "target_rank_in_layer7": rank,
                         "control": H[CONTROL],
                         "target_S_minus_over_control": (H[TARGET]["S_minus"] / H[CONTROL]["S_minus"]
                                                         if H[CONTROL]["S_minus"] > 0 else None)}
    res = {"design": "trackC_writeup/design-X19g2.md", "code": code_sha(), "meas": meas_sha(),
           "reading": steps[str(READ_STEP)]["labels"][TARGET], "read_step": READ_STEP,
           "target_by_step": {s: v["labels"][TARGET] for s, v in steps.items()},
           "control_by_step": {s: v["labels"][CONTROL] for s, v in steps.items()},
           "steps": steps, "gate_sha256": hashlib.sha256((out / "gate.json").read_bytes()).hexdigest()}
    write_record(out / "reading.json", res, require=(("steps",),))
    print(json.dumps({"reading": res["reading"], "target": res["target_by_step"], "control": res["control_by_step"]},
                     indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("pass", "gate", "read"))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    if a.cmd == "pass":
        run(Path(a.out))
        return 0
    return gate(a) if a.cmd == "gate" else read(a)


if __name__ == "__main__":
    sys.exit(main())
