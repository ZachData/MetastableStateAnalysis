"""
trackC_writeup/c10_x5b.py — C10 X5b (`design-C10.md` "X5b", the user's 2026-12-15 15:45, Blocked 238 (b) beside
(c)): U3 at step 143000, beside and post hoc. U3 refused 143000 because S2's hook reproduced the float32 model only
to 5.15e-4. W1 asks, in float64, whether the hook is wired right there (so the gap is float32 rounding); only then
are U3's arms run at 143000 in float32 and read beside, with the gap's own effect on V and G (W3) written next to
them.

    METS_DATA=<main>/data python -m trackC_writeup.c10_x5b run    # GPU; float64 W1–W2, then float32 W3 and arms
    METS_DATA=<main>/data python -m trackC_writeup.c10_x5b read   # no GPU

Tier 1, unregistered, nothing scored; U3's frozen outcome at 143000 stays "refused".
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from trackB_circuit.b2a import REPO
from trackC_writeup import c10_u1 as u1
from trackC_writeup import c10_u3_run as u3

OUT = u1.DATA / "trackC" / "c10" / "2026-12-15-x5b"
STEP = 143000
W1_TOL = 1e-9                   # placed (design "X5b" W1): float64 hook against the float64 model, relative
W3_FRAC = 0.25                  # placed (design "X5b"): W3's G gap under ¼ of (b)'s effect, or (b) is unresolvable


class X5bError(RuntimeError):
    pass


def code_sha() -> str:
    h = hashlib.sha256()
    for p in ("trackC_writeup/c10_x5b.py", "trackC_writeup/c10_u3_run.py", "trackC_writeup/c10_u3.py",
              "trackS_subspace/s2.py"):
        h.update((REPO / p).read_bytes())
    return h.hexdigest()[:12]


def _rel(a, b) -> float:
    """S2's measure (max over rows of ‖a − b‖ / ‖b‖), both in float64."""
    from trackS_subspace import s2
    return s2.rel_err(a.double(), b.double())


def _outs(model, inp) -> Dict[str, tuple]:
    """Logits and hidden states per v1 feed and the probe, on the CPU in the model's own dtype (S2's ``_fwd``
    casts logits to float32, which would put ~1e-7 of rounding into W1's 1e-9 test)."""
    import torch
    feeds = dict(inp.v1, probe=inp.probe)
    out = {}
    with torch.no_grad():
        for p, ids in feeds.items():
            o = model(ids, output_hidden_states=True, output_attentions=True)    # S2's hook needs the attentions
            out[p] = (o.logits.cpu(), [h.cpu() for h in o.hidden_states])
            del o
    return out


def compare(a: Dict[str, tuple], b: Dict[str, tuple]) -> Dict:
    """Per feed: logits and worst hidden state, ``a`` against ``b``; the worst over all."""
    rec = {p: {"logits": _rel(a[p][0], b[p][0]),
               "hidden": max(_rel(x, y) for x, y in zip(a[p][1], b[p][1]))} for p in b}
    return {"feeds": rec, "worst": max(max(v.values()) for v in rec.values())}


def w1_w2(device: str = "cuda") -> Dict:
    """W1: the float64 hook at the base core against the float64 model. W2 (beside): the float32 model, and the
    float32 hook at base, against the float64 model."""
    import torch
    from trackB_circuit.b0_gate import load as b0_load
    from trackS_subspace import s2
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # transformers builds the causal mask with torch.full(..., finfo(dtype).min) and no dtype, which overflows
    # float32 for float64's min; the default dtype is float64 while the float64 model is loaded and run
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        m64, tok = b0_load(STEP, device, torch.float64)
        inp = s2.Inputs(tok, device)
        ref = _outs(m64, inp)
        hook = s2.Hook(m64, s2.Heads(m64))
        try:
            w1 = compare(_outs(m64, inp), ref)
        finally:
            hook.close()
    finally:
        torch.set_default_dtype(old)
    w1["tol"], w1["pass"] = W1_TOL, bool(w1["worst"] <= W1_TOL)
    del m64, hook
    gc.collect()
    torch.cuda.empty_cache()
    m32, _ = b0_load(STEP, device, torch.float32)
    model32 = compare(_outs(m32, inp), ref)
    hook = s2.Hook(m32, s2.Heads(m32))
    try:
        hook32 = compare(_outs(m32, inp), ref)
    finally:
        hook.close()
    del m32
    gc.collect()
    torch.cuda.empty_cache()
    return {"W1": w1, "W2": {"model32_vs_64": model32, "hook32_vs_64": hook32}}


def run(out: Path) -> None:
    import torch
    from trackS_subspace import s2
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"x5b_{STEP}.json"
    rec = s2._resume(path, {"code": code_sha(), "step": STEP, "configs": {}, "sizes": {}, "known": {}, "beside": {}})
    if rec.get("done"):
        print("x5b: done already", flush=True)
        return
    t0 = time.time()
    if "W1" not in rec["known"]:
        rec["known"].update(w1_w2("cpu"))    # float64 410m with attentions OOMs the 3080 (12-15 17:59); CPU smoke 1.5e-12
        s2._save(path, rec)
    w1 = rec["known"]["W1"]
    print(f"W1 worst {w1['worst']:.3e} (tol {W1_TOL:g}) pass {w1['pass']}; W2 model32 "
          f"{rec['known']['W2']['model32_vs_64']['worst']:.3e}, hook32 {rec['known']['W2']['hook32_vs_64']['worst']:.3e}",
          flush=True)
    if not w1["pass"]:
        rec["stopped"] = "W1 failed: the hook is not wired right at 143000 (design: X5b stops)"
        s2._save(path, rec)
        return
    model, tok = s2.load(STEP)
    heads = s2.Heads(model)
    inp = s2.Inputs(tok, "cuda")
    if "W3" not in rec["known"]:
        un = s2.run_config(model, inp)                       # unhooked, float32 (before any hook is installed)
        rec["known"]["W3"] = {"unhooked": {"V": un["V"], "G": un["G"], "nll": float(np.mean(list(un["nll"].values())))}}
        s2._save(path, rec)
    arms = {(l, h): u3.arm_head(f) for l, h, f in heads.each()}
    try:
        u3._known(rec, "arm", u3.arm_known_answers(arms), "(iii)", "arm known answers")
        hook = s2.Hook(model, heads)
        try:
            u3._run_arms(STEP, path, rec, model, heads, inp, hook, arms, t0, s2)
        finally:
            hook.close()
    except u3.U3Refusal as e:
        rec["stopped"] = f"refused: {e}"
        s2._save(path, rec)
        print(f"x5b: refused, {e}", flush=True)
    del model, heads, inp
    gc.collect()
    torch.cuda.empty_cache()
    print(f"x5b run done ({time.time() - t0:.0f}s)", flush=True)


def w3(rec: Dict) -> Dict:
    """The hook's float32 gap on the readouts at base, against (b)'s effect (the members' flip on G)."""
    un, hb = rec["known"]["W3"]["unhooked"], rec["configs"]["base"]
    gap_G = abs(hb["G"] - un["G"])
    eff_b = abs(rec["configs"]["t_M"]["G"] - hb["G"])
    return {"V_unhooked": un["V"], "V_hooked": hb["V"], "G_unhooked": un["G"], "G_hooked": hb["G"],
            "gap_G": gap_G, "effect_b_G": eff_b, "gap_over_effect": gap_G / eff_b if eff_b > 0 else None,
            "b_resolvable": bool(eff_b > 0 and gap_G < W3_FRAC * eff_b)}


def read(out: Path) -> Dict:
    from core.records import write_record
    p = out / f"x5b_{STEP}.json"
    if not p.exists():
        raise X5bError(f"{p} missing")
    body = p.read_bytes()
    rec = json.loads(body)
    res = {"code": code_sha(), "record": hashlib.sha256(body).hexdigest()[:12], "beside_post_hoc": True,
           "W1": rec["known"]["W1"], "W2": rec["known"]["W2"]}
    if not rec["known"]["W1"]["pass"] or rec.get("stopped"):
        res["stopped"] = rec.get("stopped", "W1 failed")
        write_record(out / "readings.json", res, require=[("W1", "worst")])
        return res
    if not rec.get("done"):
        raise X5bError(f"{p} not done")
    recs = {STEP: rec}
    res["W3"] = w3(rec)
    res["all"] = u3.read_cells(recs, "t", "g_t", "ctl_", steps=(STEP,))[str(STEP)]
    res["members"] = u3.read_cells(recs, "t_M", "g_M", "rnd_", steps=(STEP,))[str(STEP)]
    if not res["W3"]["b_resolvable"]:
        res["members"]["G"]["label"] += " (not resolvable at float32: W3's gap ≥ ¼ of the effect)"
    res["beside"] = u3.beside_of(rec)
    write_record(out / "readings.json", res, require=[("W1", "worst"), ("W3", "gap_G")])
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("cmd", choices=("run", "read"))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a.out)
        return 0
    r = read(a.out)
    print(json.dumps({"W1": r["W1"]["worst"], "W1_pass": r["W1"]["pass"],
                      "W2_model32": r["W2"]["model32_vs_64"]["worst"], "W2_hook32": r["W2"]["hook32_vs_64"]["worst"]}))
    if "stopped" in r:
        print(f"stopped: {r['stopped']}")
        return 0
    print(json.dumps(r["W3"]))
    for part in ("all", "members"):
        g, v = r[part]["G"], r[part]["V"]
        print(f"{part}: G {g['value']:.3f} (base {g['base']:.3f}; ctl [{g['ctl']['min']:.3f}, {g['ctl']['max']:.3f}]) "
              f"→ {g['label']}; V {v['value']} (base {v['base']}; ctl [{v['ctl']['min']}, {v['ctl']['max']}]) → {v['label']}")
    b = r["beside"]
    print(f"beside: NLL rise t {b['nll_rise_t']:+.3f} (controls {b['nll_rise_ctl_range'][0]:+.3f} to "
          f"{b['nll_rise_ctl_range'][1]:+.3f}); t_M {b['nll_rise_t_M']:+.3f}; draws editing more than M "
          f"{b['share_rnd_edit_above_M']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
