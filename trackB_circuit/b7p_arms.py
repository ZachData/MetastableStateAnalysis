"""B7′ unit 1c, recorded arms for the real case (`trackB_circuit/design-B7p.md` "Unit 1c", Blocked
217 (a), the user's, 2026-12-05), and unit 2's `mid_keys` beside column (#454's `/challenge-pr`,
finding 3).

`b7p_sink` is imported unchanged and must be at `SINK_CODE`, the code its gate passed at; the
read (`b7p_sink read`) keeps refusing on any other hash, so nothing here can move it. The arms ran
at `ARMS_SINK_CODE` (unit 1b's gate, this module at commit `01608e2`); unit 2's read crashed at
step 512 on that code (`b7p_sink` choice 23), so `SINK_CODE` and `GATE` now name the fixed code and
its re-gate, which `mid_keys` and `b7p_report` check.

**The arms** (no pass condition; recorded): G16 / G16f / G16r plant G10's two heavy sinks over
reshuffled content and five light prompts with no key whose rows in 7–20 condense at the chain's
top on drift (G3d), frozen (G1d) or reshuffled (G2) content. G17 is G11 with each light prompt's
sub-threshold key (`LIGHT` "sub"); G17n plants G15's heavy leak (below R2, kept) over frozen
content in all seven, lights "sub".

**Choices made before any output:**
(1) `mixed_plant` is `b7p_sink.sink_plant` with the content kind split between heavy and light
prompts; with one kind for both it equals `sink_plant` (test). Same rng order.
(2) Each arm runs at the 3 sink steps × `SEEDS` seeds, full rows, `seed_for("B7p1c", arm, step,
k)` and its "boot" seed, with the drop (`b7p_sink.run_step_p`, N0k on) and B7's instrument
without the drop (`b7.run_step`).
(3) A planted set is "as expected" when R2 finds the heavy keys under "full" and nothing under
"leak", and nothing in a light prompt (no light prompt carries a key at or above R2 here).
(4) The light and heavy pools from the per-prompt columns (row 0): P pooled exactly (Σ P_q J_q /
Σ J_q); N0 pooled with the same joint weights, so rows where c_i is undefined count (the cell's
own N0 weights by defined rows; the difference is `n0_rows_undefined`).
(5) The pre-stated reading (design "How unit 2 uses them"): over G16's (and G16f's, G16r's) read
mid cells pooled over steps and seeds, `hides` is the share read "rerouting" with the five's
pooled P − N0 > 0; `carries` is the share read "depth-local persistence" (and, beside, the share
read any persistence description, D[3:]). `hides` ≥ ½ → "hides"; `carries` ≥ ¾ → "carries"; else
"between". G17 / G17n: the share of read mid cells not "frozen across depth", and "depth-local".
(6) `mid_keys`: per step, each prompt's S_q from the rule on a copy (the read's own S_q must equal
it, else refuse); the restricted set keeps the keys found in a head of a layer in 7–20; a fresh
stack drops only those (R4), then B7's stage and `run_step_p` at B7's read seed. Cells whose
description changes against the read's are listed; where no prompt's set changes, the step is
recorded as unchanged without a run.
(7) After #455's review (finding 1, before unit 2's output): G16w / G16v plant the five's drift
at keep 0.25 / 0.10, the real five's median and lower-quartile P − N0 in `check5`; the pools
weight N0 over prompts where it is finite (finding 4), and say how many joint rows lack it.

NUMERICS: as `b7p_sink` (stored attention float32 → float64 on the GPU; N0 counts float32, TF32
off; statistics float64).

Tier 1: exploratory, unregistered.
    python -m trackB_circuit.b7p_arms arms --out <dir>
    python -m trackB_circuit.b7p_arms mid_keys --read <unit-2 dir> --out <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from trackA_force.a1a import RUNS, V1, prompts_hash, run_dir
from trackB_circuit import b7_activity as b7
from trackB_circuit import b7p_sink as bp
from trackB_circuit.b2a import REPO, STEPS, seed_for
from trackB_circuit.b7_activity import DESCRIPTIONS, MIN_HEADS, ROW_FROM, SINK_STEPS, B7Error, dump

SINK_CODE = "bd83612f33fe"                 # b7p_sink after choice 23 (the read's crash), re-gated
GATE = bp.DATA / "b7p/2026-12-05-unit1b-r23/gate.json"
ARMS_SINK_CODE = "17f3de174b94"            # the arms ran at unit 1b's gated code (commit 01608e2)
SEEDS = 5                                  # design "Unit 1c": 5 seeds a sink step
HIDES, CARRIES = 0.5, 0.75                 # design "How unit 2 uses them"
MID_LAYERS = tuple(range(7, 21))           # finding 3: keys found in a head of layers 7–20
# arm: (heavy content, light content, variant, light mode)        design "Unit 1c", the arms
ARMS = {"G16": ("G2", "G3d", "full", "none"), "G16f": ("G2", "G1d", "full", "none"),
        "G16r": ("G2", "G2", "full", "none"), "G17": ("G1d", "G1d", "full", "sub"),
        "G17n": ("G1d", "G1d", "leak", "sub"),
        # #455's /challenge-pr, finding 1: G16's five persist at P − N0 ≈ 0.79, the real five at a
        # median 0.24, lower quartile 0.11 (check5, B7's instrument without the drop): drift at
        # that size, the chain's keep placed there (G3d's P − N0 ≈ its keep)
        "G16w": ("G2", "G3d@0.25", "full", "none"), "G16v": ("G2", "G3d@0.10", "full", "none")}
PERSIST = DESCRIPTIONS[3:]


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackB_circuit/b7p_arms.py").read_bytes()).hexdigest()[:12]


def check_inputs(gate_path: Path = GATE) -> Dict:
    """Refuse unless `b7p_sink` is at SINK_CODE and the unit-1b gate passed there."""
    if bp.code_sha() != SINK_CODE:
        raise B7Error(f"b7p_sink.py {bp.code_sha()}, want {SINK_CODE} (unit 1c rests on the unit-1b gate)")
    g = json.loads(Path(gate_path).read_text()) if Path(gate_path).exists() else {}
    if not g.get("pass") or g.get("meta", {}).get("code") != SINK_CODE:
        raise B7Error(f"gate {gate_path}: pass={g.get('pass')}, code {g.get('meta', {}).get('code')}")
    return g


# ---------------------------------------------------------------- the plant (choice 1)

def content(kind: str, n: int, L: int, H: int, rng: np.random.Generator, perms: np.ndarray,
            avoid=()) -> np.ndarray:
    """`b7p_sink.content_maps`, and "G3d@k": G3d's per-channel chain with keep k in place of KEEP
    (choice 7); "G3d@0.8" equals "G3d" (test)."""
    if "@" not in kind:
        return bp.content_maps(kind, n, L, H, rng, perms, avoid)
    base, keep = kind.split("@")
    if base != "G3d":
        raise B7Error(kind)
    keep = float(keep)
    R = n - ROW_FROM
    ch = np.empty((L, H, R), np.int64)
    for c in range(H):
        ch[0, c] = bp.draw_map_avoid(n, rng, avoid)
        for l in range(1, L):
            k = rng.random(R) < keep
            ch[l, c] = np.where(k, ch[l - 1, c], bp.draw_map_avoid(n, rng, avoid))
    return np.stack([ch[l, perms[l]] for l in range(L)])


def mixed_plant(heavy_content: str, light_content: str, variant: str, sinks, ns: Sequence[int], seed: int,
                key_range: Tuple[int, int] = bp.KEY_RANGE, light: str = "sink") -> Iterator[Tuple]:
    """`b7p_sink.sink_plant` with the content kind of the two heavy prompts and the five light ones
    given apart; the same rng order, so equal kinds give `sink_plant`'s stacks."""
    if light not in ("sink", "sub", "none"):
        raise B7Error(f"light {light!r}")
    torch = bp._torch()
    rng = np.random.default_rng(seed)
    Q = len(ns)
    L, H = sinks[0].shape[:2]
    perms = np.stack([rng.permutation(H) for _ in range(L)])
    qa, qb = (int(x) for x in rng.choice(Q, 2, replace=False))
    ka, kb, kb2 = (int(x) for x in rng.choice(np.arange(key_range[0], key_range[1] + 1), 3, replace=False))
    sched = {qa: {l: ka for l in bp.A_LAYERS},
             qb: {**{l: kb for l in bp.B_LAYERS}, **{l: kb2 for l in bp.B2_LAYERS}}}
    for q, (sink, n) in enumerate(zip(sinks, ns)):
        dev = sink.device
        R = n - ROW_FROM
        pos = np.arange(ROW_FROM, n)
        heavy = q in sched
        lkey = None if heavy or light == "none" else int(rng.integers(key_range[0], key_range[1] + 1))
        avoid = sorted(set(sched[q].values())) if heavy else ([] if lkey is None else [lkey])
        part = content(heavy_content if heavy else light_content, n, L, H, rng, perms, avoid)
        u = bp._chain(L, R, rng)
        hidden = rng.random(R) < 0.5
        pm = np.where(part >= 0, bp.PLANT, 0.0)
        km = np.zeros((L, H, R))
        key = np.full((L, H, R), -1)
        on = np.zeros((L, H, R), bool)
        eff = part.copy()
        if heavy:
            for l, k in sched[q].items():
                s = bp._shares(variant, H, rng)
                on[l] = (u[l][None] < s[:, None]) & (pos > k)[None]
                key[l][on[l]] = k
                km[l] = np.where(on[l], np.where(hidden, bp.HIDDEN[0], bp.PURE)[None], 0.0)
                pm[l] = np.where(on[l], np.where(hidden, bp.HIDDEN[1], 0.0)[None], pm[l])
                eff[l] = np.where(on[l] & ~hidden[None], -1, part[l])
        else:
            for l in bp.LIGHT_LAYERS:
                cond = u[l] >= 1 - bp.LIGHT_COND
                eff[l][:, ~cond] = -1
                pm[l][:, ~cond] = 0.0
                if light == "sink":
                    s = bp._shares("light", H, rng)
                    on[l] = (u[l][None] < s[:, None]) & (pos > lkey)[None]
                    key[l][on[l]] = lkey
                    km[l] = np.where(on[l], np.where(hidden, bp.HIDDEN[0], bp.PURE)[None], 0.0)
                    pm[l] = np.where(on[l], np.where(hidden, bp.HIDDEN[1], 0.0)[None], pm[l])
                    eff[l] = np.where(on[l], np.where(hidden[None], part[l], -1), eff[l])
                elif light == "sub":
                    s = rng.uniform(*bp.LIGHT_S, H)
                    t = s / (1 - s) * bp.LIGHT_COND / (1 - bp.LIGHT_COND)
                    onk = (~cond & (pos > lkey))[None] & (rng.random((H, R)) < t[:, None])
                    key[l][onk] = lkey
                    km[l][onk] = bp.PURE
        T = lambda x: torch.as_tensor(x, device=dev)
        A = bp.plant2(sink, T(eff), T(pm), T(key), T(km), n)
        planted = avoid if heavy or light == "sink" else []
        truth = {"q": q, "heavy": heavy, "keys": planted, "light_key": lkey,
                 "hidden_on": T(on & hidden[None]), "pure_on": T(on & ~hidden[None]), "partner": T(part)}
        yield A, truth


# ---------------------------------------------------------------- one run and its record

def pools(c: Dict, heavy: Sequence[bool]) -> Dict:
    """Choice 4: the light and heavy pools of a read cell's per-prompt columns (row 0)."""
    pp = c["per_prompt"]
    P, N0, J = (np.asarray(pp[k], dtype=float) for k in ("P", "N0", "joint"))
    hv = np.asarray(heavy, bool)
    out = {"light_joint_share": float(J[~hv].sum() / J.sum()) if J.sum() > 0 else None}
    for name, m in (("light", ~hv), ("heavy", hv)):
        j = np.where(m & (J > 0), J, 0.0)
        k = np.where(np.isfinite(N0), j, 0.0)                # #455 finding 4: N0 NaN is not 0
        if j.sum() > 0:
            p = float(np.nansum(np.where(j > 0, P, 0.0) * j) / j.sum())
            n0 = float(np.sum(np.where(k > 0, N0, 0.0) * k) / k.sum()) if k.sum() > 0 else float("nan")
            out[name] = {"P": p, "N0": n0, "P_minus_N0": p - n0, "joint": float(j.sum()),
                         "joint_without_N0": float(j.sum() - k.sum())}
        else:
            out[name] = None
    return out


def mid_record(cells: Sequence[Dict], heavy: Optional[Sequence[bool]] = None) -> List[Dict]:
    """The mid cells (7 → 8 … 19 → 20): description and the values the design records."""
    out = []
    for c in cells:
        if c["l"] not in bp.MIDDLE:
            continue
        r = {"l": c["l"], "description": c["description"]}
        if "P" in c:
            r.update({k: c.get(k) for k in ("P", "N0", "N1", "P_minus_N0_ci", "P_eq", "P_eq_ci", "n0k_flag",
                                            "joint_rows")})
            if heavy is not None and "per_prompt" in c:
                r["pools"] = pools(c, heavy)
        out.append(r)
    return out


def arm_run(arm: str, sinks, ns: Sequence[int], seed: int, boot: int, n_boot: int = bp.N_BOOT,
            key_range: Tuple[int, int] = bp.KEY_RANGE) -> Dict:
    """One plant of an arm at one sink step (choice 2): the sets, then the mid cells with the drop
    and without."""
    hc, lc, variant, light = ARMS[arm]
    st, b7st, prompts = [], [], []
    ok = True
    for A, t in mixed_plant(hc, lc, variant, sinks, ns, seed, key_range, light):
        b7st.append(b7.prompt_stage(A))
        s = bp.sink_stage(A)
        del A
        want = t["keys"] if (t["heavy"] and variant == "full") else []        # choice 3
        got = s["rule"]["keys"]
        ok &= got == want
        prompts.append({"q": t["q"], "heavy": t["heavy"], "planted": t["keys"], "light_key": t["light_key"],
                        "expected": want, "S": got, "floored": len(s["rule"]["floored"]),
                        "unconverged": bool(s["rule"]["unconverged"])})
        st.append(s)
    heavy = [p["heavy"] for p in prompts]
    near = np.concatenate([s["near"].cpu().numpy().ravel() for s in st])
    drop = bp.run_step_p(st, boot, n_boot=n_boot, n0k=True)
    nodrop = b7.run_step(b7st, boot, n_boot=n_boot)
    return {"prompts": prompts, "S_as_expected": bool(ok),
            "near_miss_heads": int(((near >= bp.NEAR_LO) & (near < bp.SINK_FRAC)).sum()),
            "mid_drop": mid_record(drop["cells"], heavy), "mid_no_drop": mid_record(nodrop["cells"])}


def summarise(arm: str, runs: Sequence[Dict]) -> Dict:
    """Choice 5, over every run of an arm (steps × seeds)."""
    def count(key):
        cs = [c for r in runs for c in r[key]]
        read = [c for c in cs if c["description"] != DESCRIPTIONS[0]]
        d = {x: sum(c["description"] == x for c in cs) for x in DESCRIPTIONS}
        return cs, read, d

    cs, read, d = count("mid_drop")
    _, read0, d0 = count("mid_no_drop")
    rec: Dict = {"runs": len(runs), "mid_cells": len(cs), "read": len(read), "descriptions": d,
                 "no_drop": {"read": len(read0), "descriptions": d0},
                 "S_as_expected": sum(r["S_as_expected"] for r in runs),
                 "n0k_flags": sum(bool(c.get("n0k_flag")) for c in read)}
    if not read:
        rec["reading"] = "not read"
        return rec
    lpos = [c for c in read if (c.get("pools") or {}).get("light") and c["pools"]["light"]["P_minus_N0"] > 0]
    hides = sum(c["description"] == DESCRIPTIONS[2] for c in lpos) / len(read)
    carries = sum(c["description"] == DESCRIPTIONS[3] for c in read) / len(read)
    rec.update({"light_P_minus_N0_above_0": len(lpos), "hides": hides, "carries": carries,
                "any_persistence": sum(c["description"] in PERSIST for c in read) / len(read),
                "not_frozen": sum(c["description"] != DESCRIPTIONS[4] for c in read) / len(read),
                "depth_local": d[DESCRIPTIONS[3]] / len(read)})
    shares = [c["pools"]["light_joint_share"] for c in read if c.get("pools") and c["pools"]["light_joint_share"] is not None]
    if shares:
        rec["light_joint_share_quartiles"] = np.quantile(shares, [0.25, 0.5, 0.75]).tolist()
    if arm.startswith("G16"):
        rec["reading"] = "hides" if hides >= HIDES else "carries" if carries >= CARRIES else "between"
    return rec


def cmd_arms(a) -> int:
    torch = bp._torch()
    check_inputs()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    meta = {"code": code_sha(), "sink_code": bp.code_sha(), "b7_code": b7.code_sha(), "gate": str(GATE),
            "prompts_hash": prompts_hash(), "runs": RUNS, "device": a.device, "torch": torch.__version__,
            "numpy": np.__version__, "start": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "constants": {"ARMS": {k: dict(zip(("heavy_content", "light_content", "variant", "LIGHT_MODE"), v))
                                   for k, v in ARMS.items()},
                          "SEEDS": SEEDS, "HIDES": HIDES, "CARRIES": CARRIES, "LIGHT_COND": bp.LIGHT_COND,
                          "LIGHT_SUB": bp.LIGHT_S, "SINK_S": bp.SINK_S, "N_BOOT": bp.N_BOOT,
                          "SINK_STEPS": SINK_STEPS}}
    g0, real = bp.g0p(a.device)
    if not g0["pass"]:
        raise B7Error(f"G0: {g0['gaps']}")
    sinks, ns = real["sinks"], real["ns"]
    meta["seeds_run"] = a.seeds                                         # SEEDS unless overridden
    rec: Dict = {"meta": meta, "G0": {"pass": g0["pass"], "sha256": g0["sha256"]}, "arms": {}}
    arms = a.arms.split(",") if a.arms else list(ARMS)
    for arm in arms:
        runs = []
        for s in SINK_STEPS:
            for k in range(a.seeds):
                r = arm_run(arm, sinks[s], ns, seed_for("B7p1c", arm, s, k), seed_for("B7p1c", arm, s, k, "boot"))
                r.update({"sink_step": s, "seed": k})
                runs.append(r)
                print(f"{arm} {s} {k} ({time.time() - t0:.0f}s)", flush=True)
        rec["arms"][arm] = {"summary": summarise(arm, runs), "runs": runs}
        torch.cuda.empty_cache()
    meta["end"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    rec["seconds"] = round(time.time() - t0)
    dump(out / "arms.json", rec)
    print(json.dumps({k: v["summary"].get("reading", "recorded") for k, v in rec["arms"].items()}))
    return 0


# ---------------------------------------------------------------- mid_keys (choice 6)

def restrict(found: Sequence[Dict], layers: Sequence[int] = MID_LAYERS) -> List[int]:
    """The keys of the rule's `found` with a head in `layers`."""
    return sorted({f["key"] for f in found if any(h[0] in layers for h in f["heads"])})


def cmd_mid_keys(a) -> int:
    torch = bp._torch()
    check_inputs()
    rd, out = Path(a.read), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    steps = [int(s) for s in a.steps.split(",")] if a.steps else list(STEPS)
    rec: Dict = {"code": code_sha(), "sink_code": bp.code_sha(), "read": str(rd), "steps": {}}
    for step in steps:
        t0 = time.time()
        r = json.loads((rd / f"step{step}.json").read_text())
        if r.get("code") != SINK_CODE:
            raise B7Error(f"read step {step}: code {r.get('code')}")
        st, sets, hashes = [], {}, {}
        for p in V1:
            A = b7.load_attn(run_dir(step, p) / "attentions.npz", a.device, hashes)
            rule = bp.sink_rule(A.clone())
            want = [x["key"] for x in r["sinks"][p]["keys"]]
            if rule["keys"] != want:
                raise B7Error(f"step {step} {p}: S_q {rule['keys']} vs the read's {want}")
            keep = restrict(rule["found"])
            sets[p] = {"S": rule["keys"], "kept": keep, "released": sorted(set(rule["keys"]) - set(keep))}
            st.append(b7.prompt_stage(bp.drop_(A, keep)))
            del A
        if any(hashes[k] != v for k, v in r["sha256"].items() if k in hashes):
            raise B7Error(f"step {step}: inputs differ from the read's")
        if not any(v["released"] for v in sets.values()):
            rec["steps"][str(step)] = {"sets": sets, "run": False, "changes": [], "mid_changes": 0}
        else:
            res = bp.run_step_p(st, seed_for("B7", "read", step))
            ch = [{"l": x["l"], "read": x["description"], "mid_keys": y["description"]}
                  for x, y in zip(r["cells"], res["cells"]) if x["description"] != y["description"]]
            rec["steps"][str(step)] = {"sets": sets, "run": True, "changes": ch,
                                       "mid_changes": sum(c["l"] in bp.MIDDLE for c in ch)}
        print(f"step {step}: {rec['steps'][str(step)]['mid_changes']} mid changes ({time.time() - t0:.0f}s)", flush=True)
        del st
        torch.cuda.empty_cache()
    dump(out / "mid_keys.json", rec)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("arms")
    p.add_argument("--out", required=True)
    p.add_argument("--arms", default="")
    p.add_argument("--seeds", type=int, default=SEEDS)
    p.add_argument("--device", default="cuda")
    p = sub.add_parser("mid_keys")
    p.add_argument("--read", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", default="")
    p.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    return {"arms": cmd_arms, "mid_keys": cmd_mid_keys}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
