"""
trackC_writeup/c8pforeign_train.py — C8′'s foreign-but-matched Adam states, **parameterised** (X1c; `design-C8ps3h.md`):
the s3f / s3g trainer (`c8ps3g_train.py`, whose logic this is) with the state's letter and order seed as an argument,
not a copy per state (`status-C.md` "C8′ (s3g)" Parked (i); `/challenge-pr` on #483, finding 7). Also, from CodeRabbit
on #483 (findings 6–7): the rebuild writes ``state256.sha256`` beside ``state256.pt``; the gate records that digest,
checks it against the file, and is **write-once** (a second `gate` call refuses to overwrite a decision); every arm
checks the file against the gate's digest before loading it and writes the digest into its ``meta.json``.

| run | weights at start | Adam's state at start | rate | updates |
|---|---|---|---|---|
| ``<L>256`` | Pythia-70m step 0 | fresh | A0's `lr_pythia(s − 1)` | 0 → 256 (+ ``state256.pt``) |
| ``X<L>_3`` | A0's 256 | ``<L>256``'s at 256 | 1.58 at 257–272, then 1 | 256 → 352 |
| ``X<L>0_3`` | A0's 256 | ``<L>256``'s at 256 | 1 | 256 → 352 |

    python -m trackC_writeup.c8pforeign_train --state H train --run H256     # ≈ 2 GPU-h
    python -m trackC_writeup.c8pforeign_train --state H gate                 # CPU, write-once
    python -m trackC_writeup.c8pforeign_train --state H train --run XH_3     # ≈ 43 GPU-min each

States: ``STATES`` (letter → order seed); F = 3 and G = 4 ran under their own modules (`c8ps3f_train.py`,
`c8ps3g_train.py`) and are listed only so a seed cannot be reused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from core import train_guard as tg
from trackA_force.a1a import REPO
from trackC_writeup import c4_train as ct
from trackC_writeup import c8_trainlog as tl
from trackC_writeup import c8pm_train as mt
from trackC_writeup import c8pn_train as nt
from trackC_writeup import c8ps3v_train as tv
from trackC_writeup.c8ps3f_beside import group_of_name, optimizer_names

HDD = tv.HDD
SEED_ORDER = tv.SEED_ORDER                        # the arms' order: BK_3's, XA_3's (the third)
WINDOW_F = (0, 256)
EARLY, SPAN, FACTOR = tv.EARLY, tv.SPAN, tv.FACTOR
#: letter -> the rebuild's order seed (A0's own = identity, BKR 1, BK_3 2, F 3, G 4); placed before any update
STATES = {"F": 3, "G": 4, "H": 5}
RAN_ELSEWHERE = ("F", "G")                        # their own modules ran them; refused here
ROOT_OF = lambda L: Path(f"/run/media/system/WDS_500/Mets_hdd_storage/c8p/s3{L.lower()}")   # noqa: E731
LETTER = SEED_F = ROOT = REBUILD = RUNS = START = UNTIL = HIGH = SAVES = None


def use(letter: str) -> None:
    """Set the module's state: every function reads these globals at call time."""
    global LETTER, SEED_F, ROOT, REBUILD, RUNS, START, UNTIL, HIGH, SAVES
    if letter not in STATES or letter in RAN_ELSEWHERE:
        raise C8pForeignRefused(f"state {letter!r}: not one of {sorted(set(STATES) - set(RAN_ELSEWHERE))}")
    LETTER, SEED_F, ROOT = letter, STATES[letter], ROOT_OF(letter)
    REBUILD = f"{letter}256"
    hi, lo = f"X{letter}_3", f"X{letter}0_3"
    RUNS = (REBUILD, hi, lo)
    START = {REBUILD: 0, hi: EARLY, lo: EARLY}
    UNTIL = {REBUILD: EARLY, hi: 352, lo: 352}
    HIGH = {REBUILD: (), hi: tuple(range(EARLY + 1, EARLY + SPAN + 1)), lo: ()}
    SAVES = {REBUILD: (EARLY,), hi: (EARLY + SPAN,) + tuple(EARLY + o for o in (24, 32, 48, 64, 80, 96)),
             lo: tuple(EARLY + o for o in (24, 32, 48, 64, 80, 96))}


def arms() -> tuple:
    return RUNS[1], RUNS[2]


def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


#: the matched-state gate's bands (design): A0's own state at 256 against the rebuild's
SQRT_V_BAND, GROUP_BAND, LOSS_TOL, LOSS_WINDOW = (0.85, 1.15), (0.8, 1.25), 0.15, (245, 256)


class C8pForeignRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8pforeign_train.py").read_bytes()).hexdigest()[:12]


def codes() -> dict:
    from trackC_writeup import c8_causal as cc8
    return {"c8pforeign_train": code_sha(), "c8ps3v_train": tv.code_sha(), "c8_trainlog": tl.code_sha(),
            "c8pn_train": nt.code_sha(), "c8pm_train": mt.code_sha(), "c8_causal": cc8.code_sha(),
            "c4_train": ct.code_sha()}


def rate(run: str, s: int) -> float:
    """The factor on the peak at update s (the arms); the rebuild follows A0's schedule, not a factor."""
    if run not in arms():
        raise C8pForeignRefused(f"{run} has no factor on the peak")
    if not START[run] < s <= UNTIL[run]:
        raise C8pForeignRefused(f"{run}: update {s} outside {START[run] + 1}–{UNTIL[run]}")
    return FACTOR if s in HIGH[run] else 1.0


def lr_of(run: str, s: int) -> float:
    """The learning rate of update s (iteration s − 1)."""
    if run == REBUILD:
        if not 1 <= s <= EARLY:
            raise C8pForeignRefused(f"{run}: update {s} outside 1–{EARLY}")
        return ct.lr_pythia(s - 1)
    return rate(run, s) * ct.PEAK


def f_order() -> np.ndarray:
    """the rebuild's permutation of the rows of iterations 0–255."""
    return mt.order(SEED_F, WINDOW_F)


def f_batch(rows: np.ndarray, perm: np.ndarray, s: int) -> np.ndarray:
    """the rebuild's update s (iteration s − 1)."""
    return mt.batch_of(rows, perm, s - 1, WINDOW_F)


def check_f_hook(rows: np.ndarray, perm: np.ndarray) -> dict:
    """c8pm_train's checks over the rebuild's window (a bijection of iterations 0–255's rows; the identity order is
    c4_train.batch_of; no block equal to A0's), and the hash that names the order."""
    r = mt.check_hook(rows, perm, WINDOW_F)
    return {**r, "perm_sha256": hashlib.sha256(perm.tobytes()).hexdigest()[:12], "seed_f": SEED_F}


def check_recipe(run: str, hdd: Path = HDD) -> dict:
    """The arms copy BK_3's recipe (A0's 256, the third order, n_micro, compile) as XA_3 does; the rebuild copies
    A0's rebuild's (its meta.json under c4pdf/a0r)."""
    if run not in RUNS:
        raise C8pForeignRefused(f"run {run}")
    if run == REBUILD:
        meta = json.loads((ct.HDD / "c4pdf" / "a0r" / "A0" / "meta.json").read_text())
        if meta.get("arm") != "A0" or meta.get("recipe", {}).get("schedule") != "lr_pythia" \
                or list(meta.get("init", [])[:2]) != ["EleutherAI/pythia-70m", "step0"]:
            raise C8pForeignRefused(f"A0's rebuild meta.json: init {meta.get('init')}, arm {meta.get('arm')}")
        return {"recipe_of": "A0 (c4pdf/a0r)", "weights": "pythia-70m step0", "opt_state": "fresh",
                "base_n_micro": meta.get("n_micro"), "base_compile": meta.get("compile"), "high": []}
    rec = tv.check_recipe("XA_3" if run == arms()[0] else "XA0_3", hdd)
    return {**rec, "weights": "A0_256", "opt_state": f"{REBUILD}_256"}


def _start_state(run: str, device, root: Path):
    """The run's model and optimiser before its first update; for an arm, with the swap checked."""
    from trackC_writeup import c8_causal as cc8
    import torch
    if run == REBUILD:
        model = ct.build(device)
        return model, ct.make_opt(model), {"swap": None}
    model, opt, s0 = cc8._init_state("BKup", device, root / run)     # A0's 256 + B_K's moments, step-checked
    if s0 != EARLY:
        raise C8pForeignRefused(f"init at {s0}, not {EARLY}")
    st = torch.load(root / REBUILD / "state256.pt", map_location=device, weights_only=False)
    if int(st["step"]) != EARLY or st.get("arm") != REBUILD or not (root / REBUILD / "done.json").exists():
        raise C8pForeignRefused(f"{REBUILD}'s state256.pt at {st.get('step')}, arm {st.get('arm')}, or not done")
    gate_p = root / REBUILD / "gate.json"
    if not gate_p.exists() or json.loads(gate_p.read_text()).get("passed") is not True:
        raise C8pForeignRefused(f"{REBUILD} has no passing gate.json: run `gate` first (design: no arm before it)")
    want = json.loads(gate_p.read_text()).get("state256_sha256")
    have = file_sha256(root / REBUILD / "state256.pt")
    if not want or have != want:
        raise C8pForeignRefused(f"{REBUILD}/state256.pt is {have[:12]}, the gate passed {str(want)[:12]}")
    w_src = {k: v.clone() for k, v in model.state_dict().items()}
    o_src = st["opt"]
    opt.load_state_dict(o_src)
    chk = tv.check_swap(model, opt, w_src, o_src)
    if chk["opt_step"] != [EARLY]:
        raise C8pForeignRefused(f"{run}: optimiser at steps {chk['opt_step']}, not {EARLY}")
    return model, opt, {"swap": chk, "replay_code": st.get("code"), "state256_sha256": have}


# ---------------------------------------------------------------- the gate (pure over tensors)

def _group(i: int, names: list) -> str:
    """Group of the optimiser's i-th tensor; ``names`` MUST be in the optimiser's own order
    (``c8ps3f_beside.optimizer_names``), which (s3f)'s gate got wrong (CodeRabbit on #482).  LayerNorm
    weights are "other", not "attn"."""
    return group_of_name(names[i])


def gate_of(opt_f: dict, opt_a: dict, names: list, loss_f: list, loss_a: list) -> dict:
    """The design's matched-state gate. ``opt_*`` are optimiser state_dicts (the rebuild's, A0's own at 256);
    ``names`` the parameter names in state order; ``loss_*`` the logged losses of updates 245–256."""
    sf, sa = opt_f["state"], opt_a["state"]
    if set(sf) != set(sa) or not sf:
        raise C8pForeignRefused(f"gate: states of {len(sf)} and {len(sa)} parameters")
    steps = {int(float(v["step"])) for v in sf.values()}
    finite = all(bool(np.isfinite(np.asarray(v[k].double().cpu())).all()) for v in sf.values()
                 for k in ("exp_avg", "exp_avg_sq"))
    sq = lambda st, i: np.sqrt(np.asarray(st[i]["exp_avg_sq"].double().cpu()))   # noqa: E731
    tot_f = sum(float(sq(sf, i).sum()) for i in sf)
    tot_a = sum(float(sq(sa, i).sum()) for i in sa)
    ratios = {"mlp": [], "attn": []}
    cos = {"mlp": [], "attn": [], "other": []}
    for i in sf:
        g = _group(int(i), names)
        a, f = sq(sa, i), sq(sf, i)
        if g in ratios and float(a.sum()) > 0:
            ratios[g].append(float(f.sum()) / float(a.sum()))
        ma = np.asarray(sa[i]["exp_avg"].double().cpu()).ravel()
        mf = np.asarray(sf[i]["exp_avg"].double().cpu()).ravel()
        den = float(np.linalg.norm(ma) * np.linalg.norm(mf))
        cos[g].append(float(ma @ mf) / den if den > 0 else 0.0)
    med = {g: float(np.median(v)) for g, v in ratios.items() if v}
    dloss = abs(float(np.mean(loss_f)) - float(np.mean(loss_a)))
    checks = {"step_256": steps == {EARLY}, "finite": finite,
              "sqrt_v_ratio": SQRT_V_BAND[0] <= tot_f / tot_a <= SQRT_V_BAND[1],
              "group_ratios": all(GROUP_BAND[0] <= m <= GROUP_BAND[1] for m in med.values()) and set(med) == {"mlp", "attn"},
              "loss": dloss <= LOSS_TOL}
    return {"passed": all(checks.values()), "checks": checks, "steps": sorted(steps),
            "sum_sqrt_v_ratio": tot_f / tot_a, "group_median_sqrt_v_ratio": med, "loss_abs_diff": dloss,
            "beside": {"m_cosine_median_by_group": {g: float(np.median(v)) for g, v in cos.items() if v}}}


def gate(a) -> int:
    """CPU: the rebuild's state against A0's own at 256 (`c4pdf_bk._moments`); writes ``gate.json`` beside the rebuild (write-once)."""
    import torch
    from trackC_writeup import c4pdf_bk as bk
    root = Path(a.root).resolve()
    d = root / REBUILD
    if not (d / "done.json").exists() or tg.refusal(d) is not None:
        raise C8pForeignRefused(f"{REBUILD} is not done or was refused")
    if (d / "gate.json").exists():
        raise C8pForeignRefused(f"{d / 'gate.json'} exists: the gate is write-once (its decision stands)")
    digest = file_sha256(d / "state256.pt")
    if (d / "state256.sha256").read_text().strip() != digest:
        raise C8pForeignRefused(f"state256.pt is {digest[:12]}, not the digest the rebuild wrote")
    st = torch.load(d / "state256.pt", map_location="cpu", weights_only=False)
    if int(st["step"]) != EARLY:
        raise C8pForeignRefused(f"state256.pt at {st['step']}")
    opt_a = bk._moments("cpu")
    _m = ct.build("cpu")
    names = optimizer_names(_m, ct.make_opt(_m))                   # the optimiser's own index order (not named_parameters())
    from trackC_writeup import c8ps1e as se
    lf = se._log(d)
    la = se._log(ct.HDD / "c4pdf" / "a0r" / "A0")
    lo, hi = LOSS_WINDOW
    g = gate_of(st["opt"], opt_a, names, [lf[s]["loss"] for s in range(lo, hi + 1)],
                [la[s]["loss"] for s in range(lo, hi + 1)])
    wa = {k: v for k, v in torch.load(ct.HDD / "c4pdf" / "a0r" / "A0" / "resume.pt", map_location="cpu",
                                       weights_only=False)["model"].items()}
    num = sum(float(((st["model"][k].double() - wa[k].double()) ** 2).sum()) for k in wa)
    init = ct.build("cpu").state_dict()
    den = sum(float(((wa[k].double() - init[k].double()) ** 2).sum()) for k in wa)
    g["beside"]["w256_f_from_a0_over_a0_from_init"] = (num / den) ** 0.5
    g["beside"]["loss_at_256"] = {REBUILD: lf[EARLY]["loss"], "A0": la[EARLY]["loss"]}
    g["code"] = codes()
    g["state256_sha256"] = digest
    g["state"] = {"letter": LETTER, "seed_f": SEED_F}
    tmp = d / "gate.json.tmp"
    tmp.write_text(json.dumps(g, indent=1) + "\n")  # json-writer: the gate's one-off record, read by _start_state
    if (d / "gate.json").exists():
        raise C8pForeignRefused("gate.json appeared while the gate ran")
    tmp.replace(d / "gate.json")
    print(json.dumps(g, indent=1))
    return 0 if g["passed"] else 1


# ---------------------------------------------------------------- the trainer

def train(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from trackC_writeup import c8p
    from trackC_writeup import c4pdf_train as pt
    run = a.run
    rec = check_recipe(run)
    root = Path(a.root).resolve()
    s0, upto, sv = START[run], UNTIL[run], SAVES[run]
    d = nt.arm_dir(root, run)
    (d / "ckpt").mkdir(parents=True, exist_ok=True)
    tg.refuse_if_marked(d)
    torch, device = ct._torch()
    import transformers
    rows = ct.open_rows(ct.ROOT)
    if run == REBUILD:
        perm = f_order()
        hook = check_f_hook(rows, perm)
        order = lambda s: f_batch(rows, perm, s)                 # noqa: E731
        seed_order = SEED_F
    else:
        perm = mt.order(SEED_ORDER)
        hook = mt.check_hook(rows, perm)
        if hook["perm_sha256"] != rec["base_perm_sha256"]:
            raise C8pForeignRefused(f"order {hook['perm_sha256']} is not BK_3's ({rec['base_perm_sha256']})")
        order = lambda s: mt.batch_of(rows, perm, s - 1)         # noqa: E731
        seed_order = SEED_ORDER
    if a.n_micro != rec["base_n_micro"] or a.compile != rec["base_compile"]:
        raise C8pForeignRefused(f"n_micro {a.n_micro}, compile {a.compile}: the recipe ran "
                                 f"{rec['base_n_micro']}, {rec['base_compile']}")
    print(json.dumps({"hook": "pass", "run": run, **hook}), flush=True)
    model, opt, swap = _start_state(run, device, root)
    cs = codes()
    state, start, losses = d / "resume.pt", s0, []
    if state.exists():
        r0 = torch.load(state, map_location=device, weights_only=False)
        tl.check_resume(r0, run, cs, state)
        model.load_state_dict(r0["model"])
        opt.load_state_dict(r0["opt"])
        start, losses = int(r0["step"]), list(r0["losses"])
    ct._jdump(d / "hook.json", {"code": cs, "seed": seed_order, **hook})
    if run != REBUILD and nt.finish_if_done(d, run, losses, s0, start, upto):
        return 0
    if run == REBUILD and upto <= start:
        print(json.dumps({"arm": run, "resume_step": start, "nothing_to_train": True}))
        tg.mark_done(d, start)
        return 0
    meta_p = d / "meta.json"
    if meta_p.exists() and start > s0:
        m0 = json.loads(meta_p.read_text())
        if m0.get("code") != cs or m0["n_micro"] != a.n_micro or m0["compile"] != a.compile \
                or m0["seed_order"] != seed_order:
            raise C8pForeignRefused(f"{run}: meta.json names code {m0.get('code')}, n_micro {m0['n_micro']}, "
                                     f"compile {m0['compile']}, seed {m0['seed_order']}")
    else:
        ct._jdump(meta_p, {"design": "trackC_writeup/design-C8ps3h.md", "state": LETTER, "arm": run, "code": cs, **rec, **swap,
                           "rate": ("A0's lr_pythia" if run == REBUILD else
                                    f"peak; {FACTOR} x peak at {rec['high']}" if rec["high"] else "peak flat"),
                           "seed_order": seed_order, "perm_sha256": hook["perm_sha256"],
                           "n_micro": a.n_micro, "compile": a.compile, "attn": "sdpa",
                           "amp": "bf16 autocast, float32 master", "tf32": False,
                           "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
                           "transformers": transformers.__version__,
                           "init": [rec["weights"], s0, f"Adam's state {rec['opt_state']}"],
                           "data": (f"rows of iterations 0-255 permuted (seed {SEED_F})" if run == REBUILD
                                    else f"order 3's iterations {s0}-{upto - 1} (seed {SEED_ORDER})"),
                           "from": s0, "until": upto, "saves": list(sv)})
    fwd = torch.compile(model) if a.compile else model
    torn = tl.repair_tail(d / "train_log.jsonl")
    log = (d / "train_log.jsonl").open("a")
    log.write(json.dumps({"segment": {"from": start, "until": upto, "code": cs,  # json-writer: per-update JSONL log
                                      "torn_tail": torn,
                                      "started": time.strftime("%Y-%m-%dT%H:%M:%S")}}) + "\n")
    c8p._drop_orphans(d, start, sv, log)
    if start == s0 and not (d / "ckpt" / f"step{s0}").exists():
        ct.save_ckpt(model, d / "ckpt" / f"step{s0}")
    t0, last, seg0 = time.time(), start, start

    def save_state(s, path=state):
        tmp = path.with_suffix(".tmp")
        torch.save(tl.resume_body(run, cs, model=model.state_dict(), opt=opt.state_dict(), step=s,
                                  losses=losses), tmp)
        tmp.replace(path)
    for s in range(start + 1, upto + 1):
        x = torch.from_numpy(order(s).astype(np.int64)).to(device, non_blocking=True)
        r = ct.step_once(fwd, opt, x, lr_of(run, s), a.n_micro)
        if not math.isfinite(r["loss"]):
            tg.mark_refused(d, first_bad=s, reason="non-finite loss")
            log.close()
            raise tg.TrainRefused(f"{run} step {s}: loss {r['loss']}")
        r = {"step": s, **r, "wall_s": round(time.time() - t0, 2)}
        log.write(json.dumps(r) + "\n")  # json-writer: per-update JSONL log
        log.flush()
        losses.append(r["loss"])
        if s in sv:
            ct.save_ckpt(model, d / "ckpt" / f"step{s}")
        if run == REBUILD and s == EARLY:
            save_state(s, d / "state256.pt")                 # the whole state the arms load
            (d / "state256.sha256").write_text(file_sha256(d / "state256.pt") + "\n")
        if s in sv or s - last >= a.resume_every or s == upto:
            save_state(s)
            last = s
        if run != REBUILD and (s % pt.DIVERGE_EVERY == 0 or s == upto):   # A0 itself ran with a finite check only
            bad = nt.first_bad(losses, s0)
            if bad is not None:
                save_state(s)
                tg.mark_refused(d, first_bad=bad, reason="diverged", detected=s)
                log.close()
                raise tg.TrainRefused(f"{run} diverged from update {bad}: stopped at {s}")
        if s % 10 == 0 or s == upto or s - seg0 <= 2:
            print(json.dumps({"run": run, "step": s, "lr": r["lr"]}), flush=True)   # no loss printed (unread)
    log.close()
    tg.mark_done(d, upto)
    print(json.dumps({"done": run, "until": upto, "wall_s": round(time.time() - t0)}), flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="c8pforeign_train")
    p.add_argument("--state", required=True, help="the foreign state's letter (STATES)")
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("train")
    q.add_argument("--run", required=True)
    q.add_argument("--root", default=None)
    q.add_argument("--n-micro", type=int, default=512)
    q.add_argument("--no-compile", dest="compile", action="store_false")
    q.add_argument("--resume-every", type=int, default=25)
    g = sub.add_parser("gate")
    g.add_argument("--root", default=None)
    a = p.parse_args(argv)
    use(a.state)
    if a.root is None:
        a.root = str(ROOT)
    if a.cmd == "train" and a.run not in RUNS:
        raise C8pForeignRefused(f"run {a.run}: not one of {RUNS}")
    return {"train": train, "gate": gate}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
