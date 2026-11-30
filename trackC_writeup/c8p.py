"""
trackC_writeup/c8p.py — C8′ (ROADMAP §8 C8′ (a), (b); Blocked 186 (a)): U1, the late-overshoot control
BKL, and U2, the collapse's depth on seven unread arms (`design-C8p.md`; the rules and constants are
`c8p_rules`, pushed before any output).

C4's recipe and U3's state loaders are called unchanged (`c4_train.make_opt`, `step_once`,
`save_ckpt`, `batch_of`; `c8_causal._init_state("BKup", ...)`, `drift`, `ckpt_of`; `c4_read._records_of`;
`c8_stats.measure_state`, `load_tables`). Iteration i of a real update reads C4's batch i.

The holes disclosed on #392 and #393 are closed here, not in the frozen U3 files:
- an empty gate refuses (``c8p_rules.r_late``, ``arm_label``);
- a cached record is reused only if its ``source`` is the checkpoint this command would read;
- ``hcheck.json`` names the arm directory it measured, and ``read-late`` refuses records from another;
- ``train`` resuming behind an orphaned step checkpoint (saved, then stopped before ``resume.pt``)
  removes it and logs that, so the replay can save it again;
- the registration gate needs the registry committed as well as the entries file;
- no C4 row constant is restated (BKL reads only C4's batches, so no row check is needed).

1. ``train`` — BKL from A0's 256 with A0's rebuilt moments, 1e-3, ``C_LATE`` · 1e-3 on 289-304, to 384.
2. ``hcheck`` — H-late (drifts only).
3. ``records --arm BKL`` — C4's records on BKL's rule-T states.
4. ``read-late`` — rule T at each gated τ, R_late (tier 1).
5. ``measure --arm A`` — U2: KU (and KB, er_mid beside) per state of a depth arm; refuses until U2's
   entry is registered or declined (`c8p_entries.json` key "depth", committed).
6. ``read-depth`` — R_depth.

    python -m trackC_writeup.c8p train
    METS_DATA=<main>/data python -m trackC_writeup.c8p read-late --out <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from trackA_force.a1a import DATA, REPO, V1
from trackC_writeup import c4_train as ct
from trackC_writeup import c4pdf_rules as rl
from trackC_writeup import c4pdf_train as pt
from trackC_writeup import c8_causal as cc8
from trackC_writeup import c8p_rules as r8p

ROOT = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8p/u1")
U3_OUT = DATA / "trackC/c8/2026-11-29-u3"
U4_OUT = DATA / "trackC/c8/2026-11-29-u4"
U1_REF = DATA / "trackC/c8/2026-11-27-u1/reference.json"
K_READING = DATA / "trackC/c4pdf/2026-11-24-u3b/reading_k.json"
REP2_REF = DATA / "trackC/c4pdf/2026-11-24-u3b/rep2/reference.json"
ENTRIES = REPO / "trackC_writeup/c8p_entries.json"
REGISTRY = REPO / "claims/registry.json"
ARM = "BKL"


class C8pRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8p.py").read_bytes()).hexdigest()[:12]


def codes() -> dict:
    return {"c8p": code_sha(), "c8p_rules": r8p.code_sha(), "c8_causal": cc8.code_sha(),
            "c4_train": ct.code_sha(), "c4pdf_rules": rl.code_sha()}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def late_states() -> List[int]:
    return [r8p.BRANCH_FROM + k for k in rl.OFFSETS if r8p.BRANCH_FROM + k <= r8p.LATE_UNTIL]


def ckpt_late(root: Path, s: int) -> Path:
    return root / ARM / "ckpt" / f"step{s}"


def check_c_late() -> float:
    acc = json.loads((U3_OUT / "place.json").read_text())["accepted"]
    if acc != r8p.C_LATE:
        raise C8pRefused(f"U3's accepted factor {acc} is not C_LATE {r8p.C_LATE}")
    return acc


# ---------------------------------------------------------------- U1: train

def _drop_orphans(d: Path, start: int, saves: Sequence[int], log) -> list:
    gone = []
    for s in saves:
        p = d / "ckpt" / f"step{s}"
        if s > start and p.exists():
            shutil.rmtree(p)
            gone.append(s)
    if gone:
        log.write(json.dumps({"orphans_removed": gone, "resume_step": start}) + "\n")
    return gone


def train(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    check_c_late()
    root = Path(a.root)
    torch, device = ct._torch()
    import transformers
    d = root / ARM
    (d / "ckpt").mkdir(parents=True, exist_ok=True)
    rows = ct.open_rows(ct.ROOT)
    model, opt, s0 = cc8._init_state("BKup", device, d)        # A0's 256 + rebuilt moments, step-checked
    saves = tuple(late_states())
    until = a.until or r8p.LATE_UNTIL
    cs = codes()
    state, start = d / "resume.pt", s0
    if state.exists():
        r0 = torch.load(state, map_location=device, weights_only=False)
        if r0["code"] != cs:
            raise C8pRefused(f"resume state from code {r0['code']}, now {cs}")
        model.load_state_dict(r0["model"])
        opt.load_state_dict(r0["opt"])
        start = int(r0["step"])
    if until <= start:
        print(json.dumps({"arm": ARM, "resume_step": start, "nothing_to_train": True}))
        return 0
    meta_p = d / "meta.json"
    if meta_p.exists():
        m0 = json.loads(meta_p.read_text())
        if m0["n_micro"] != a.n_micro or m0["compile"] != a.compile:
            raise C8pRefused(f"BKL began with n_micro {m0['n_micro']}, compile {m0['compile']}")
    else:
        ct._jdump(meta_p, {"design": "trackC_writeup/design-C8p.md U1", "arm": ARM, "code": cs,
                           "n_micro": a.n_micro, "compile": a.compile, "attn": "sdpa",
                           "amp": "bf16 autocast, float32 master", "tf32": False,
                           "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
                           "transformers": transformers.__version__,
                           "init": ["A0", r8p.BRANCH_FROM, "moments as B_K (c4pdf_bk._moments)"],
                           "rate": f"peak; {r8p.C_LATE} x peak for {r8p.LATE_FROM + 1}-{r8p.LATE_TO}",
                           "saves": list(saves)})
    fwd = torch.compile(model) if a.compile else model
    log = (d / "train_log.jsonl").open("a")
    log.write(json.dumps({"segment": {"from": start, "until": until, "code": cs,
                                      "started": time.strftime("%Y-%m-%dT%H:%M:%S")}}) + "\n")
    _drop_orphans(d, start, saves, log)
    if start == s0 and not (d / "ckpt" / f"step{s0}").exists():
        ct.save_ckpt(model, d / "ckpt" / f"step{s0}")
    t0, last, losses = time.time(), start, []

    def save_state(s):
        tmp = state.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": s, "code": cs}, tmp)
        tmp.replace(state)
    for s in range(start + 1, until + 1):
        x = torch.from_numpy(ct.batch_of(rows, s - 1).astype(np.int64)).to(device, non_blocking=True)
        r = ct.step_once(fwd, opt, x, r8p.late_rate_factor(s) * ct.PEAK, a.n_micro)
        if not math.isfinite(r["loss"]):
            raise C8pRefused(f"{ARM} step {s}: loss {r['loss']}")
        r = {"step": s, **r, "wall_s": round(time.time() - t0, 2)}
        log.write(json.dumps(r) + "\n")
        log.flush()
        losses.append(r["loss"])
        if s in saves:
            ct.save_ckpt(model, d / "ckpt" / f"step{s}")
        if s in saves or s - last >= a.resume_every or s == until:
            save_state(s)
            last = s
        if s % pt.DIVERGE_EVERY == 0 or s == until:
            dv = ct.diverged(losses)
            if dv is not None:
                save_state(s)
                log.close()
                raise C8pRefused(f"{ARM} diverged at update {dv} of this segment: stopped at {s}")
        if s % 10 == 0 or s == until or s - s0 <= 2:
            print(json.dumps({"arm": ARM, "step": s, "lr": r["lr"]}), flush=True)   # no loss printed (unread)
    log.close()
    print(json.dumps({"done": ARM, "until": until, "wall_s": round(time.time() - t0)}), flush=True)
    return 0


# ---------------------------------------------------------------- U1: H-late, records, read

def hcheck(a) -> int:
    root, out = Path(a.root), Path(a.out)
    a0 = cc8._a0_256()
    bk = lambda s: ct.ckpt_dir(pt.ROOT, "BK", s)                  # noqa: E731
    inc_l = cc8.drift(ckpt_late(root, r8p.LATE_TO), ckpt_late(root, r8p.LATE_FROM))
    inc_k = cc8.drift(bk(r8p.LATE_TO), bk(r8p.LATE_FROM))
    d288 = cc8.drift(ckpt_late(root, r8p.LATE_FROM), bk(r8p.LATE_FROM))
    res = r8p.h_late(inc_l, inc_k, d288)
    up = cc8.arm_dir(cc8.ROOT, "BKup", r8p.C_LATE) / "ckpt"
    res["beside"] = {"inc_up_256_272": cc8.drift(up / f"step{r8p.UP_AT}", up / "step256"),
                     "drift_from_a0_256": {"BKL_304": cc8.drift(ckpt_late(root, r8p.LATE_TO), a0),
                                           "BK_304": cc8.drift(bk(r8p.LATE_TO), a0),
                                           "BP_272": cc8.drift(ct.ckpt_dir(pt.ROOT, "BP", r8p.UP_AT), a0)}}
    res["beside"]["inc_L_over_inc_up"] = inc_l / res["beside"]["inc_up_256_272"]
    rec = {"code": codes(), "bkl_dir": str((root / ARM).resolve()), "H-late": res}
    ct._jdump(out / "hcheck.json", rec)
    print(json.dumps({"H-late": res["pass"]}))
    return 0


def _source_ok(f: Path, want: Path) -> bool:
    return json.loads(f.read_text()).get("source") == str(want)


def records(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from trackC_writeup import c4_read as cr
    from transformers import AutoTokenizer
    torch, device = cr.c._torch_setup()
    out, root = Path(a.out), Path(a.root)
    tok = AutoTokenizer.from_pretrained(cr.TOKENIZER[0], revision=cr.TOKENIZER[1])
    first = True
    for s in late_states():
        d = ckpt_late(root, s)
        have = [cr.rec_path(out, ARM, s, p) for p in V1]
        if all(f.exists() for f in have):
            bad = [str(f) for f in have if not _source_ok(f, d)]
            if bad:
                raise C8pRefused(f"cached records from another source: {bad[:2]}")
            continue
        if not d.exists():
            raise C8pRefused(f"{d}: missing")
        model = cr.load_local(d, device)
        cr._records_of(model, tok, device, out, ARM, s, str(d))
        if first:
            r = json.loads(cr.rec_path(out, ARM, s, V1[0]).read_text())
            print(f"first record populated: {ARM} step {s}, n {r['n']}", flush=True)
            first = False
        del model
        torch.cuda.empty_cache()
    print(json.dumps({"arm": ARM, "records": len(late_states())}), flush=True)
    return 0


def read_late(a) -> int:
    from trackC_writeup import c4_read as cr
    from trackC_writeup import c4pdf_read as pr
    from trackC_writeup import c8_read as c8r
    out = Path(a.out)
    hc = json.loads((out / "hcheck.json").read_text())
    rdir = out / "records_root"
    st = late_states()
    want = Path(hc["bkl_dir"]) / "ckpt"
    bad = [(s, p) for s in st for p in V1 if not _source_ok(cr.rec_path(rdir, ARM, s, p), want / f"step{s}")]
    if bad:
        raise C8pRefused(f"records not from hcheck's {want}: {bad[:3]}")
    arms_tau = pr.gated_arms()
    recs = pr.load_recs(rdir, ARM, st)
    mats = pr.mats_of(recs, st, arms_tau)
    tr = {k: rl.transient(mats[k], st) for k in arms_tau}
    res = {"rules": {"c8p_rules": r8p.code_sha(), "c4pdf_rules": rl.code_sha()}, "code": codes(),
           "gated": list(arms_tau), "H-late": hc["H-late"]["pass"],
           "inputs": {"hcheck_sha256": _sha(out / "hcheck.json"),
                      "BKL_records": {"dir": str(rdir / ARM), "states": [st[0], st[-1], len(st)],
                                      "sha256": c8r._records_sha(rdir, ARM, st)}},
           "per_tau": tr}
    res["R_late"] = r8p.r_late({k: tr[k]["present"] for k in arms_tau},
                               {k: tr[k].get("onset") for k in arms_tau}, hc["H-late"]["pass"])
    ct._jdump(out / "reading_late.json", res)
    print(json.dumps({"R_late": res["R_late"], **{k: (v["present"], v.get("onset")) for k, v in tr.items()}}))
    return 0


# ---------------------------------------------------------------- U2: the collapse's depth

def registration(entries: Path = ENTRIES, registry: Path = REGISTRY, check_git: bool = True) -> str:
    if not entries.exists():
        return "pending"
    if check_git and not pt.committed(entries):
        raise C8pRefused(f"{entries}: counts only when committed (tracked and clean)")
    v = json.loads(entries.read_text()).get("depth")
    if v == "declined":
        return "declined"
    ids = {p.get("id") for p in json.loads(registry.read_text()).get("predictions", [])}
    if v not in ids:
        return "pending"
    if check_git and not pt.committed(registry):
        raise C8pRefused(f"{registry}: the entry counts only when the registry is committed")
    return f"registered as {v}"


def depth_states(arm: str) -> List[int]:
    if arm in ("Fp", "A0p"):
        return [s for s in ct.GRID if s <= 1000]
    if arm in ("F1p", "Fw"):
        return [s for s in rl.GRID_D if s <= 128]
    if arm in ("BKO", "BKup"):
        return [r8p.BRANCH_FROM + k for k in rl.OFFSETS if 0 < k <= 128]
    if arm == "BO8":
        return [s for s in cc8.t_states("BO8", 1000) if s > r8p.BRANCH_FROM]
    raise C8pRefused(f"arm {arm}")


def depth_ckpt(arm: str, s: int) -> Path:
    from trackC_writeup import c4pc_train as pct
    if arm in ("Fp", "A0p"):
        return ct.ckpt_dir(pct.ROOT, arm, s)
    if arm == "F1p":
        return ct.ckpt_dir(pt.ROOT / "rep2", "F1", s)
    if arm == "BKO":
        return ct.ckpt_dir(pt.ROOT, "BKO", s)
    if arm == "Fw":
        return cc8.ckpt_of(cc8.ROOT, "Fw", s)
    if arm == "BKup":
        return cc8.ckpt_of(cc8.ROOT, "BKup", s, r8p.C_LATE)
    if arm == "BO8":
        return cc8.ckpt_of(cc8.ROOT, "BO8", s)
    raise C8pRefused(f"arm {arm}")


def measure(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from trackA_force.a5_seeds import TOKENIZER
    from trackC_writeup import c2_aniso as c
    from trackC_writeup import c4_beside as cb
    from trackC_writeup import c4_read as cr
    from trackC_writeup import c8_stats as cs8
    from trackC_writeup import c8_stats_rules as sr
    from transformers import AutoTokenizer
    reg = registration()
    if reg == "pending":
        raise C8pRefused("U2's entry neither registered nor declined: no KU of a depth arm is computed")
    check_c_late()
    torch, device = c._torch_setup()
    out = Path(a.out)
    T = cs8.load_tables(U4_OUT)
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    rows = ct.open_rows(ct.ROOT)
    x_all = torch.from_numpy(np.asarray(rows[sr.EVAL_ROWS[0]:sr.EVAL_ROWS[1]]).astype(np.int64)).to(device)
    states = depth_states(a.arm)
    miss = [s for s in states if not depth_ckpt(a.arm, s).exists()]
    if miss:
        raise C8pRefused(f"{a.arm}: checkpoints missing at {miss[:5]}")
    f = out / f"depth_{a.arm}.json"
    res = json.loads(f.read_text()) if f.exists() else {"code": code_sha(), "rules": r8p.code_sha(), "arm": a.arm,
                                                         "registration": reg, "tables_sha256": T["sha256"],
                                                         "per_step": {}}
    if res["code"] != code_sha() or res["tables_sha256"] != T["sha256"]:
        raise C8pRefused(f"{f}: written by code {res['code']} on tables {res['tables_sha256'][:12]}")
    first = not res["per_step"]
    for s in states:
        if str(s) in res["per_step"]:
            if res["per_step"][str(s)]["source"] != str(depth_ckpt(a.arm, s)):
                raise C8pRefused(f"{f} step {s}: from another source")
            continue
        mdl = cr.load_local(depth_ckpt(a.arm, s), device)
        rec = cs8.measure_state(mdl, x_all, T, torch, device)
        n_states = mdl.config.num_hidden_layers + 1
        rec["er_mid"] = cb.summarise([cb.stats_of(c.states(mdl, tok, p, device)[0]) for p in V1], n_states)["er_mid"]
        rec["source"] = str(depth_ckpt(a.arm, s))
        if not all(np.isfinite(rec[k]) for k in ("KU", "KB", "er_mid")) or rec["n_kb"] < rec["n"] // 2:
            raise C8pRefused(f"{a.arm} step {s}: not populated {rec}")
        res["per_step"][str(s)] = rec
        ct._jdump(f, res)
        if first:
            print(f"first state populated: {a.arm} step {s}, n {rec['n']}, n_kb {rec['n_kb']}", flush=True)
            first = False
        del mdl
        torch.cuda.empty_cache()
    print(json.dumps({"arm": a.arm, "states": len(res["per_step"])}), flush=True)
    return 0


def _labels(arms_tau) -> Dict[str, Dict[str, bool]]:
    """Each depth arm's rule-T presence per gated τ, from the readings on file (A0p computed here)."""
    from trackC_writeup import c4_close as cl
    from trackC_writeup import c4pdf_read as pr
    u1, k, rep2 = (json.loads(p.read_text()) for p in (U1_REF, K_READING, REP2_REF))
    u3 = json.loads((U3_OUT / "reading_fw128.json").read_text())
    pres = {"Fp": {t: u1["per_tau"][t]["Fp"]["transient"]["present"] for t in arms_tau},
            "F1p": {t: rep2["reference"][t]["transient"]["present"] for t in arms_tau},
            "BKO": {t: k["K"][t]["BKO"]["present"] for t in arms_tau}}
    for arm in ("Fw", "BKup", "BO8"):
        pres[arm] = {t: u3["per_tau"][t][arm]["present"] for t in arms_tau}
    rdir, _ = pr.TRAINED["A0p"]
    recs = pr.load_recs(rdir, "A0p", ct.GRID)
    cut = list(pr.GRID_CUT)
    pres["A0p"] = {t: rl.transient(cl.per_transition(recs, t, list(ct.GRID))[:len(cut)], cut)["present"]
                   for t in arms_tau}
    return pres


def read_depth(a) -> int:
    from trackC_writeup import c4pdf_read as pr
    out = Path(a.out)
    reg = registration()
    if reg == "pending":
        raise C8pRefused("U2's entry neither registered nor declined")
    arms_tau = pr.gated_arms()
    if not arms_tau:
        raise C8pRefused("no arm is gated")
    pres = _labels(arms_tau)
    labels, ku, per = {}, {}, {}
    for arm in r8p.DEPTH_ARMS:
        f = out / f"depth_{arm}.json"
        d = json.loads(f.read_text())
        ps = {int(s): v["KU"] for s, v in d["per_step"].items()}
        m = r8p.ku_min(ps, depth_states(arm))
        er = {int(s): v["er_mid"] for s, v in d["per_step"].items()}
        labels[arm] = r8p.arm_label(pres[arm])
        ku[arm] = m["KU_min"]
        per[arm] = {**m, "label": labels[arm], "present": pres[arm], "sha256": _sha(f),
                    "beside_er_mid_min": min(er.values())}
    res = {"rules": r8p.code_sha(), "code": codes(), "registration": reg, "gated": list(arms_tau),
           "inputs": {"u1_reference": _sha(U1_REF), "reading_k": _sha(K_READING), "rep2_reference": _sha(REP2_REF),
                      "u3_reading": _sha(U3_OUT / "reading_fw128.json")},
           "per_arm": per, **r8p.r_depth(labels, ku)}
    ct._jdump(out / "reading_depth.json", res)
    print(json.dumps({"R_depth": res["R_depth"], **{a_: (round(v["KU_min"], 4), v["label"]) for a_, v in per.items()}}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="c8p")
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("train")
    q.add_argument("--root", default=str(ROOT))
    q.add_argument("--n-micro", type=int, default=512)
    q.add_argument("--no-compile", dest="compile", action="store_false")
    q.add_argument("--until", type=int)
    q.add_argument("--resume-every", type=int, default=25)
    for name in ("hcheck", "records"):
        q = sub.add_parser(name)
        q.add_argument("--root", default=str(ROOT))
        q.add_argument("--out", required=True, help="hcheck: the U1 dir; records: <U1 dir>/records_root")
    for name in ("read-late", "measure", "read-depth"):
        q = sub.add_parser(name)
        q.add_argument("--out", required=True)
        if name == "measure":
            q.add_argument("--arm", required=True, choices=r8p.DEPTH_ARMS)
    a = p.parse_args(argv)
    return {"train": train, "hcheck": hcheck, "records": records, "read-late": read_late, "measure": measure,
            "read-depth": read_depth}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
