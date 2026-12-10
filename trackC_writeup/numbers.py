"""
trackC_writeup/numbers.py — C2's numbers and figures, each from its record (`design-C2.md`
"Numbers and figures"; unit 2, 2026-10-22).

Three steps, so that only the first needs the main tree's `data/`:

- **produce** reads every record in `RECORDS`, computes each key in `KEYS` from it and writes
  `trackC_writeup/numbers.json` (tracked): every key's value and record, every record's sha256.
  A record whose sha256 differs from the table's is refused until named with `--reread` (the
  change has been read); a key with no record cannot be written.
- **render** fills `draft-C2.src.md`'s `{{key}}` / `{{key|fmt}}` slots from the table and writes
  `draft-C2.md`. An unknown key or format refuses. `check` renders in memory and fails if the
  tracked `draft-C2.md` differs, so CI checks the draft against the table on any checkout.
- **figures** draws figures 1–10 from the table alone (matplotlib): `fig/fig*.svg` for the
  Markdown draft and `tex/fig/fig*.pdf` for the LaTeX one (`to_tex.py`), both deterministic.
  Figure 6 is an illustration computed in `_toy`, not a record.
- **paper-figures** draws the figures only the user's LaTeX source `paper/` uses (C2p unit 2,
  Blocked 108 (a): appendix A's ρ; figure 12, the energy ridgeline, the user's, 2026-10-28; figure 13,
  the layer × step small multiples) into `fig/paper/`, from the table alone; nothing here writes
  into `paper/`, so each is copied there by hand.

Numbers a paper reports are that paper's and carry its citation; numbers from this project's
records and from Pythia's released training configs are keys.

    METS_DATA=<main>/data python -m trackC_writeup.numbers produce [--reread data:<path> ...]
    python -m trackC_writeup.numbers render | check | figures | paper-figures
    python -m trackC_writeup.to_tex build | check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from fractions import Fraction
from pathlib import Path
from statistics import median
from typing import Callable, Dict, List, Optional, Sequence

REPO = Path(os.environ.get("METS_REPO", str(Path(__file__).resolve().parents[1])))
DATA = Path(os.environ.get("METS_DATA", str(REPO / "data")))
HERE = Path(__file__).resolve().parent
TABLE = HERE / "numbers.json"
SOURCE = HERE / "draft-C2.src.md"
DRAFT = HERE / "draft-C2.md"
FIGDIR = HERE / "fig"
PDFDIR = HERE / "tex" / "fig"        # the LaTeX draft's copies (`to_tex.py`)
PAPERFIG = HERE / "fig" / "paper"     # figures only `paper/` uses (C2p unit 2); copied into `paper/fig/` by hand

#: Record ids: `data:` under METS_DATA (the main tree's, never added), `repo:` tracked.
RECORDS = {
    "a5_seed0": "data:trackA/a5/2026-10-20-u1/seed0/gate.json",
    "a5_score": "data:trackA/a5/2026-10-20-u2/score.json",
    "a5_plan0": "data:trackA/a5/2026-10-20-u1/seed0/plan.json",
    "a5_audit": "repo:claims/audits/p_a5_real_run.json",
    "registry": "repo:claims/registry.json",
    "a3": "data:trackA/a3/2026-10-20-A3u5/a3_rows.json",
    "s2_readings": "data:trackS/s2/2026-10-21-u2/readings.json",
    "s2_gates": "data:trackS/s2/2026-10-21-u2/gate_read.json",
    "metrics": "repo:core/metrics.py",
    "evalues": "repo:core/evalues.py",
    # EleutherAI/pythia models/{70M,160M,410M}/pythia-*.yml, fetched 2026-10-22 from main at a19eecb807ec
    "cfg_70m": "data:trackC/configs/pythia-70m.yml",
    "cfg_160m": "data:trackC/configs/pythia-160m.yml",
    "cfg_410m": "data:trackC/configs/pythia-410m.yml",
    # C2's own runs (units 3, 3s, 3b, 3c), S1's ρ, and GPT-2 small's logged LR (unit 4)
    "c3": "data:trackC/c2u3/2026-10-22-run/reading.json",
    "c3s": "data:trackC/c2u3s/2026-10-22-run/reading.json",
    "c3b": "data:trackC/c2u3b/2026-10-22-run/reading.json",
    "c3c": "data:trackC/c2u3c/2026-10-22-run/reading.json",
    "s1_r1": "data:trackS/s1/2026-10-21-u2-r1/r1.json",
    "s1_qk": "data:trackS/s1/2026-10-21-u3-r1qk/r1_qk.json",
    "gpt2_lr": "repo:trackC_writeup/gpt2_small_lr_log.json",
    "c5mean": "data:trackC/c2u5/2026-10-23-mean/profile.json",
    "c5b": "data:trackC/c2u5b/2026-10-23/readings.json",
    "push": "repo:trackC_writeup/p_a5_push_record.json",
    # C5 on M2 (figures 9 and 10; C2p unit 1): each seed's massive set, and unit 2's reading
    "c5set0": "data:trackC/c5/2026-10-23-u1/seed0/set.json",
    "c5u1": "data:trackC/c5/2026-10-23-u1/reading.json",
    "c5u2": "data:trackC/c5/2026-10-24-u2/reading.json",
    # C2p unit 2 (§4.1's M2 paragraph): unit 2's frozen constants (the plant's size, "few", recurrence)
    "c5mean_src": "repo:trackC_writeup/c5_mean.py",
    # Figure 12 (the user's, 2026-10-28): seed 0's E₁ at every step and state, and the identity reference
    "ridge": "data:trackC/c2ridge/2026-10-28/ridge.json",
    # figure 13 (the user's, 2026-10-29): the layer × step small multiples from data/phase12 (`c2_grid.py`)
    "lxs": "data:trackC/c2grid/2026-12-10/grid.json",   # + E2 per block (Blocked 116″, 2026-12-10)
    # C6 (§1, §7; the close-out, Blocked 129 (a)): U1b's centred reading on pythia-70m-warmup01, and
    # the in-sample calibration its label is quoted with (U1's record, `centred_only_3arms`)
    "c6u1b": "data:trackC/c6/2026-11-01-u1b/reading.json",
    "c6cal": "data:trackC/c6/2026-11-01-u1/calibration_127a.json",
    # C4 (§7; the close-out, 2026-11-14): U3's registered reading on the flat arm, and the close-out's
    # post hoc description (`c4_close.py`: per-transition counts, the induction witness per head)
    "c4read": "data:trackC/c4/2026-11-12-u2/reading.json",
    "c4close": "data:trackC/c4/2026-11-14-close/close.json",
    # C4′ (§7; the close-out, 2026-11-17): U2's reading of the flat arm against the harness arm's
    # path (`c4p_path.py`, per-token KL on 64 held-out rows) and its gate (the null and the seeds)
    "c4pread": "data:trackC/c4p/2026-11-17-u2/reading.json",
    "c4pgate": "data:trackC/c4p/2026-11-17-u2/gate.json",
    # C4′ (c) (§7; the close-out, 2026-11-22): U3's scores of the five registered leans
    # (`c4pc_read.py score`) and the measured readings M1–M4 (`measure`) on the replicate pair
    "c4pcscore": "data:trackC/c4pc/2026-11-22-u3/scores.json",
    "c4pcmeas": "data:trackC/c4pc/2026-11-22-u3/measured.json",
    # C9 (§4, §4.2, §5, §7; the close-out with U4, 2026-11-26, Blocked 181 (i) (a)): U1's mean's
    # term on every model, U2b's pairs off 410m, U3's ten 160m seeds
    "c9u1": "data:trackC/c9/2026-11-25-u1/u1.json",
    "c9u2b": "data:trackC/c9/2026-11-26-u2b/reading.json",
    "c9u3": "data:trackC/c9/2026-11-26-u3/reading.json",
    # U2b's gates on GPT-2 small's five seeds (§5 "On other models": every gated row's snapped arm fails)
    **{f"c9g_{s}": f"data:trackC/c9/2026-11-26-u2b/gate/{s}.json"
       for s in ("alias", "battlestar", "caprica", "darkmatter", "expanse")},
    # C8′ (§7's C8 paragraph, `draft-C8-paper.md`; C8′'s close, 2026-12-02, Blocked 200 (a)): (m) U2's
    # registered read on `test`, (n1)'s both-order read on `val`, (o)'s shared-step read and its bound
    "c8pj": "data:trackC/c8p/2026-11-30-j/reading.json",
    "c8ph": "data:trackC/c8p/2026-11-30-h/reading.json",
    "c8pm": "data:trackC/c8p/2026-12-02-m-u2/reading.json",
    "c8pn": "data:trackC/c8p/2026-12-02-n1/reading.json",
    "c8po": "data:trackC/c8p/2026-12-02-o/reading.json",
    "c8pob": "data:trackC/c8p/2026-12-02-o/bound.json",
}
#: U1's models under the names a slot's `[sub]` can carry (`\w+`, no hyphens)
C9_MODELS = {"p410": "pythia-410m", "p160": "pythia-160m", "p70": "pythia-70m",
             "w01": "pythia-70m-warmup01", "gpt2": "gpt2-small", "harness": "70m-harness",
             "flat": "70m-flat"}
C9_GPT2 = ("alias", "battlestar", "caprica", "darkmatter", "expanse")
SEEDS = tuple(str(s) for s in range(1, 10))
#: The grid A5's V series are indexed on (`trackA_force.a1a.STEPS`); a claim checks A3's equals it.
GRID = (0, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000, 2000, 4000, 8000, 16000, 32000, 54000, 143000)
S2_STEPS = ("0", "256", "512", "1000", "2000", "4000", "143000")
#: The rows §5's table and figure 2 show, in the order of their dates.
A3_ROWS = ("E5", "E6u", "E6b", "E1", "E2", "E8", "E3", "E4", "E10")
A3_FLOORED = ("E5", "E6u", "E6b", "E2", "E8", "E3", "E4", "E7")    # dated by §5's locator with a floor
#: S2's scored steps (R1's cells after the break) and R2's (the steps where copying exists).
S2_SCORED = ("512", "1000", "2000", "4000", "143000")
S2_R2 = ("1000", "2000", "4000", "143000")
#: S1's families and steps (`design-S1.md`); QK's ρ is in its own record (S1 unit 3).
S1_FAMILIES = ("qk_query", "qk_key", "ov_write", "ov_cplx", "ov_read", "ov_neg", "ov_pos")
S1_STEPS = ("0", "128", "256", "512", "1000", "2000", "4000", "143000")
#: 3c's seeds, and its two fixed centred arms (the other two are derived; `design-C2.md` "Unit 3c").
C3C_SEEDS = ("alias", "battlestar", "caprica", "darkmatter", "expanse")
C3C_FIXED = ("0.0001", "0.0003")


class Refused(SystemExit):
    pass


def resolve(rid: str) -> Path:
    kind, _, rel = rid.partition(":")
    if kind == "data":
        return DATA / rel
    if kind == "repo":
        return REPO / rel
    raise Refused(f"refusing: record id {rid!r} is neither data: nor repo:")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def yml(text: str) -> dict:
    """The Pythia configs are NeoX's YAML-with-comments; read only `"key": scalar` lines."""
    out = {}
    for m in re.finditer(r'^\s*"([\w-]+)":\s*([^,\n{\[]+?|\[[^\]]*\])\s*,?\s*$', text, re.M):
        v = m.group(2).strip()
        try:
            out[m.group(1)] = json.loads(v)
        except json.JSONDecodeError:
            out[m.group(1)] = v
    return out


def load(rid: str) -> object:
    p = resolve(rid)
    if not p.is_file():
        raise Refused(f"refusing: record {rid} is absent ({p})")
    if p.suffix == ".py":
        return p.read_text()
    return yml(p.read_text()) if p.suffix == ".yml" else json.loads(p.read_text())


def constant(src: str, name: str) -> float:
    """A module-level numeric constant, read from the source (`name: type = value` or `name = value`,
    a trailing comment allowed)."""
    m = re.search(rf"^{name}\s*(?::[^=]+)?=\s*([-+\d.eE]+)\s*(?:#.*)?$", src, re.M)
    if not m:
        raise Refused(f"refusing: no constant {name} in the source")
    return float(m.group(1))


# ---------------------------------------------------------------------------
# The keys: name -> (record, function of that record's contents)
# ---------------------------------------------------------------------------

def _p_a5(reg: dict) -> dict:
    entries = reg if isinstance(reg, list) else reg.get("predictions", [])
    return next(e for e in entries if e.get("id") == "P-A5")


def _steps(a3: dict) -> List[int]:
    return list(a3["steps"])


def _i(step: int) -> int:
    return GRID.index(step)


def _upto(v: Sequence[float], step: int) -> List[float]:
    """V at every grid step up to and including `step`."""
    return list(v[:_i(step) + 1])


def _between(v: Sequence[float], lo: int, hi: int) -> List[float]:
    return list(v[_i(lo):_i(hi) + 1])


def _v(score: dict, seed: str) -> List[float]:
    v = score["notes"][seed]["V"]
    if len(v) != len(GRID):
        raise Refused(f"refusing: seed {seed}'s V has {len(v)} steps, not the {len(GRID)} of GRID")
    return v


def _late_rise(v: Sequence[float]) -> List[int]:
    """The consecutive pair of steps after 4000 across which V rises most."""
    j = max(range(_i(4000), len(GRID) - 1), key=lambda i: v[i + 1] - v[i])
    return [GRID[j], GRID[j + 1]]


def _at(a3: dict, series: Sequence[float], step: int) -> float:
    return series[_steps(a3).index(step)]


def _d10_pairs(score: dict) -> Dict[str, dict]:
    """Each seed's previous-token–induction pair, where both rows are located."""
    out = {}
    for s in SEEDS:
        p = next(x for x in score["notes"][s]["d10"]["pairs"] if x["pair"] == "prev–ind")
        if p.get("tie") is not None:
            out[s] = p
    return out


FALSIFIER_K = 3        # P-A5's registered falsifier, K <= 3; a claim checks it against the registry


def _binom_tail(n: int, p: float, k: int) -> float:
    """P(Bin(n, p) >= k), exact."""
    from math import comb
    return sum(comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1))


def _lane_at(k: dict, row: str, step: int) -> float:
    return k["a3.lanes"][row]["y"][k["grid.steps"].index(step)]


def _utc(iso: str):
    from datetime import datetime, timezone
    return datetime.fromisoformat(iso).astimezone(timezone.utc)


def _early_argmax(score: dict) -> int:
    """The grid step (of 0, 2, 4) at which the largest early count sits, on the seed that has it."""
    seed = max(SEEDS, key=lambda k: max(_upto(_v(score, k), 4)))
    v = _upto(_v(score, seed), 4)
    return GRID[v.index(max(v))]


def _lane(a3: dict, rid: str) -> dict:
    return next(x for x in a3["reading"]["lanes"] if x["id"] == rid)


def _verdicts(a3: dict, v: str) -> int:
    return sum(p["verdict"] == v for p in a3["reading"]["pairs"])


def _s2_cells(rec: dict, arm: str) -> dict:
    cells = rec["R1"][arm]["cells"]
    return {s: {"value": cells[s]["value"], **cells[s]["ctl"]} for s in S2_STEPS if s in cells}


def _g3p(rec: dict) -> dict:
    return {s: {"value": c["value"], **c["ctl"]} for s, c in rec["G3p"]["cells"].items()}


def _span(xs) -> List[float]:
    xs = list(xs)
    return [min(xs), max(xs)]


def _c8_span(r: dict, pairs: Sequence[str]) -> List[float]:
    """C8′: the span of the named pairs' mean d per item over the gated τ."""
    return _span(r["pairs"][p]["per_tau"][k]["mean"] for p in pairs for k in r["gated"])


def _c8_at(r: dict, arm: str, step: int, tau: str = "0.0001") -> float:
    """C8′ (o): an arm's mean outside count at one of its steps (τ 1e-4, as the one page)."""
    ps = r["beside"]["per_state_mean"][arm]
    return ps["mean"][tau][ps["steps"].index(step)]


def _c8_n(r: dict) -> int:
    """C8′: the items read (every arm's S has one entry per item)."""
    ns = {len(v) for a in r["S"].values() for v in a.values()}
    if len(ns) != 1:
        raise Refused(f"refusing: C8′ arms read different item counts {sorted(ns)}")
    return ns.pop()


def _c3_matched(c3: dict) -> float:
    """The centred plateau at the matched tolerance (1e-4, post hoc in unit 3) over the uncentred one."""
    v = c3["beside"]["V_centred_at_tol"]["0.0001"]
    plat = sorted(v[_i(s)] for s in (1000, 2000, 4000))[1]
    return plat / c3["verdict"]["plateau_uncentred"]


def _c3s_arms(c3s: dict):
    """(seed, arm, the arm's row) over the 9 seeds and the four centred arms."""
    for s in SEEDS:
        for tau, arm in c3s["per_seed"][s]["arms"].items():
            yield s, tau, arm


def _cfrac(c3s: dict, brk: int, tau: Optional[float] = None) -> List[float]:
    """The centred count at the uncentred break over its own plateau, on the seeds (0 included)
    that break at `brk`, at every arm or at the one named."""
    runs = [c3s["seed0_development"]] + [c3s["per_seed"][s] for s in SEEDS]
    return [a["V_c_at_break"] / a["plateau_centred"] for r in runs if r["break_step"] == brk
            for t, a in r["arms"].items() if tau is None or float(t) == tau]


def _c3c_dates(c3c: dict, arms: Sequence[str]) -> List[int]:
    return [c3c["per_seed"][s]["centred"]["arms"][a]["step"] for s in C3C_SEEDS for a in arms]


def _c3c_step_arms(c3c: dict, seed: str) -> List[float]:
    """The centred arms whose date falls in step's centred band, on one seed."""
    band = c3c["predicted"]["centred"]["step"]
    return [float(t) for t, a in c3c["per_seed"][seed]["centred"]["arms"].items() if a["step"] in band]


def _c3c_at(c3c: dict, step: int) -> List[float]:
    i = c3c["grid"].index(step)
    return _span(c3c["beside"][s]["V_u"][i] for s in C3C_SEEDS)


def _lr(log: dict) -> Dict[str, list]:
    return {s: v["lr"] for s, v in log["seeds"].items()}


def _s1_fams(rec: dict) -> List[str]:
    """The families a record reads ρ for (S1 unit 2's record leaves QK's to unit 3's)."""
    return [f for f in S1_FAMILIES if "PR" in rec["cells"].get(f"0|{f}", {})]


def _s1_leaves(rec: dict) -> Dict[str, int]:
    """Each family's first step whose participation ratio leaves the null's band (S1's reading)."""
    out = {}
    for f in _s1_fams(rec):
        for s in S1_STEPS:
            c = rec["cells"][f"{s}|{f}"]
            if not c["band"]["PR_min"] <= c["PR"] <= c["band"]["PR_max"]:
                out[f] = int(s)
                break
    return out


def _s1_rho(rec: dict, step: str) -> Dict[str, float]:
    return {f: rec["cells"][f"{step}|{f}"]["rho"] for f in _s1_fams(rec)}


#: Unit 5b's steps: the break's window and induction's step (R6), and the steps after (R6, late).
C5B_EARLY = ("128", "256", "512", "1000")
C5B_LATE = ("2000", "4000", "8000", "16000", "32000", "54000", "143000")


def _r1_out(r: dict) -> List[tuple]:
    """The (seed, prompt, date) series R1 dates outside the window."""
    return [(int(s), p, d) for s, x in r["per_seed"].items() for p, d in x["R1"]["dates"].items()
            if d not in r["window"]]


def _c5seeds(r: dict) -> Dict[str, dict]:
    """C5's readings keep seed 0 (the development set) apart from the nine; the figures draw all ten."""
    return dict(r["per_seed"], **{"0": r["seed0_development"]})


def _pmean(rows) -> List[float]:
    """Each state's mean over the prompts' series."""
    rows = list(rows)
    return [sum(c) / len(rows) for c in zip(*rows)]


def _c5b_s_exc(r: dict) -> int:
    """Drops at 128–1000 where the mean's term carries half or less (from each step's share)."""
    b = r["R6"]["by_step"]
    return sum(round(b[s]["drops"] * (1 - b[s]["s_gt_half_share"])) for s in C5B_EARLY)


KEYS: Dict[str, tuple] = {
    # Pythia's released training configs (§2.3, §3)
    "cfg.train_iters": ("cfg_410m", lambda c: c["train-iters"]),
    "cfg.warmup_pct": ("cfg_410m", lambda c: c["warmup"] * 100),
    "cfg.warmup_steps": ("cfg_410m", lambda c: round(c["warmup"] * c["train-iters"])),
    "cfg.lr_floor_ratio": ("cfg_410m", lambda c: c["min_lr"] / c["optimizer_lr"]),
    "cfg.lr_410m": ("cfg_410m", lambda c: c["optimizer_lr"]),
    "cfg.lr_160m": ("cfg_160m", lambda c: c["optimizer_lr"]),
    "cfg.lr_70m": ("cfg_70m", lambda c: c["optimizer_lr"]),
    "cfg.warmup_160m": ("cfg_160m", lambda c: round(c["warmup"] * c["train-iters"])),
    "cfg.warmup_70m": ("cfg_70m", lambda c: round(c["warmup"] * c["train-iters"])),
    "cfg.seq_len": ("cfg_410m", lambda c: c["seq-length"]),
    "cfg.layers": ("cfg_410m", lambda c: c["num-layers"]),
    "cfg.layers_160m": ("cfg_160m", lambda c: c["num-layers"]),
    "cfg.layers_70m": ("cfg_70m", lambda c: c["num-layers"]),
    "cfg.width": ("cfg_410m", lambda c: c["hidden-size"]),
    "cfg.heads": ("cfg_410m", lambda c: c["num-attention-heads"]),
    "cfg.heads_total": ("cfg_410m", lambda c: c["num-layers"] * c["num-attention-heads"]),
    "cfg.layers_m1": ("cfg_410m", lambda c: c["num-layers"] - 1),
    "cfg.warmup_half": ("cfg_410m", lambda c: round(c["warmup"] * c["train-iters"] / 2)),
    "cfg.states": ("cfg_410m", lambda c: c["num-layers"] + 1),
    "cfg.early_saves": ("cfg_410m", lambda c: c["extra-save-iters"]),
    "cfg.save_every": ("cfg_410m", lambda c: c["checkpoint-factor"]),
    # the grid and the prompts (§3)
    "grid.steps": ("a3", _steps),
    "grid.n": ("a3", lambda a: len(_steps(a))),
    "grid.n_to4000": ("a3", lambda a: sum(0 < s <= 4000 for s in _steps(a))),
    "a5.prompts_hash": ("a5_seed0", lambda g: g["prompts_hash"]),
    "a5.max_tokens": ("a5_plan0", lambda p: p["max_tokens"]),
    "a5.dtype": ("a5_plan0", lambda p: p["dtype"]),
    "a5.tf32": ("a5_plan0", lambda p: p["tf32"]),
    "rel_tol": ("metrics", lambda s: constant(s, "ENERGY_VIOLATION_REL_TOL")),
    "kappa": ("evalues", lambda s: constant(s, "DEFAULT_KAPPA")),
    "a5.n_prompts": ("a5_seed0", lambda g: len(g["sensitivity"]["leave_one_out"])),
    # seed 0 (§4; A5's gate record, whose V equals A3's E1 and the panel's)
    "s0.V": ("a5_seed0", lambda g: g["known_answer"]["V"]),
    "s0.V256": ("a5_seed0", lambda g: g["known_answer"]["V"][_i(256)]),
    "s0.V512": ("a5_seed0", lambda g: g["known_answer"]["V"][_i(512)]),
    "s0.Vmax_to128": ("a5_seed0", lambda g: max(_upto(g["known_answer"]["V"], 128))),
    "s0.late_rise": ("a5_seed0", lambda g: _late_rise(g["known_answer"]["V"])),
    "s0.plateau": ("a5_seed0", lambda g: g["known_answer"]["break"]["plateau_median"]),
    "s0.break": ("a5_seed0", lambda g: g["known_answer"]["break"]["step"]),
    "s0.V_end": ("a5_seed0", lambda g: g["known_answer"]["V"][-1]),
    "s0.ln1_break": ("a5_seed0", lambda g: g["d10"]["seed_reading"]["beside_ln1_b35"]["break"]["step"]),
    "s0.energy_rel_diff": ("a5_seed0", lambda g: g["known_answer"]["energy_max_rel_diff"]),
    "s0.V_equal": ("a5_seed0", lambda g: g["known_answer"]["V_equal"]),
    "s0.tols": ("a5_seed0", lambda g: sorted(float(t) for t in g["sensitivity"]["rel_tol"])),
    "s0.tol_steps": ("a5_seed0", lambda g: [g["sensitivity"]["rel_tol"][t]["step"]
                                            for t in sorted(g["sensitivity"]["rel_tol"], key=float)]),
    "s0.loo_steps": ("a5_seed0", lambda g: sorted({v["step"] for v in g["sensitivity"]["leave_one_out"].values()})),
    # the registration (§3)
    "reg.at": ("a5_audit", lambda a: a["order"]["registered_at"]),
    "reg.first_record": ("a5_audit", lambda a: a["order"]["first_record_at"]),
    "reg.commit": ("a5_audit", lambda a: a["order"]["registered_commit"][:7]),
    "reg.first": ("a5_audit", lambda a: a["order"]["registered_first"]),
    "reg.lag_min": ("a5_audit", lambda a: round((_utc(a["order"]["first_record_at"])
                                                 - _utc(a["order"]["registered_at"])).total_seconds() / 60)),
    "reg.falsifier_K": ("registry", lambda r: int(re.search(r"K <= (\d+)", _p_a5(r)["falsifier"]).group(1))),
    "reg.p0": ("a5_score", lambda s: str(Fraction(s["p0"]).limit_denominator(100))),
    "reg.falsifier_p": ("a5_score", lambda s: _binom_tail(s["n"], s["p0"], FALSIFIER_K + 1)),
    "reg.pushed_at": ("push", lambda r: r["events"][0]["timestamp"].replace("Z", "+00:00")),
    "reg.pushed_kind": ("push", lambda r: r["events"][0]["activity_type"]),
    "reg.pushed_has_commit": ("push", lambda r: r["contained_in"][r["events"][0]["after"][:7]]),
    # the mean's term ‖m‖² by layer, read after the dates (unit 5, c2_mean_profile.py)
    "mean.falls": ("c5mean", lambda r: {st: [r["seeds_data"][s]["falls_all"][st] for s in map(str, r["seeds"])]
                                        for st in ("128", "256", "512", "1000")}),
    "mean.frame_falls": ("c5mean", lambda r: sum(d["falls_all"][st] - d["falls_inner"][st]
                                                 for d in r["seeds_data"].values() for st in ("128", "256", "512", "1000"))),
    "mean.n_trans": ("c5mean", lambda r: r["transitions_all"]),
    # the referee's readings from records (unit 5b, c2_readings.py; design-C2.md "Unit 5b")
    "rd.map": ("c5b", lambda r: r["R2"]["map"]),
    "rd.depth": ("c5b", lambda r: r["R7"]["e1_prompt_mean"]),
    "rd.r1_n": ("c5b", lambda r: r["R1"]["series"]),
    "rd.r1_inside": ("c5b", lambda r: r["R1"]["inside"]),
    "rd.r1_out_n": ("c5b", lambda r: len(_r1_out(r))),
    "rd.r1_out_prompts": ("c5b", lambda r: sorted({p for _, p, _ in _r1_out(r)})),
    "rd.r1_out_steps": ("c5b", lambda r: sorted({d for _, _, d in _r1_out(r)})),
    "rd.r1_share": ("c5b", lambda r: _span(r["R1"]["max_prompt_share_at_break"])),
    "rd.map_median": ("c5b", lambda r: {s: v["median_t"] for s, v in r["R2"]["at"].items()}),
    "rd.map_top": ("c5b", lambda r: {s: sorted(t["t"] for t in v["top3"]) for s, v in r["R2"]["at"].items()}),
    "rd.frame_share": ("c5b", lambda r: r["R3"]["frame_share"]),
    "rd.inner_dates": ("c5b", lambda r: r["R3"]["dates"]),
    "rd.inner_inside": ("c5b", lambda r: r["R3"]["inside"]),
    "rd.net_n": ("c5b", lambda r: r["R4"]["0"]["series"]),
    "rd.net_min_pos": ("c5b", lambda r: min(v["net_positive"] for v in r["R4"].values())),
    "rd.net_median": ("c5b", lambda r: {s: r["R4"][s]["net_median"] for s in ("128", "512", "1000", "143000")}),
    "rd.net_inner_late": ("c5b", lambda r: _span(r["R4"][s]["net_inner_positive"] for s in C5B_LATE[2:])),
    "rd.net_inner_early": ("c5b", lambda r: min(r["R4"][str(s)]["net_inner_positive"] for s in GRID if s < 8000)),
    "rd.late_dates": ("c5b", lambda r: r["R5"]["dates"]),
    "rd.late_inside": ("c5b", lambda r: r["R5"]["inside"]),
    "rd.late_plateaus": ("c5b", lambda r: _span(r["R5"]["plateaus"])),
    "rd.late_moved": ("c5b", lambda r: [s for s in range(len(r["R5"]["dates"]))
                                        if r["R5"]["dates"][s] != r["per_seed"][str(s)]["break"]]),
    "rd.mfall_at": ("c5b", lambda r: {s: r["R6"]["by_step"][s]["m_fall_share_at_drops"] for s in C5B_EARLY}),
    "rd.mfall_late": ("c5b", lambda r: min(r["R6"]["by_step"][s]["m_fall_share_at_drops"] for s in C5B_LATE)),
    "rd.drops_early": ("c5b", lambda r: sum(r["R6"]["by_step"][s]["drops"] for s in C5B_EARLY)),
    "rd.s_exc": ("c5b", _c5b_s_exc),
    "rd.s_median": ("c5b", lambda r: _span(r["R6"]["by_step"][s]["s_median"] for s in C5B_EARLY[1:])),
    "rd.s_late": ("c5b", lambda r: _span(r["R6"]["by_step"][s]["s_gt_half_share"] for s in C5B_LATE)),
    # R6's base rate over every move (post hoc, `/challenge-pr` on #261 finding 1)
    "rd.same_dir": ("c5b", lambda r: _span(v["same_direction_share"] for v in r["R6"]["by_step"].values())),
    "rd.m_any_fall": ("c5b", lambda r: _span(v["m_fall_share_at_any_e_fall"] for v in r["R6"]["by_step"].values()
                                             if v["m_fall_share_at_any_e_fall"] is not None)),
    "rd.s_rises": ("c5b", lambda r: {s: r["R6"]["by_step"][s]["s_gt_half_share_rises"] for s in ("16", "32")}),
    "rd.s_rises_min_from128": ("c5b", lambda r: min(r["R6"]["by_step"][s]["s_gt_half_share_rises"]
                                                    for s in C5B_EARLY + C5B_LATE)),
    # the nine seeds (§4)
    "a5.K": ("a5_score", lambda s: s["K"]),
    "a5.n": ("a5_score", lambda s: s["n"]),
    "a5.p": ("a5_score", lambda s: s["p"]),
    "a5.E": ("a5_score", lambda s: s["e"]),
    "a5.steps": ("a5_score", lambda s: [s["per_seed"][k]["step"] for k in SEEDS]),
    "a5.n512": ("a5_score", lambda s: sum(s["per_seed"][k]["step"] == 512 for k in SEEDS)),
    "a5.at256": ("a5_score", lambda s: [int(k) for k in SEEDS if s["per_seed"][k]["step"] == 256]),
    "a5.outliers": ("a5_score", lambda s: [int(k) for k in SEEDS if s["per_seed"][k]["outlier"]]),
    "a5.V": ("a5_score", lambda s: {k: _v(s, k) for k in SEEDS}),
    "a5.plateau_min": ("a5_score", lambda s: min(s["per_seed"][k]["plateau_median"] for k in SEEDS)),
    "a5.plateau_max": ("a5_score", lambda s: max(s["per_seed"][k]["plateau_median"] for k in SEEDS)),
    "a5.plateaus": ("a5_score", lambda s: [s["per_seed"][k]["plateau_median"] for k in SEEDS]),
    "a5.V128_max": ("a5_score", lambda s: max(_v(s, k)[_i(128)] for k in SEEDS)),
    "a5.half_min": ("a5_score", lambda s: min(s["per_seed"][k]["plateau_median"] for k in SEEDS) / 2),
    "a5.V512_min": ("a5_score", lambda s: min(_v(s, k)[_i(512)] for k in SEEDS)),
    "a5.half_max": ("a5_score", lambda s: max(s["per_seed"][k]["plateau_median"] for k in SEEDS) / 2),
    "a5.step0_seeds": ("a5_score", lambda s: [int(k) for k in SEEDS if _v(s, k)[0] > 0]),
    "a5.step0_n": ("a5_score", lambda s: sum(_v(s, k)[0] > 0 for k in SEEDS)),
    "a5.step0_min": ("a5_score", lambda s: min(_v(s, k)[0] for k in SEEDS if _v(s, k)[0] > 0)),
    "a5.step0_max": ("a5_score", lambda s: max(_v(s, k)[0] for k in SEEDS)),
    "a5.early_max": ("a5_score", lambda s: max(max(_upto(_v(s, k), 4)) for k in SEEDS)),
    "a5.early_max_seed": ("a5_score", lambda s: int(max(SEEDS, key=lambda k: max(_upto(_v(s, k), 4))))),
    "a5.early_max_step": ("a5_score", lambda s: _early_argmax(s)),
    "a5.step0_clean": ("a5_score", lambda s: sum(_v(s, k)[0] == 0 for k in SEEDS)),
    "a5.mid_max": ("a5_score", lambda s: max(max(_between(_v(s, k), 8, 64)) for k in SEEDS)),
    "a5.ln1_512": ("a5_score", lambda s: sum(s["notes"][k]["beside_ln1_b35"]["break"]["step"] == 512
                                             for k in SEEDS)),
    "a5.d10_n": ("a5_score", lambda s: len(_d10_pairs(s))),
    "a5.d10_tie_steps": ("a5_score", lambda s: sorted({p["steps"][0] for p in _d10_pairs(s).values() if p["tie"]})),
    "a5.d10_tied": ("a5_score", lambda s: sum(p["tie"] for p in _d10_pairs(s).values())),
    "a5.d10_prev": ("a5_score", lambda s: sum(p.get("further") == "prev" for p in _d10_pairs(s).values())),
    "a5.d10_other": ("a5_score", lambda s: [int(k) for k, p in _d10_pairs(s).items()
                                            if p.get("further") not in (None, "prev")]),
    "a5.d10_unlocated": ("a5_score", lambda s: [int(k) for k in SEEDS if k not in _d10_pairs(s)]),
    "a5.d10_prev_share": ("a5_score", lambda s: [min(p["shares"][0] for p in _d10_pairs(s).values()
                                                     if p.get("further") == "prev"),
                                                 max(p["shares"][0] for p in _d10_pairs(s).values()
                                                     if p.get("further") == "prev")]),
    "a5.d10_ind_share": ("a5_score", lambda s: [min(p["shares"][1] for p in _d10_pairs(s).values()
                                                    if p.get("further") == "prev"),
                                                max(p["shares"][1] for p in _d10_pairs(s).values()
                                                    if p.get("further") == "prev")]),
    # the timeline (§5; seed 0)
    "a3.rows": ("a3", lambda a: {r: {"row": a["rows"][r]["row"], "step": a["rows"][r].get("step"),
                                     "reading": a["rows"][r]["reading"],
                                     "censored": a["rows"][r].get("censored", False)}
                                 for r in A3_ROWS + ("E7", "E11")}),
    "a3.lanes": ("a3", lambda a: {r: {"y": _lane(a, r)["y"], "step": _lane(a, r)["step"],
                                      "how": _lane(a, r)["how"]} for r in A3_ROWS}),
    "a3.E1_centroid": ("a3", lambda a: a["rows"]["E1"]["beside"]["centroid_step"]),
    "a3.E2_bottom": ("a3", lambda a: _steps(a)[a["rows"]["E2"]["series"].index(min(a["rows"]["E2"]["series"]))]),
    "a3.E8_peak": ("a3", lambda a: a["rows"]["E8_peak"]["step"]),
    "a3.E6b_full": ("a3", lambda a: a["rows"]["E6b_full"]["step"]),
    "a3.warmup_end": ("a3", lambda a: a["reading"]["warmup_end"]),
    "a3.share512": ("a3", lambda a: {r: _at(a, _lane(a, r)["y"], 512) for r in ("E1", "E2", "E3", "E4", "E10")}),
    "a3.n_pairs": ("a3", lambda a: len(a["reading"]["pairs"])),
    "a3.n_aligned": ("a3", lambda a: _verdicts(a, "aligned")),
    "a3.n_misaligned": ("a3", lambda a: _verdicts(a, "misaligned")),
    "a3.n_unread": ("a3", lambda a: _verdicts(a, "unread")),
    "a3.aligned_in_warmup": ("a3", lambda a: all("inside warmup (E10)" in p.get("notes", [])
                                                 for p in a["reading"]["pairs"] if p["verdict"] == "aligned")),
    "a3.ngram_blocks": ("a3", lambda a: a["rows"]["E6u"]["n_units"]),
    "a3.floor": ("a3", lambda a: a["constants"]["FLOOR"]),
    # the rows one by one (appendix D): each floored row's reference, its σ and their ratio, its gate
    "a3.x0": ("a3", lambda a: {r: a["rows"][r]["series"][0] for r in A3_FLOORED}),
    "a3.ref": ("a3", lambda a: {r: a["rows"][r]["ref"] for r in A3_FLOORED}),
    "a3.ref_step": ("a3", lambda a: {r: a["rows"][r]["ref_step"] for r in A3_FLOORED}),
    "a3.x_ref": ("a3", lambda a: {r: a["rows"][r]["series"][_steps(a).index(a["rows"][r]["ref_step"])]
                                  for r in A3_FLOORED}),
    "a3.sigma": ("a3", lambda a: {r: a["rows"][r]["sigma"] for r in A3_FLOORED}),
    "a3.ref_sigma": ("a3", lambda a: {r: a["rows"][r]["ref_over_sigma"] for r in A3_FLOORED}),
    "a3.n_units": ("a3", lambda a: {r: a["rows"][r]["n_units"] for r in A3_FLOORED}),
    "a3.own_floor": ("a3", lambda a: {r: a["gate"][r]["own_floor"] for r in A3_FLOORED}),
    "a3.null_no_change": ("a3", lambda a: {r: a["gate"][r]["null_no_change"] for r in A3_FLOORED}),
    "a3.low_power": ("a3", lambda a: sorted(r for r in A3_FLOORED if a["rows"][r]["low_power"])),
    "a3.low_power_9": ("a3", lambda a: sorted(r for r in A3_FLOORED if a["rows"][r]["low_power_frozen"])),
    "a3.x_last": ("a3", lambda a: {r: a["rows"][r]["series"][-1] for r in A3_FLOORED}),
    "a3.E8_peak_ref": ("a3", lambda a: a["rows"]["E8_peak"]["ref"]),
    "a3.E8_peak_step": ("a3", lambda a: a["rows"]["E8_peak"]["peak_step"]),     # a3.E8_peak is the date from it
    # S2 (figure 3; §6 is unit 4's)
    "s2.a": ("s2_readings", lambda r: _s2_cells(r, "a")),
    "s2.b": ("s2_readings", lambda r: _s2_cells(r, "b")),
    "s2.g3p": ("s2_gates", _g3p),
    # S2 in words (§6, appendix B)
    "s2.r1_answer": ("s2_readings", lambda r: {a: r["R1"][a]["answer"] for a in "ab"}),
    "s2.r1_lower": ("s2_readings", lambda r: {a: r["R1"][a]["counts"] for a in "ab"}),
    "s2.n_scored": ("s2_readings", lambda r: len(S2_SCORED)),
    "s2.r1a_higher": ("s2_readings", lambda r: [int(s) for s in S2_SCORED
                                                if r["R1"]["a"]["cells"][s]["raw"] == "higher"]),
    "s2.r1b_raw": ("s2_readings", lambda r: sorted({r["R1"]["b"]["cells"][s]["raw"] for s in S2_SCORED})),
    "s2.r2b_G": ("s2_readings", lambda r: _span(r["R2"]["b"]["cells"][s]["value"] for s in S2_R2)),
    "s2.r2b_raw": ("s2_readings", lambda r: sorted({r["R2"]["b"]["cells"][s]["raw"] for s in S2_R2})),
    "s2.n_r2": ("s2_readings", lambda r: len(S2_R2)),
    "s2.b_edit": ("s2_readings", lambda r: _span(r["beside"][s]["sizes"]["b"]["edit"]["median"]
                                                 for s in S2_R2)),
    "s2.g3p_span": ("s2_gates", lambda g: _span(g["G3p"]["cells"][s]["value"] for s in S2_SCORED)),
    "s2.g3p_raw": ("s2_gates", lambda g: {s: g["G3p"]["cells"][s]["raw"] for s in S2_SCORED}),
    "s2.g3p_v": ("s2_gates", lambda g: {s: g["G3p"]["cells"][s]["value"] for s in S2_SCORED}),
    "s2.g3p_ctl": ("s2_gates", lambda g: {s: [g["G3p"]["cells"][s]["ctl"]["min"], g["G3p"]["cells"][s]["ctl"]["max"]]
                                          for s in S2_SCORED}),
    "s2.g1_labelled": ("s2_gates", lambda g: sum(g["G1"]["labelled"].values())),
    "s2.g2_lost": ("s2_gates", lambda g: g["G2"]["lost"]),
    "s2.g2_G": ("s2_gates", lambda g: _span(g["G2"]["cells"][s]["value"] for s in S2_R2)),
    "s2.g3_full": ("s2_gates", lambda g: _span(g["G3"]["cells"][f"1.0@{s}"]["value"] for s in S2_SCORED[:-1])),
    "s2.g3_counts": ("s2_gates", lambda g: g["G3"]["counts_at_1"]),
    # the anisotropy control on seed 0 (§4; unit 3)
    "c3.label": ("c3", lambda c: c["verdict"]["label"]),
    "c3.plateau_c": ("c3", lambda c: c["verdict"]["plateau_centred"]),
    "c3.plateau_u": ("c3", lambda c: c["verdict"]["plateau_uncentred"]),
    "c3.step": ("c3", lambda c: c["verdict"]["step"]),
    "c3.early_max": ("c3", lambda c: max(c["verdict"]["early_centred"].values())),
    "c3.matched_ratio": ("c3", _c3_matched),
    "c3.e1_dev": ("c3", lambda c: c["e1_max_dev_a5"]),
    # the centred count on the seeds (§4; unit 3s)
    "c3s.K1": ("c3s", lambda c: c["tally"]["K1"]),
    "c3s.K2": ("c3s", lambda c: c["tally"]["K2"]),
    "c3s.n": ("c3s", lambda c: c["tally"]["n"]),
    "c3s.events": ("c3s", lambda c: [c["tally"]["event1"], c["tally"]["event2"]]),
    "c3s.tau": ("c3s", lambda c: c["tau_arms"]),
    "c3s.s0_dates": ("c3s", lambda c: sorted({a["centred_step"] for a in c["seed0_development"]["arms"].values()})),
    "c3s.s0_Vc": ("c3s", lambda c: _span(a["V_c_at_break"] for a in c["seed0_development"]["arms"].values())),
    "c3s.s0_Vu": ("c3s", lambda c: c["seed0_development"]["V_u_at_break"]),
    "c3s.s0_early": ("c3s", lambda c: max(v for a in c["seed0_development"]["arms"].values()
                                          for v in a["early_centred"].values())),
    "c3s.s0_cfrac": ("c3s", lambda c: _span(a["V_c_at_break"] / a["plateau_centred"]
                                            for a in c["seed0_development"]["arms"].values())),
    "c3s.s0_ufrac": ("c3s", lambda c: c["seed0_development"]["V_u_at_break"]
                     / c["seed0_development"]["plateau_uncentred"]),
    "c3s.s0_lane": ("c3s", lambda c: {"y": [v / c["seed0_development"]["arms"]["0.0001"]["plateau_centred"]
                                            for v in c["beside"]["0"]["V_c"]["0.0001"]],
                                      "step": c["seed0_development"]["arms"]["0.0001"]["centred_step"]}),
    "c3s.cfrac512": ("c3s", lambda c: _span(_cfrac(c, 512))),
    "c3s.cfrac512_null": ("c3s", lambda c: _span(_cfrac(c, 512, c["tau_arms"][0]))),
    "c3s.cfrac256": ("c3s", lambda c: _span(_cfrac(c, 256))),
    "c3s.off": ("c3s", lambda c: [{"seed": int(s), "tau": float(t), "step": a["centred_step"]}
                                  for s, t, a in _c3s_arms(c) if a["centred_step"] != 1000]),
    "c3s.miss": ("c3s", lambda c: [int(s) for s in SEEDS if not c["per_seed"][s]["event1"]]),
    "c3s.n_cells": ("c3s", lambda c: sum(1 for _ in _c3s_arms(c))),
    # the LR-dose arm (§7; unit 3b)
    "c3b.u": ("c3b", lambda c: {z: c["per_size"][z]["uncentred"]["step"] for z in ("70m", "160m")}),
    "c3b.c": ("c3b", lambda c: {z: c["per_size"][z]["centred"]["dates"] for z in ("70m", "160m")}),
    "c3b.plateau_u": ("c3b", lambda c: {z: c["per_size"][z]["uncentred"]["plateau"] for z in ("70m", "160m")}),
    "c3b.label": ("c3b", lambda c: c["joint"]["label"]),
    "c3b.survivors": ("c3b", lambda c: c["joint"]["survivors"]),
    "c3b.pred": ("c3b", lambda c: {z: c["beside"][z]["predicted"] for z in ("70m", "160m")}),
    "c3b.band_u": ("c3b", lambda c: {k: _span(v) for k, v in c["beside"]["160m"]["predicted"]["uncentred"].items()}),
    "c3b.band_c": ("c3b", lambda c: {k: _span(v) for k, v in c["beside"]["160m"]["predicted"]["centred"].items()}),
    "c3b.band_c70": ("c3b", lambda c: {k: _span(v) for k, v in c["beside"]["70m"]["predicted"]["centred"].items()}),
    "c3b.ref": ("c3b", lambda c: c["ref"]),
    "c3b.V": ("c3b", lambda c: {z: {"u": c["beside"][z]["V_u"], "c": c["beside"][z]["V_c"]["0.0001"],
                                    "pu": c["per_size"][z]["uncentred"]["plateau"],
                                    "pc": c["per_size"][z]["centred"]["arms"]["0.0001"]["plateau"]}
                                for z in ("70m", "160m")}),
    # the warmup arm (§7; unit 3c)
    "c3c.n": ("c3c", lambda c: len(C3C_SEEDS)),
    "c3c.grid": ("c3c", lambda c: c["grid"]),
    "c3c.breaks": ("c3c", lambda c: [c["per_seed"][s]["uncentred"]["step"] for s in C3C_SEEDS]),
    "c3c.plateaus": ("c3c", lambda c: [c["per_seed"][s]["uncentred"]["plateau"] for s in C3C_SEEDS]),
    # figure 4's right panel (unit 5b, R8): each centred arm's V_c over its own plateau, median over seeds
    "c3c.Vc_med": ("c3c", lambda c: {a: [median(c["beside"][s]["V_c"][a][i] / c["per_seed"][s]["centred"]["arms"][a]["plateau"]
                                                for s in C3C_SEEDS) for i in range(len(c["grid"]))]
                                     for a in c["per_seed"][C3C_SEEDS[0]]["centred"]["arms"]}),
    "c3c.alt": ("c3c", lambda c: [c["per_seed"][s]["uncentred"]["beside"]["half_rise_on_1000_4000"]["step"]
                                  for s in C3C_SEEDS]),
    "c3c.label": ("c3c", lambda c: c["joint"]["label"]),
    "c3c.survivors": ("c3c", lambda c: c["joint"]["survivors"]),
    "c3c.u_consistent": ("c3c", lambda c: sorted({x for s in C3C_SEEDS for x in c["per_seed"][s]["uncentred"]["consistent"]})),
    "c3c.c_span": ("c3c", lambda c: _span(d for s in C3C_SEEDS for d in c["per_seed"][s]["centred"]["dates"])),
    "c3c.c_agree": ("c3c", lambda c: sum(c["per_seed"][s]["centred"]["agree"] for s in C3C_SEEDS)),
    "c3c.fixed": ("c3c", lambda c: _span(_c3c_dates(c, C3C_FIXED))),
    "c3c.derived": ("c3c", lambda c: _span(_c3c_dates(c, [a for a in c["per_seed"]["alias"]["centred"]["arms"]
                                                          if a not in C3C_FIXED]))),
    "c3c.null_only": ("c3c", lambda c: sum(_c3c_step_arms(c, s) == [c["tau_arms"][0]] for s in C3C_SEEDS)),
    "c3c.pred_c": ("c3c", lambda c: {k: _span(v) for k, v in c["predicted"]["centred"].items()}),
    "c3c.pred": ("c3c", lambda c: {k: _span(v) for k, v in c["predicted"]["uncentred"].items()}),
    "c3c.V100": ("c3c", lambda c: _c3c_at(c, 100)),
    "c3c.V350": ("c3c", lambda c: _c3c_at(c, 350)),
    "c3c.early_max": ("c3c", lambda c: max(max(v["uncentred"].values()) for v in c["early_first"].values())),
    "c3c.Vu": ("c3c", lambda c: {s: c["beside"][s]["V_u"] for s in C3C_SEEDS}),
    "gpt2.lr_peak": ("gpt2_lr", lambda g: max(lr for _, lr in _lr(g)["alias"])),
    "gpt2.lr_frac": ("gpt2_lr", lambda g: [[t, lr / max(x for _, x in _lr(g)["alias"])] for t, lr in _lr(g)["alias"]]),
    "gpt2.warmup_end": ("gpt2_lr", lambda g: max(next(t for t, lr in v if lr >= 0.999 * max(x for _, x in v))
                                                 for v in _lr(g).values())),
    "gpt2.lr_half": ("gpt2_lr", lambda g: max(next(t for t, lr in v if lr >= max(x for _, x in v) / 2)
                                              for v in _lr(g).values())),
    # S1, the shared subspaces (appendix A)
    "s1.leave_ov": ("s1_r1", _s1_leaves),
    "s1.leave_qk": ("s1_qk", _s1_leaves),
    "s1.rho_end_ov": ("s1_r1", lambda r: _span(_s1_rho(r, "143000").values())),
    "s1.rho_end_qk": ("s1_qk", lambda r: _span(_s1_rho(r, "143000").values())),
    "s1.rho_null_ov": ("s1_r1", lambda r: max(abs(v - 1) for s in ("0", "128") for v in _s1_rho(r, s).values())),
    "s1.rho_null_qk": ("s1_qk", lambda r: max(abs(v - 1) for s in ("0", "128") for v in _s1_rho(r, s).values())),
    "s1.rho_write": ("s1_r1", lambda r: {s: r["cells"][f"{s}|ov_write"]["rho"] for s in S1_STEPS}),
    "s1.rho_query": ("s1_qk", lambda r: {s: r["cells"][f"{s}|qk_query"]["rho"] for s in S1_STEPS}),
    "s1.rho_ov": ("s1_r1", lambda r: {s: _s1_rho(r, s) for s in S1_STEPS}),
    "s1.rho_qk": ("s1_qk", lambda r: {s: _s1_rho(r, s) for s in S1_STEPS}),
    # the gates (appendix B)
    "a3.gate_rows": ("a3", lambda a: sorted(r for r, g in a["gate"].items() if g.get("null_pass"))),
    "a3.gate_null_min": ("a3", lambda a: min(g["null_no_change"] for g in a["gate"].values()
                                             if g.get("null_no_change") is not None)),
    "a3.gate_effect_pass": ("a3", lambda a: all(e["pass"] for g in a["gate"].values() for e in g.get("effect", []))),
    "a3.n_gate": ("a3", lambda a: a["constants"]["N_GATE"]),
    "a5g.planted_ok": ("a5_seed0", lambda g: [r["planted"] for r in g["planted_null"]["table"]
                                              if r["reads"] == r["planted"]]),
    "a5g.planted_off": ("a5_seed0", lambda g: [[r["planted"], r["reads"]] for r in g["planted_null"]["table"]
                                               if r["reads"] != r["planted"]]),
    "a5g.inside_iff": ("a5_seed0", lambda g: g["planted_null"]["inside_iff_window"]),
    "a5g.null_n": ("a5_seed0", lambda g: g["planted_null"]["n"]),
    "a5g.null_maxz": ("a5_seed0", lambda g: g["planted_null"]["max_z"]),
    "a5g.effect_step": ("a5_seed0", lambda g: g["planted_effect"]["reading"]["step"]),
    "a5g.energy_tol": ("a5_seed0", lambda g: g["known_answer"]["energy_tol"]),
    "a5g.pass": ("a5_seed0", lambda g: g["pass"]),
    # figures 6–10 (C2p unit 1): the series each draws
    "f7.series": ("c3s", lambda c: {s: {"u": b["V_u"], "c": b["V_c"]["0.0001"]} for s, b in c["beside"].items()}),
    "f7.plateaus": ("c3s", lambda c: {s: [d["plateau_uncentred"], d["arms"]["0.0001"]["plateau_centred"]]
                                      for s, d in dict(c["per_seed"], **{"0": c["seed0_development"]}).items()}),
    "f8.mean_depth": ("c5mean", lambda r: {st: r["seeds_data"]["0"]["profile"][st] for st in ("512", "1000")}),
    "f8.same_dir": ("c5b", lambda r: {s: v["same_direction_share"] for s, v in r["R6"]["by_step"].items()}),
    "f9.ratio": ("c5u1", lambda r: {s: [d["S_max_ratio_by_step"][str(t)] for t in GRID] for s, d in _c5seeds(r).items()}),
    "f9.r_min": ("c5set0", lambda r: r["r_min"]),
    "f9.window_max": ("c5u1", lambda r: max(d["S_max_ratio_by_step"][t] for d in _c5seeds(r).values()
                                            for t in C5B_EARLY)),
    "f9.r0b": ("c5u1", lambda r: _span(d["R0b_step"] for d in _c5seeds(r).values())),
    "f10.level": ("c5u2", lambda r: {s: [d["Q3"]["level"][str(t)]["k_half_median"] for t in GRID]
                                     for s, d in _c5seeds(r).items()}),
    "f10.rotated": ("c5u2", lambda r: {s: [d["Q3"]["level"][str(t)]["rotated_k_half_median"] for t in GRID]
                                       for s, d in _c5seeds(r).items()}),
    "f10.break_model": ("c5u2", lambda r: _span(d["Q3"]["level"][t]["k_half_median"] for t in ("512", "1000")
                                                for d in _c5seeds(r).values())),
    "f10.break_rot": ("c5u2", lambda r: _span(d["Q3"]["level"][t]["rotated_k_half_median"] for t in ("512", "1000")
                                              for d in _c5seeds(r).values())),
    "f10.at4000": ("c5u2", lambda r: _span(d["Q3"]["level"]["4000"]["k_half_median"] for d in _c5seeds(r).values())),
    # §4.1's M2 paragraph (C2p unit 2; C5 units 1 and 2, the nine seeds scored, seed 0 the development set)
    "m2.set_size": ("c5u1", lambda r: _span(len(d["S"]) for d in _c5seeds(r).values())),
    "m2.p1_kept": ("c5u1", lambda r: r["tally_P1"]["K_kept"]),
    "m2.p2_kept": ("c5u1", lambda r: r["tally_P2"]["K_kept"]),
    "m2.n": ("c5u1", lambda r: r["tally_P1"]["n"]),
    "m2.r0p_above_half": ("c5u1", lambda r: sum(round(c["n"] * c["frac_above_half"]) for d in _c5seeds(r).values()
                                                for c in d["R0prime"]["S"].values() if c["n"])),
    "m2.r0p_n": ("c5u1", lambda r: sum(c["n"] for d in _c5seeds(r).values() for c in d["R0prime"]["S"].values())),
    "m2.q2_not": ("c5u2", lambda r: r["tally_Q2"]["not_aligned"]),
    "m2.q2_of": ("c5u2", lambda r: r["tally_Q2"]["of"]),
    "m2.recurring": ("c5u2", lambda r: sum(len(d["Q3"]["recurring"]) for d in _c5seeds(r).values())),
    "m2.level_2000": ("c5u2", lambda r: _span(d["Q3"]["level"]["2000"]["k_half_median"] for d in _c5seeds(r).values())),
    "m2.level_16000": ("c5u2", lambda r: _span(d["Q3"]["level"]["16000"]["k_half_median"] for d in _c5seeds(r).values())),
    "m2.n_plant": ("c5mean_src", lambda s: int(constant(s, "N_PLANT"))),
    "m2.n_rot": ("c5mean_src", lambda s: int(constant(s, "N_ROT"))),
    "m2.few": ("c5mean_src", lambda s: int(constant(s, "FEW"))),
    # Figure 12: the ridges (seed 0, mean over the prompts) and the identity-weight flow from step 0's embeddings
    "ridge.e1": ("ridge", lambda r: [_pmean(r["ridges"]["e1"][str(s)].values()) for s in r["steps"]]),
    "ridge.drops": ("ridge", lambda r: r["ridges"]["drops"]),
    "ridge.mean_drops": ("ridge", lambda r: r["ridges"]["mean_drops"]),
    "ridge.V": ("ridge", lambda r: r["ridges"]["V"]),
    "ridge.n_prompts": ("ridge", lambda r: len(r["prompts"])),
    "ridge.ident_full": ("ridge", lambda r: _pmean(p["full"] for p in r["identity"]["prompts"].values())),
    "ridge.ident_causal": ("ridge", lambda r: _pmean(p["causal"] for p in r["identity"]["prompts"].values())),
    "ridge.ident_T": ("ridge", lambda r: r["identity"]["T"]),
    "ridge.ident_beta": ("ridge", lambda r: r["identity"]["beta"]),
    "ridge.ident_full_min": ("ridge", lambda r: min(p["full_min_fine_diff"] for p in r["identity"]["prompts"].values())),
    "ridge.ident_causal_min": ("ridge", lambda r: min(p["causal_min_fine_diff"] for p in r["identity"]["prompts"].values())),
    # figure 13: four quantities by depth and step, after the check that the runs are A5's
    "lxs.code": ("lxs", lambda r: r["code"]),
    "lxs.steps": ("lxs", lambda r: r["steps"]),
    "lxs.a5_pass": ("lxs", lambda r: r["a5_check"]["pass"]),
    "lxs.a5_rel": ("lxs", lambda r: r["a5_check"]["energy_max_rel_diff"]),
    "lxs.a5_tol": ("lxs", lambda r: r["a5_check"]["energy_tol"]),
    "lxs.a5_V": ("lxs", lambda r: r["a5_check"]["V"]),
    "lxs.e5_rel": ("lxs", lambda r: r["e5_check"]["max_rel_diff"]),
    "lxs.eff_rank": ("lxs", lambda r: [r["eff_rank"][str(s)] for s in r["steps"]]),
    "lxs.mass": ("lxs", lambda r: [r["mass_near_1"][str(s)] for s in r["steps"]]),
    "lxs.de": ("lxs", lambda r: [r["energy_change"][str(s)] for s in r["steps"]]),
    "lxs.schur": ("lxs", lambda r: [r["log10_schur"][str(s)] for s in r["steps"]]),
    "lxs.schur_sc": ("lxs", lambda r: [r["schur_size_corrected"][str(s)] for s in r["steps"]]),
    "lxs.frac_rep": ("lxs", lambda r: [r["frac_repulsive"][str(s)] for s in r["steps"]]),
    "lxs.e2_block": ("lxs", lambda r: [r["e2_block_median"][str(s)] for s in r["steps"]]),
    # C6 U1b (§1, §7): the centred count alone on pythia-70m-warmup01, V not read
    "c6.label": ("c6u1b", lambda r: r["joint"]["label"]),
    "c6.v_read": ("c6u1b", lambda r: r["uncentred_read"]),
    "c6.arms": ("c6u1b", lambda r: sorted(float(a) for a, g in r["arms_gated"].items() if g)),
    "c6.dates": ("c6u1b", lambda r: r["counts"]["c"]["cumulative"]["dates"]),
    "c6.ref": ("c6u1b", lambda r: _span(x for a, g in r["arms_gated"].items() if g for x in r["ref70"]["c"][a])),
    "c6.band": ("c6u1b", lambda r: {s: _span(x for b in r["counts"]["c"][s]["band"].values() for x in b)
                                    for s in ("step", "cumulative", "instantaneous")}),
    "c6.status": ("c6u1b", lambda r: {s: r["counts"]["c"][s]["status"] for s in ("step", "cumulative", "instantaneous")}),
    "c6.at_date": ("c6u1b", lambda r: _span(r["beside"]["V_c"][a][GRID.index(r["counts"]["c"]["cumulative"]["dates"][0])]
                                            for a, g in r["arms_gated"].items() if g)),
    # the run's centred count before its date, and seed 0's at 1000 on the same arms (3b's record;
    # seed 0 shares the run's init and first batch): /challenge-pr on #299, findings 2 and 4
    "c6.run_at": ("c6u1b", lambda r: {str(s): _span(r["beside"]["V_c"][a][GRID.index(s)]
                                                    for a, g in r["arms_gated"].items() if g) for s in (512, 1000)}),
    "c6.s0_at1000": ("c3b", lambda c: _span(c["beside"]["70m"]["V_c"][a][GRID.index(1000)]
                                            for a in ("9.61e-05", "0.0001", "0.0003"))),
    # The factor by which the run's crossing can lie later than a reference crossing the grid allows:
    # against seed 0's (dated 1000, a claim checks 3b's) and against the ten seeds' (`ref70`).
    "c6.shift_s0": ("c6u1b", lambda r: _shift(r, 1000, 1000)),
    "c6.shift_ten": ("c6u1b", lambda r: _shift(r, *_span(x for a, g in r["arms_gated"].items() if g
                                                          for x in r["ref70"]["c"][a]))),
    "c6.cal_alone": ("c6cal", lambda c: {v: d["summary"]["cumulative"]["truth_alone"]
                                         for v, d in c["centred_only_3arms"].items()}),
    "c6.cal_other": ("c6cal", lambda c: {v: sum(1 for k, row in d["rows"].items() if not k.endswith("|cumulative")
                                                and row["joint"]["label"] == "consistent with cumulative")
                                         for v, d in c["centred_only_3arms"].items()}),
    "c6.cal_n": ("c6cal", lambda c: sum(1 for k in c["centred_only_3arms"]["literal"]["rows"] if k.endswith("|cumulative"))),
    "c6.cal_m": ("c6cal", lambda c: sum(1 for k in c["centred_only_3arms"]["literal"]["rows"] if not k.endswith("|cumulative"))),
    "c6.cal_both": ("c6cal", lambda c: sum(1 for k, row in c["centred_only_3arms"]["literal"]["rows"].items()
                                           if k.endswith("|cumulative")
                                           and row["joint"]["label"] == "consistent with cumulative and instantaneous")),
    # C4 close-out: §7's "Pythia 70m with the warmup removed". `c4read` is the registered reading (P-SCH1);
    # every `c4close` key is post hoc description.
    "c4.label": ("c4read", lambda r: r["R2_centred"]["label"]),
    "c4.label_v": ("c4read", lambda r: r["R3_V"]["label"]),
    "c4.arms": ("c4read", lambda r: len(r["R2_centred"]["arms"])),
    "c4.r1": ("c4read", lambda r: all(v["pass"] for v in r["r1"].values()) and not r["r1_refused"]),
    "c4.c_f": ("c4read", lambda r: sorted({r["per_key"][a]["t_f"] for a in r["R2_centred"]["arms"]})),
    "c4.c_a0": ("c4read", lambda r: sorted({r["per_key"][a]["t_a0"] for a in r["R2_centred"]["arms"]})),
    "c4.c_band": ("c4read", lambda r: {h: _span(x for a in r["R2_centred"]["arms"] for x in r["per_key"][a]["bands"][h])
                                       for h in ("step", "cumulative")}),
    "c4.v_f": ("c4read", lambda r: r["R3_V"]["t_f"]),
    "c4.v_a0": ("c4read", lambda r: r["R3_V"]["t_a0"]),
    "c4.v_band": ("c4read", lambda r: r["R3_V"]["bands"]),
    "c4.v_a0_256": ("c4read", lambda r: r["beside"]["A0"]["u"][_C4GRID.index(256)]),
    "c4.v_a0_half": ("c4read", lambda r: r["dates"]["A0"]["u"]["plateau"] / 2),
    "c4.plateau": ("c4read", lambda r: {arm: _span(r["dates"][arm][a]["plateau"] for a in r["R2_centred"]["arms"])
                                        for arm in ("A0", "F")}),
    "c4.f_early": ("c4read", lambda r: _span(r["beside"]["F"][a][_C4GRID.index(s)] for a in r["R2_centred"]["arms"]
                                             for s in (64, 80, 96, 128, 160, 192, 256))),
    "c4.a0_max": ("c4read", lambda r: max(x for a in r["R2_centred"]["arms"] for x in r["beside"]["A0"][a])),
    "c4.n_trans": ("c4close", lambda c: (len(c["transitions"]["F"]["u"][0]) - 1) * 7),
    "c4.set": ("c4close", lambda c: {arm: [list(t) for t in sorted({tuple(c["settled"][arm][a]["set"]) for a in _c4_arms(c)})]
                                     for arm in ("A0", "F")}),
    "c4.settled": ("c4close", lambda c: {arm: _span(c["settled"][arm][a]["step"] for a in _c4_arms(c))
                                         for arm in ("A0", "F")}),
    "c4.ind": ("c4close", lambda c: {arm: c["induction"][arm]["half_rise"] for arm in ("A0", "F")}),
    "c4.ind_loss": ("c4close", lambda c: next(e["loss"] for e in c["events"] if e["event"] == "induction half-rise")),
    "c4.heads": ("c4close", lambda c: {arm: [f"L{h['layer']}H{h['head']}" for h in c["induction"][arm]["heads_at_bar_4000"]]
                                       for arm in ("A0", "F", "released")}),
    "c4.rho": ("c4close", lambda c: _span(c["margin"][a]["rho"] for a in _c4_arms(c))),
    "c4.rho_star": ("c4close", lambda c: {h: _span(c["margin"][a][h] for a in _c4_arms(c)) for h in ("step", "cumulative")}),
    "c4.loss": ("c4close", lambda c: c["loss_4000"]),
    "c4.n_grid": ("c4close", lambda c: len(c["grid"])),
    "c4.grid_ok": ("c4close", lambda c: tuple(c["grid"]) == _C4GRID),
    "c4.head_bar": ("c4close", lambda c: c["head_bar"]),
    "c4.n_heads": ("c4close", lambda c: sorted({len(c["induction"][arm]["heads_at_bar_4000"]) for arm in ("A0", "F", "released")})),
    # C4′ U2, (b) (tier 1; rule fixed before output, `design-C4p.md` "(b) as U2 runs it")
    "c4p.reading": ("c4pread", lambda r: r["reading"]),
    "c4p.n_steps": ("c4pread", lambda r: len(r["F"]["steps"])),
    "c4p.n_on": ("c4pread", lambda r: sum(bool(x) for x in r["F"]["on"])),
    "c4p.ratio": ("c4pread", lambda r: _span(x / r["F"]["delta"][i] for x, i in zip(r["F"]["r"], r["F"]["match_idx"]))),
    "c4p.nearest": ("c4pread", lambda r: sorted(s for _, s in sorted(
        (x / r["F"]["delta"][i], s) for s, x, i in zip(r["F"]["steps"], r["F"]["r"], r["F"]["match_idx"]))[:4])),
    "c4p.r_at": ("c4pread", lambda r: {str(s): x for s, x in zip(r["F"]["steps"], r["F"]["r"]) if s in _C4PGRID}),
    "c4p.gate": ("c4pgate", lambda g: {w: {"readable": g["gate"][w]["readable"], "null": g["gate"][w]["null_reading"],
                                           "seeds": [g["gate"][w]["seeds_another"], g["gate"][w]["seeds_of"]]}
                                       for w in ("early", "late")}),
    "c4p.r_early": ("c4pread", lambda r: _span(x for s, x in zip(r["F"]["steps"], r["F"]["r"]) if s <= 256)),
    "c4p.nearest_ratio": ("c4pread", lambda r: (lambda xs: [xs[0], xs[3]])(       # the 4 smallest r / δ, first and last
        sorted(x / r["F"]["delta"][i] for x, i in zip(r["F"]["r"], r["F"]["match_idx"])))),
    "c4p.null_at": ("c4pgate", lambda g: {str(s): x for s, x in zip(g["null"]["steps"], g["null"]["r"])}),
    "c4p.null_early_max": ("c4pgate", lambda g: max(x for s, x in zip(g["null"]["steps"], g["null"]["r"]) if s <= 128)),
    "c4p.null_on": ("c4pgate", lambda g: {w: v["n_on"] for w, v in g["null"]["windows"].items()}),
    "c4p.null_n": ("c4pgate", lambda g: {w: v["n"] for w, v in g["null"]["windows"].items()}),
    # the largest of the nine seeds' K(released_t, seed_t) at each of Pythia's steps 2-4000
    "c4p.seed_max": ("c4pgate", lambda g: {s: max(v[s] for v in g["beside"]["K_released_seed_same_step"].values())
                                           for s in next(iter(g["beside"]["K_released_seed_same_step"].values()))}),
    # C4′ (c) (§7; the close-out, 2026-11-22): the replicate pair's five registered scores and M1–M4
    "c4pc.holds": ("c4pcscore", lambda s: {e: v["holds"] for e, v in s["scores"].items()}),
    "c4pc.n_hold": ("c4pcscore", lambda s: sum(v["holds"] is True for v in s["scores"].values())),
    "c4pc.n_entries": ("c4pcscore", lambda s: len(s["scores"])),
    "c4pc.scored": ("c4pcscore", lambda s: all(v["scored"] and v["gate_pass"] for v in s["scores"].values())),
    "c4pc.arms": ("c4pcscore", lambda s: s["arms"]),
    "c4pc.l7": ("c4pcscore", lambda s: {"F_transient": [v["F_transient"] for v in s["cells"]["L7"]["per_arm"].values()],
                                        "A0_transient": [v["A0_transient"] for v in s["cells"]["L7"]["per_arm"].values()],
                                        "ends": [list(t) for t in sorted({tuple(v[e]) for v in s["cells"]["L7"]["per_arm"].values()
                                                                          for e in ("F_end", "A0_end")})]}),
    "c4pc.l8": ("c4pcscore", lambda s: {t: [min(v["F"]), min(v["A0"])] for t, v in s["cells"]["L8"]["per_step"].items()}),
    "c4pc.ind": ("c4pcscore", lambda s: {"F": s["cells"]["L9"]["t_F"], "A0": s["cells"]["L9"]["t_A0"]}),
    "c4pc.top_layer": ("c4pcscore", lambda s: {"F": s["cells"]["L9h"]["F_top"][0], "A0": s["cells"]["L9h"]["A0_top"][0]}),
    "c4pc.l10a": ("c4pcscore", lambda s: {k: s["L10_Fp_vs_A0p"]["windows"]["early"][k] for k in ("reading", "n_on", "n")}),
    "c4pc.l10b": ("c4pcscore", lambda s: {"n_beyond": s["L10b"]["as_read"]["n_beyond"], "n": s["L10b"]["as_read"]["n"],
                                          "gate": s["L10b"]["gate"]["pass"]}),
    "c4pc.l10b_ratio": ("c4pcscore", lambda s: {str(t): f / a for t, f, a in zip(s["L10b"]["steps"], s["L10b"]["r_F"],
                                                                                   s["L10b"]["r_A0p"])}),
    "c4pc.l10b_late_max": ("c4pcscore", lambda s: max(f / a for t, f, a in zip(s["L10b"]["steps"], s["L10b"]["r_F"],
                                                                               s["L10b"]["r_A0p"]) if t >= 1500)),
    "c4pc.v_a0p": ("c4pcmeas", lambda m: m["M1"]["u"]["t_A0p"]),
    "c4pc.cen_a0p": ("c4pcmeas", lambda m: sorted({m["M1"][k]["t_A0p"] for k in m["gate3500"]["arms_gated"]
                                                   if m["gate3500"]["arms_gated"][k]})),
    "c4pc.q": ("c4pcmeas", lambda m: {k: v["q"] for k, v in m["M1"].items()}),
    "c4pc.labels": ("c4pcmeas", lambda m: {f"{n}_{r}": (m[n][r]["label"] if m[n][r] else None)
                                           for n in ("M2", "M3") for r in ("R2_centred", "R3_V")}),
    "c4pc.m3_v": ("c4pcmeas", lambda m: {"F": m["M3"]["per_key"]["u"]["t_f"], "A0": m["M3"]["per_key"]["u"]["t_a0"]}),
    "c4pc.m3_v_band": ("c4pcmeas", lambda m: m["M3"]["per_key"]["u"]["bands"]["cumulative"]),
    "c4pc.m3_cen_f": ("c4pcmeas", lambda m: sorted({m["M3"]["per_key"][k]["t_f"] for k in m["M3"]["R2_centred"]["arms"]})),
    # C9 U1: M, the share of V's drops at which the mean's term is more than half the drop,
    # pooled over each model's runs and checkpoints, and its label against M₄₁₀ − 0.1 (D1 (a))
    "c9u1.M": ("c9u1", lambda u: {s: u["models"][m]["M"] for s, m in C9_MODELS.items()}),
    "c9u1.label": ("c9u1", lambda u: {s: u["models"][m]["label"] for s, m in C9_MODELS.items()}),
    "c9u1.bar": ("c9u1", lambda u: u["bar"]),
    "c9u1.M_others": ("c9u1", lambda u: _span(v["M"] for m, v in u["models"].items() if m != "pythia-410m")),
    # every model whose E₁ count was read (warmup01's failed its gate, C6 U1b; /challenge-pr on #385, finding 1)
    "c9u1.M_read": ("c9u1", lambda u: _span(v["M"] for m, v in u["models"].items() if m != "pythia-70m-warmup01")),
    "c9u1.M_break_rest_all1": ("c9u1", lambda u: all(v["M"] == 1.0 for m, x in u["models"].items() if m != "gpt2-small"
                                                     for v in x["beside"]["at_break"].values() if v and v.get("drops"))),
    "c9u1.n_break_runs": ("c9u1", lambda u: sum(1 for x in u["models"].values()
                                               for v in x["beside"]["at_break"].values() if v and v.get("drops"))),
    "c9u1.M_p70_runs": ("c9u1", lambda u: _span(v["M"] for v in u["models"]["pythia-70m"]["beside"]["per_run"].values())),
    "c9u1.M_break_gpt2": ("c9u1", lambda u: _span(u["models"]["gpt2-small"]["beside"]["at_break"][s]["M"] for s in C9_GPT2)),
    "c9u1.mfall_break_all": ("c9u1", lambda u: all(v["m_fall_at_drops"] == 1.0 for m in u["models"].values()
                                                  for v in m["beside"]["at_break"].values() if v and v.get("drops"))),
    # C9 U3: the ten 160m seeds (D5 (a), tier 1)
    "c9u3.n": ("c9u3", lambda r: len(r["per_seed"])),
    "c9u3.e1_256": ("c9u3", lambda r: sum(v["E1"] == 256 for v in r["per_seed"].values())),
    "c9u3.e1c_1000": ("c9u3", lambda r: sum(v["E1c"] == [1000] for v in r["per_seed"].values())),
    "c9u3.e1c_split": ("c9u3", lambda r: sum(v["E1c"] == [512, 1000] for v in r["per_seed"].values())),
    "c9u3.M": ("c9u3", lambda r: r["u1"]["M"]),
    "c9u3.label": ("c9u3", lambda r: r["u1"]["label"]),
    "c9u3.tally_410m": ("c9u3", lambda r: r["beside"]["tally_410m_E1"]),
    # 3b's schedule sets: E₁'s consistent with all three on every seed; the centred date excludes
    # the instantaneous rate on this many seeds
    "c9u3.e1_all3": ("c9u3", lambda r: sum(len(v["reading"]["uncentred"]["consistent"]) == 3 for v in r["per_seed"].values())),
    "c9u3.cen_no_inst": ("c9u3", lambda r: sum("instantaneous" not in v["reading"]["centred"]["consistent"]
                                               for v in r["per_seed"].values())),
    # V_c(512) over its plateau, on the arms dated 512 and on the arms of those seeds dated 1000
    "c9u3.at512_read512": ("c9u3", lambda r: _span(_c9_at512(r, 512))),
    "c9u3.at512_read1000_max": ("c9u3", lambda r: max(_c9_at512(r, 1000, split_only=True))),
    # C9 U2b: the pairs read off 410m (A3's eleven, D4 (a) snapped onto Pythia's grid)
    "c9u2b.n_read": ("c9u2b", lambda r: sum(p["verdict"] != "unread" for v in r["runs"].values() for p in v["pairs"])),
    "c9u2b.a0_e1e3": ("c9u2b", lambda r: _c9_pair(r, "A0", ["E1", "E3"])),
    "c9u2b.gpt2_rows_refused": ("c9u2b", lambda r: all(v["reading"] == "refused" for s in C9_GPT2
                                                       for k, v in r["runs"][s]["rows"].items() if k in ("E2", "E3", "E4", "E5", "E7", "E8"))),
    # from each gate record's own row list, not a hand-picked one (/challenge-pr on #385, finding 3)
    **{f"c9g.{s}": (f"c9g_{s}", lambda g: {"rows": sorted(g["rows"]),
                                          "snapped_fails": [r for r, v in g["rows"].items()
                                                            if not all(e["pass"] for e in v["snapped"]["effect"])],
                                          "any_pass": any(v["pass"] for v in g["rows"].values())})
       for s in ("alias", "battlestar", "caprica", "darkmatter", "expanse")},
    # C8′ (`draft-C8-paper.md`): every span is over the gated τ (the three tolerances), per item
    # (j): BKX, matched to BKL's step on the ratio scale, is this % below BKL's absolute step (§3.93's
    # band around BKL's step); the label flips between BKX and BKM, this % apart (/challenge-pr on #431)
    "c8pj.bkx_below_bkl_pct": ("c8pj", lambda r: 100 * (1 - r["H-size_X"]["beside"]["over_BKL_absolute"])),
    "c8pj.bkx_bkm_gap_pct": ("c8pj", lambda r: 100 * (1 - r["H-size_X"]["beside"]["over_BKM_absolute"])),
    "c8pj.R_scale": ("c8pj", lambda r: r["R_scale"]),
    # B_K↑'s grid state 304 holds BKX's prompts one short of the 4-of-7 majority, at every gated τ
    "c8pj.top304": ("c8pj", lambda r: sorted({v["beside"]["top"]["304"] for v in r["per_tau_T"].values()})),
    "c8ph.R_size": ("c8ph", lambda r: r["R_size_final"]),
    "c8pm.n": ("c8pm", lambda r: _c8_n(r)),
    "c8pm.n_tau": ("c8pm", lambda r: len(r["gated"])),
    "c8pm.early_late": ("c8pm", lambda r: _c8_span(r, ("M", "X"))),
    "c8pm.frac_control": ("c8pm", lambda r: _span(r["pairs"][p]["per_tau"][k]["mean"] / r["positive"]["per_tau"][k]["mean"]
                                                  for p in ("M", "X") for k in r["gated"])),
    "c8pm.shift": ("c8pm", lambda r: _span(abs(v[k]["mean"]) for v in r["replicate"].values() for k in r["gated"])),
    "c8pm.R": ("c8pm", lambda r: _span(r["R"][k] for k in r["gated"])),
    "c8pm.cells": ("c8pm", lambda r: {p: r["pairs"][p]["cell"] for p in ("M", "X")}),
    "c8pn.n": ("c8pn", lambda r: _c8_n(r)),
    "c8pn.order1": ("c8pn", lambda r: _c8_span(r, ("M", "X"))),
    "c8pn.order2": ("c8pn", lambda r: _c8_span(r, ("M_R", "X_R"))),
    "c8pn.R": ("c8pn", lambda r: _span(r["R"][k] for k in r["gated"])),
    "c8pn.R_n": ("c8pn", lambda r: r["R_n"]),
    "c8pn.cells": ("c8pn", lambda r: {p: r["pairs"][p]["cell"] for p in ("M", "X", "M_R", "X_R")}),
    "c8po.shared": ("c8po", lambda r: _c8_span(r, ("M", "X", "M_R", "X_R"))),
    "c8po.control": ("c8po", lambda r: _span(r["positive"]["per_tau"][k]["mean"] for k in r["gated"])),
    "c8po.R_o": ("c8po", lambda r: r["R_o"]),
    "c8po.rise": ("c8po", lambda r: {a: _c8_at(r, a, r["shared"][-1]) - _c8_at(r, a, r["shared"][0])
                                     for a in r["beside"]["per_state_mean"]}),
    "c8pob.w": ("c8pob", lambda r: {p: _span(v["mean_w"] for v in r["bound"][p].values()) for p in r["bound"]}),
    "c8pob.broken": ("c8pob", lambda r: sorted(p for p, v in r["bound"].items() if all(x["contradicts"] for x in v.values()))),
}


def _c9_at512(r: dict, step: int, split_only: bool = False) -> List[float]:
    """V_c(512) / plateau on each centred arm of each 160m seed whose date is `step`
    (with `split_only`, only on the seeds whose arms disagree)."""
    i = GRID.index(512)
    out = []
    for v in r["per_seed"].values():
        if split_only and v["E1c"] != [512, 1000]:
            continue
        for tau, arm in v["reading"]["centred"]["arms"].items():
            if arm["step"] == step:
                out.append(v["beside"]["V_c"][tau][i] / arm["plateau"])
    return out


def _c9_pair(r: dict, run: str, pair: List[str]) -> dict:
    p = next(p for p in r["runs"][run]["pairs"] if p["pair"] == pair)
    return {"verdict": p["verdict"], "E1": p["steps"]["E1"][0], "E3": p["steps"]["E3"][0],
            "E1s": p["steps"]["snapped"]["E1"][0], "E3s": p["steps"]["snapped"]["E3"][0],
            "own": p["own_grid_distance"][0], "replicates": p["replicates"]}
#: C4's dense grid (`c4_train.GRID`; a claim checks the close-out record's equals it)
_C4GRID = (0, 1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 80, 96, 128, 160, 192, 256, 320, 384, 512, 640, 768,
           1000, 1250, 1500, 2000, 3000, 4000)


_C4PGRID = (2, 4, 8, 16, 32, 64, 128, 256, 512, 1000, 2000, 4000)   # Pythia's steps the seeds share with F


def _c4_arms(c: dict) -> List[str]:
    """The centred arms the registered reading used: the close-out's centred-date events name them."""
    return [e["event"].split()[2] for e in c["events"] if e["event"].startswith("centred date ")]


def _shift(r: dict, first: int, last: int) -> List[float]:
    """The factor range the grid allows between the run's crossing and a reference's: a date g stands
    for a crossing in (g′, g] (`paper/` §7), the run's dated d and the reference's in first..last."""
    d = r["counts"]["c"]["cumulative"]["dates"][0]
    return [round(GRID[GRID.index(d) - 1] / last, 1), round(d / GRID[GRID.index(first) - 1], 1)]


#: What the draft's sentences assert of the keys, beyond the values it prints. Checked by `produce`
#: (a failing claim refuses the table) and by CI on the tracked table, so a re-run that keeps the
#: render consistent but makes a sentence false cannot pass. Each names its sentence.
CLAIMS: List[tuple] = [
    ("figure 13: the data/phase12 runs are A5's seed 0 (tokens, E₁ to tolerance, V at every step)",
     lambda k: k["lxs.a5_pass"] and k["lxs.a5_rel"] <= k["lxs.a5_tol"] and k["lxs.a5_V"] == k["s0.V"]
     and tuple(k["lxs.steps"]) == GRID),
    ("§3.1 the grid is A5's", lambda k: tuple(k["grid.steps"]) == GRID),
    ("figure 12: the ridges' V is seed 0's", lambda k: k["ridge.V"] == k["s0.V"]),
    ("figure 12, left: the identity flow from step 0's embeddings never falls under the full mask (the theorem's "
     "case) nor, observed on these prompts at this step size, the causal one",
     lambda k: k["ridge.ident_full_min"] >= 0 and k["ridge.ident_causal_min"] >= 0),
    ("figure 12, right: the model's E₁, averaged over the prompts, ends above the embeddings at every step",
     lambda k: all(e[-1] > e[0] for e in k["ridge.e1"])),
    ("§3.2 one date at every tolerance and prompt left out",
     lambda k: len(set(k["s0.tol_steps"])) == 1 and len(set(k["s0.loo_steps"])) == 1
     and k["s0.tol_steps"][0] == k["s0.break"]),
    ("§3.3 the plateau is not the end", lambda k: k["s0.V_end"] != k["s0.plateau"]),
    ("§3.4 registered before the first record", lambda k: k["reg.first"] is True and k["reg.lag_min"] > 0),
    ("§3.4 the falsifier's level is read at the registered K", lambda k: k["reg.falsifier_K"] == FALSIFIER_K),
    ("§4 E₃.₅ dates 512 on every seed, so it differs from E₁ on the 256 seeds",
     lambda k: k["a5.ln1_512"] == k["a5.n"] and len(k["a5.at256"]) > 0),
    ("§5 E5 climbs back past its start between 512 and 1000",
     lambda k: _lane_at(k, "E5", 512) > 0 > _lane_at(k, "E5", 1000)),
    ("§5 E3 peaks at 1000 and falls after",
     lambda k: max(k["a3.lanes"]["E3"]["y"]) == _lane_at(k, "E3", 1000) > k["a3.lanes"]["E3"]["y"][-1]),
    ("§5 E5 and E6u run below the figure's cut, no other drawn row does",
     lambda k: {r for r, l in k["a3.lanes"].items() if min(l["y"]) < LANE_FLOOR} == {"E5", "E6u"}),
    ("§3.4 the branch GitHub first records holds the registration commit, before the first record",
     lambda k: k["reg.pushed_has_commit"] is True and k["reg.pushed_kind"] == "branch_creation"
     and _utc(k["reg.pushed_at"]) < _utc(k["reg.first_record"])),
    ("§4.1 ‖m‖² never falls at 128; falls at 512 on every seed; the 256 seeds fall most at 256",
     lambda k: max(k["mean.falls"]["128"]) == 0 and min(k["mean.falls"]["512"]) > 0
     and set(sorted(range(10), key=lambda s: -k["mean.falls"]["256"][s])[:2]) == set(k["a5.at256"])),
    ("§4.1 the frame-changing transitions hold no fall of ‖m‖² at 128–1000", lambda k: k["mean.frame_falls"] == 0),
    ("§6 arm a: step 0 inside its controls, 256 above all 40",
     lambda k: k["s2.a"]["0"]["min"] <= k["s2.a"]["0"]["value"] <= k["s2.a"]["0"]["max"]
     and k["s2.a"]["256"]["value"] > k["s2.a"]["256"]["max"]),
    ("§3.1 seed 0 reproduces exactly", lambda k: k["s0.V_equal"] is True),
    ("§4 seed 0: no drop up to 128, the break at 512", lambda k: k["s0.Vmax_to128"] == 0 and k["s0.break"] == 512),
    ("§4 all seeds inside, K = n", lambda k: k["a5.K"] == k["a5.n"] and set(k["a5.steps"]) <= {256, 512}),
    ("§4 the rest date 512, as seed 0", lambda k: k["a5.n512"] + len(k["a5.at256"]) == k["a5.n"]),
    ("§4 both outliers inside", lambda k: k["a5.K"] == k["a5.n"]),
    ("§4 a count moved by one stays in the window",
     lambda k: k["a5.V128_max"] + 1 < k["a5.half_min"] and k["a5.V512_min"] - 1 >= k["a5.half_max"]),
    ("§4 V is 0 at 8 to 64 on every seed", lambda k: k["a5.mid_max"] == 0),
    ("§4 seed 0 and the clean seeds", lambda k: k["a5.step0_clean"] + k["a5.step0_n"] == k["a5.n"]),
    ("§4 the second energy agrees", lambda k: k["a5.ln1_512"] == k["a5.n"] and k["s0.ln1_break"] == 512),
    ("§5 the order, strict where written <, tied where =",
     lambda k: _st(k, "E5") < _st(k, "E6u") < _st(k, "E6b") < _st(k, "E1") == _st(k, "E2")
     < _st(k, "E3") == _st(k, "E4") == _st(k, "E10")),
    ("§5 E8 between the break and the tie, 512 from its peak",
     lambda k: _st(k, "E1") <= _st(k, "E8") <= _st(k, "E3") and k["a3.E8_peak"] == _st(k, "E1")),
    ("§5 E6b′ dates as E6b", lambda k: k["a3.E6b_full"] == _st(k, "E6b")),
    ("§5 every aligned pair inside the warmup", lambda k: k["a3.aligned_in_warmup"] is True
     and _st(k, "E3") < k["a3.warmup_end"] == k["cfg.warmup_steps"]),
    ("§5 the pairs add up", lambda k: k["a3.n_aligned"] + k["a3.n_misaligned"] + k["a3.n_unread"] == k["a3.n_pairs"]),
    ("§5 E2's bottom is induction's step", lambda k: k["a3.E2_bottom"] == _st(k, "E3")),
    ("§5 the schedule beside previous-token at 512",
     lambda k: abs(k["a3.share512"]["E10"] - k["a3.share512"]["E4"]) < 0.05),
    ("§5 the shares order the tie", lambda k: k["a3.share512"]["E1"] > k["a3.share512"]["E2"]
     > k["a3.share512"]["E4"] > k["a3.share512"]["E3"]),
    ("§5 every located seed ties, one tie step", lambda k: k["a5.d10_tied"] == k["a5.d10_n"]
     and k["a5.d10_tie_steps"] == [_st(k, "E3")]),
    ("§5 the seeds' D10 counts add up", lambda k: k["a5.d10_prev"] + len(k["a5.d10_other"]) == k["a5.d10_n"]
     and k["a5.d10_n"] + len(k["a5.d10_unlocated"]) == k["a5.n"]),
    ("§5 previous-token's share above induction's on the seeds that say so",
     lambda k: k["a5.d10_prev_share"][0] > k["a5.d10_ind_share"][1]),
    # unit 4: §1, §4.1, §5's E1c, §6, §7, the appendices
    ("§4.1 seed 0's centred date is 1000 at every arm, E1c's step, nothing early",
     lambda k: k["c3s.s0_dates"] == [1000] == [k["c3.step"]] and k["c3s.s0_early"] <= 3
     and k["c3.e1_dev"] == 0 and k["c3s.s0_lane"]["step"] == 1000
     and k["c3s.s0_ufrac"] > 0.9 and k["c3s.s0_cfrac"][1] < 0.5),
    ("§4.1 the tally: K1 = K2, one seed off, at one arm, at its own break",
     lambda k: k["c3s.K1"] == k["c3s.K2"] == k["c3s.n"] - 1 and len(k["c3s.miss"]) == 1
     and [o["seed"] for o in k["c3s.off"]] == k["c3s.miss"]
     and k["c3s.off"][0]["step"] == k["a5.steps"][k["c3s.miss"][0] - 1]
     and k["c3s.events"] == ["reproduced", "reproduced"] and k["c3s.n_cells"] == 4 * k["c3s.n"]),
    ("§4.1 below half at the break on every seed but the tie",
     lambda k: k["c3s.cfrac512"][1] <= 0.5 and k["c3s.cfrac256"][1] < 0.5
     and sorted(k["a5.at256"]) == [3, 9]),
    ("§4.1 the size label withdrawn: matched ratio near 1, frozen ratio under half",
     lambda k: k["c3.label"] == "mostly removed" and k["c3.plateau_c"] < k["c3.plateau_u"] / 2
     and 0.9 <= k["c3.matched_ratio"] <= 1.1),
    ("§5 E1c joins the 1000 tie, its share at 512 between induction's and previous-token's",
     lambda k: k["c3.step"] == _st(k, "E3")
     and k["a3.share512"]["E3"] < k["c3s.s0_cfrac"][0] <= k["c3s.s0_cfrac"][1] < k["a3.share512"]["E4"]),
    ("§6 R1 not shown under both, (a) higher at 512 and 143000, (b) as its controls",
     lambda k: k["s2.r1_answer"] == {"a": "not shown", "b": "not shown"}
     and k["s2.r1_lower"] == {"a": 0, "b": 0} and k["s2.r1a_higher"] == [512, 143000]
     and k["s2.r1b_raw"] == ["as its controls"]),
    ("§6 (b) is about a tenth of a head's norm; copying survives it, far above G2's",
     lambda k: 0.05 < k["s2.b_edit"][0] and k["s2.b_edit"][1] < 0.15
     and k["s2.r2b_raw"] == ["as its controls"] and k["s2.r2b_G"][0] > 2 * k["s2.g2_G"][1]),
    ("§6 G3′ lower at 512, 1000, higher at 2000, never near monotone; G3 reaches 0",
     lambda k: k["s2.g3p_raw"]["512"] == k["s2.g3p_raw"]["1000"] == "lower"
     and k["s2.g3p_raw"]["2000"] == "higher" and k["s2.g3p_span"][0] > 20
     and k["s2.g3_full"] == [0, 0] and k["a3.E2_bottom"] == 1000),
    ("§1, §7 3b: only the centred date excludes the instantaneous rate; E₁'s 256 sits in all three bands",
     lambda k: all(k["c3b.band_u"][s][0] <= 256 <= k["c3b.band_u"][s][1] for s in ("step", "cumulative", "instantaneous"))
     and k["c3b.pred"]["70m"]["uncentred"]["instantaneous"][0] <= 256 <= k["c3b.pred"]["70m"]["uncentred"]["instantaneous"][-1]),
    ("§7 3b: both sizes' dates, the label, the bands",
     lambda k: k["c3b.u"] == {"70m": 256, "160m": 256} and k["c3b.c"] == {"70m": [1000], "160m": [1000]}
     and k["c3b.label"] == "consistent with step and cumulative"
     and k["c3b.band_c"]["instantaneous"][1] < 1000 and k["c3b.band_c70"]["instantaneous"][1] < 1000
     and k["c3b.band_c"]["step"][0] <= 1000 <= k["c3b.band_c"]["step"][1]
     and k["c3b.band_c"]["cumulative"][0] <= 1000 <= k["c3b.band_c"]["cumulative"][1]
     and all(k["c3b.band_u"][s][0] <= 256 <= k["c3b.band_u"][s][1] for s in ("step", "cumulative"))
     and k["c3b.ref"] == {"u": [256, 512], "c": [512, 1000]}),
    ("§7 3c: E₁ in step's band only on every seed; the two stages; the other window splits",
     lambda k: k["c3c.u_consistent"] == ["step"] and k["c3c.label"] == "consistent with step"
     and all(k["c3c.pred"]["step"][0] <= b <= k["c3c.pred"]["step"][1] for b in k["c3c.breaks"])
     and k["c3c.pred"]["cumulative"][0] <= 100 <= k["c3c.pred"]["cumulative"][1]
     and k["c3c.pred"]["step"][0] <= 350 <= k["c3c.pred"]["step"][1]
     and len(set(k["c3c.alt"])) > 1 and min(k["c3c.alt"]) <= k["c3c.pred"]["cumulative"][1]),
    ("§7 3c: no centred date; fixed arms in the cumulative band; step via the null arm only",
     lambda k: k["c3c.c_agree"] == 0
     and k["c3c.pred_c"]["cumulative"][0] <= k["c3c.fixed"][0] <= k["c3c.fixed"][1] <= k["c3c.pred_c"]["cumulative"][1]
     and k["c3c.null_only"] == 4 and k["c3c.early_max"] <= 1),
    ("§7 GPT-2 small's LR: half by 100, peak about 4000", lambda k: k["gpt2.lr_half"] == 100
     and 3900 <= k["gpt2.warmup_end"] <= 4100),
    ("A: the null to 128; who leaves at 256 and 512",
     lambda k: max(k["s1.rho_null_ov"], k["s1.rho_null_qk"]) < 0.002
     and k["s1.leave_qk"] == {"qk_query": 256, "qk_key": 256}
     and k["s1.leave_ov"] == {"ov_write": 256, "ov_cplx": 256, "ov_read": 512, "ov_neg": 512, "ov_pos": 512}),
    ("A: OV write most concentrated at 512 and 1000, query from 2000, QK from 4000",
     lambda k: all(k["s1.rho_ov"][s]["ov_write"] == min(list(k["s1.rho_ov"][s].values()) + list(k["s1.rho_qk"][s].values()))
                   for s in ("512", "1000"))
     and k["s1.rho_qk"]["2000"]["qk_query"] == min(list(k["s1.rho_ov"]["2000"].values()) + list(k["s1.rho_qk"]["2000"].values()))
     and all(max(k["s1.rho_qk"][s].values()) < min(k["s1.rho_ov"][s].values()) for s in ("4000", "143000"))),
    ("B: the gates passed as written",
     lambda k: k["a5g.pass"] is True and k["a5g.inside_iff"] is True and k["a5g.planted_off"] == [[4000, 2000]]
     and k["a5g.effect_step"] == 1000 and k["s0.energy_rel_diff"] < k["a5g.energy_tol"]
     and k["a3.gate_effect_pass"] is True and k["s2.g1_labelled"] == 0 and k["s2.g2_lost"] == 4
     and k["s2.g3_counts"] == 4),
    # unit 5b (design-C2.md "Unit 5b")
    ("§3.2 R1: every series outside the window is one prompt's, at 1000",
     lambda k: k["rd.r1_out_prompts"] == ["camus_letranger"] and k["rd.r1_out_steps"] == [1000]
     and k["rd.r1_inside"] + k["rd.r1_out_n"] == k["rd.r1_n"] == 70),
    ("§3.2 R3: the frame transitions hold no drop at 256–1000; without them every seed dates as V",
     lambda k: all(k["rd.frame_share"][s] == 0 for s in ("256", "512", "1000"))
     and k["rd.inner_dates"] == [k["s0.break"]] + k["a5.steps"] and k["rd.inner_inside"] == 10),
    ("§3.2 R2: the drops sit mid-depth at 256 and 512 and move shallower at 1000",
     lambda k: k["rd.map_median"]["1000"] < k["rd.map_median"]["512"] <= k["rd.map_median"]["256"]),
    ("§3.2, C R4: E₁ rises from first state to last on every series at every step; state 1 to 23 on all before 8000",
     lambda k: k["rd.net_min_pos"] == k["rd.net_n"] and k["rd.net_inner_early"] == k["rd.net_n"]
     and k["rd.net_inner_late"][1] < k["rd.net_n"]),
    ("§3.3 R5: under the later plateau every seed is in the window; only seed 9 moves, 256 to 512",
     lambda k: k["rd.late_inside"] == 10 and k["rd.late_moved"] == [9] and k["rd.late_dates"][9] == 512),
    ("§4.1 R6: every drop at 128–1000 comes with a fall of ‖m‖²; the mean's term carries more than half of all but one",
     lambda k: all(v == 1.0 for v in k["rd.mfall_at"].values())
     and k["rd.s_exc"] == 1 and k["rd.s_median"][0] > 0.5),
    ("abstract, §1, §4.1 R6′: at every step E₁ and ‖m‖² move together at ≥ 0.95 of transitions; ‖m‖² falls at ≥ 0.95 of any fall",
     lambda k: k["rd.same_dir"][0] > 0.95 and k["rd.m_any_fall"][0] > 0.95),
    ("§4.1 R6′: the mean's term is not most of the rises at 16 and 32, but is at every step from 128",
     lambda k: max(k["rd.s_rises"].values()) < 0.5 and k["rd.s_rises_min_from128"] > 0.5),
    ("appendix C, figure 9: the massive coordinates are ordinary at 128–1000 and reach the threshold only after",
     lambda k: k["f9.window_max"] < 10 and k["f9.r0b"][0] > 1000),
    ("appendix C, figure 10: the mean is spread at the break, below a random basis's count by 4000",
     lambda k: k["f10.break_model"][0] >= k["f10.break_rot"][0]
     and all(k["f10.level"][s][GRID.index(4000)] < min(r[GRID.index(4000)] for r in k["f10.rotated"].values())
             for s in k["f10.level"])),
    ("figure 7's caption: the centred half-rise at 1000 on most seeds", lambda k: k["c3s.K2"] > k["c3s.n"] / 2),
    ("§4.1, M2: no massive coordinate holds more than half of a fall at 128–1000; not basis-aligned on every seed; "
     "no coordinate recurs", lambda k: k["m2.r0p_above_half"] == 0 and k["m2.r0p_n"] > 0
     and k["m2.q2_not"] == k["m2.q2_of"] and k["m2.recurring"] == 0),
    ("§4.1, M2: the break's date kept on most seeds, the centred date on all", lambda k: k["m2.n"] / 2 < k["m2.p1_kept"] < k["m2.n"]
     and k["m2.p2_kept"] == k["m2.n"]),
    # C6 close-out (Blocked 129 (a)): §1 and §7's long-warmup paragraph
    ("§1, §7 C6: the centred count alone, V not read; one date on every gated arm, past step's band, inside "
     "cumulative's; instantaneous excluded", lambda k: k["c6.label"] == "consistent with cumulative"
     and k["c6.v_read"] is False and len(k["c6.dates"]) == 1 and k["c6.dates"][0] > k["c6.band"]["step"][1]
     and k["c6.band"]["cumulative"][0] <= k["c6.dates"][0] <= k["c6.band"]["cumulative"][1]
     and k["c6.status"] == {"step": "inconsistent", "cumulative": "consistent", "instantaneous": "inconsistent"}),
    ("§7 C6: seed 0's centred date is 1000 (3b), and the shift's ranges contain √10, the summed rate's",
     lambda k: k["c3b.c"]["70m"] == [1000] and k["c6.shift_s0"][0] <= 10 ** 0.5 <= k["c6.shift_s0"][1]
     and k["c6.shift_ten"][0] <= 10 ** 0.5 <= k["c6.shift_ten"][1]),
    ("§7 C6: in the calibration the label came only from cumulative plants, the same under every late version",
     lambda k: len(set(k["c6.cal_alone"].values())) == 1 and set(k["c6.cal_other"].values()) == {0}),
    ("§7 C6: seed 0's centred count at 1000 is far above the run's, which is still at its early level",
     lambda k: k["c6.s0_at1000"][0] > 4 * k["c6.run_at"]["1000"][1]
     and k["c6.run_at"]["512"][1] <= k["c6.run_at"]["1000"][1] < k["c6.at_date"][0] / 4),
    # C4 close-out: §7's flat-arm paragraph
    ("§7 C4: the registered reading is 'neither' on every gated arm, the flat arm's one date below both bands, "
     "the harness check passed; V's the same", lambda k: k["c4.label"] == "neither" and k["c4.label_v"] == "neither"
     and k["c4.r1"] is True and len(k["c4.c_f"]) == 1 and len(k["c4.c_a0"]) == 1
     and k["c4.c_f"][0] < k["c4.c_band"]["cumulative"][0] < k["c4.c_band"]["cumulative"][1] < k["c4.c_band"]["step"][0]
     and k["c4.v_f"] < k["c4.v_band"]["cumulative"][0] and k["c4.v_a0_256"] < k["c4.v_a0_half"] <= k["c4.v_a0_256"] + 1),
    ("§7 C4: the flat arm's centred count overshoots (more than twice its plateau, at least four fifths of the "
     "transitions after the first) and the harness arm's never passes its plateau by more than 2",
     lambda k: k["c4.f_early"][0] > 2 * k["c4.plateau"]["F"][1] and k["c4.f_early"][1] <= k["c4.n_trans"]
     and k["c4.f_early"][0] >= 0.8 * k["c4.n_trans"] and k["c4.a0_max"] <= k["c4.plateau"]["A0"][1] + 2),
    ("§7 C4: both arms settle on the same two transitions, the flat arm earlier in steps",
     lambda k: k["c4.set"]["A0"] == k["c4.set"]["F"] == [[1, 2]] and k["c4.settled"]["F"][1] < k["c4.settled"]["A0"][0]),
    ("§7 C4: induction forms earlier on the flat arm, at a near-equal loss, in four heads disjoint from the harness "
     "arm's, which are the released run's", lambda k: k["c4.ind"]["F"] < k["c4.ind"]["A0"]
     and abs(k["c4.ind_loss"]["A0"] - k["c4.ind_loss"]["F"]) < 0.2
     and set(k["c4.heads"]["A0"]) == set(k["c4.heads"]["released"]) and not set(k["c4.heads"]["A0"]) & set(k["c4.heads"]["F"])
     and len(k["c4.heads"]["A0"]) == len(k["c4.heads"]["F"]) == 4 and k["c4.heads"]["A0"][0] == k["c4.heads"]["released"][0]),
    ("§7 C4: step is excluded by an order of magnitude, the summed rate by less than a factor of 2 in the "
     "harness arm's date", lambda k: k["c4.rho_star"]["step"][0] > 10 and k["c4.rho"][1] < k["c4.rho_star"]["cumulative"][0]
     and k["c4.rho_star"]["cumulative"][1] < 2 and k["c4.loss"]["F"] < k["c4.loss"]["A0"] and k["c4.grid_ok"] is True
     and k["c4.n_heads"] == [4]),
    ("§7 C4′: the gate passes in both windows (the null one path, every seed another) and the flat arm reads "
     "another path in both, on the path at none of its steps, every nearest state beyond the resolution",
     lambda k: all(k["c4p.gate"][w]["readable"] and k["c4p.gate"][w]["null"] == "one path"
                   and k["c4p.gate"][w]["seeds"] == [9, 9] and k["c4p.reading"][w] == "another path" for w in ("early", "late"))
     and k["c4p.n_on"] == 0 and k["c4p.n_steps"] == 28 and k["c4p.ratio"][0] > 1),
    ("§7 C4′: at each shared step 8-512 the flat arm is farther from every harness state than any seed is from the "
     "released run at that step (not at 2 and 4); early the same-init null is far nearer; late it drifts toward it; "
     "the null on the path at 8 of 9 and 3 of 4 steps; the nearest approaches are the steps 192-384",
     lambda k: all(k["c4p.r_at"][s] > k["c4p.seed_max"][s] for s in ("8", "16", "32", "64", "128", "256", "512"))
     and k["c4p.null_early_max"] < 1e-4 and k["c4p.null_at"]["256"] < 0.5 * k["c4p.r_early"][0]
     and k["c4p.null_on"] == {"early": 8, "late": 3} and k["c4p.null_n"] == {"early": 9, "late": 4}
     and k["c4p.nearest"] == [192, 256, 320, 384] and k["c4p.nearest_ratio"][0] == k["c4p.ratio"][0]
     and all(k["c4p.r_at"][s] < k["c4p.seed_max"][s] for s in ("2", "4"))
     and k["c4p.null_at"]["512"] < k["c4p.null_at"]["4000"] < k["c4p.r_at"]["4000"]
     and k["c4p.r_at"]["4000"] / k["c4p.null_at"]["4000"] < k["c4p.r_at"]["512"] / k["c4p.null_at"]["512"]),
    ("§7 C4′ (c): every entry gated and scored; four of five hold; the fifth (the transient) fails only because "
     "the replicate harness arm has a transient at two of the three gated tolerances, while the flat arm's "
     "transient and both arms' end set replicate C4's",
     lambda k: k["c4pc.scored"] is True and k["c4pc.n_entries"] == 5 and k["c4pc.n_hold"] == 4
     and k["c4pc.holds"]["L7"] is False and len(k["c4pc.arms"]) == 3
     and all(k["c4pc.l7"]["F_transient"]) and sum(bool(x) for x in k["c4pc.l7"]["A0_transient"]) == 2
     and k["c4pc.l7"]["ends"] == [[1, 2]]),
    ("§7 C4′ (c): the flat arm's lowest dropping transition one block earlier at 1000, 2000 and 4000; induction at "
     "the first pair's dates; the flat arm's top head in layer 2, the harness arm's in layer 3",
     lambda k: all(f == a - 1 for f, a in k["c4pc.l8"].values()) and sorted(k["c4pc.l8"]) == ["1000", "2000", "4000"]
     and k["c4pc.ind"] == k["c4.ind"] and k["c4pc.top_layer"] == {"F": 2, "A0": 3}),
    ("§7 C4′ (c): early the flat arm is on the replicate harness arm's path at none of its steps; late the first flat "
     "arm is farther from the first harness arm than the replicate harness arm at every step, by more than 7 at 320 "
     "but by less than a third at every step from 1500",
     lambda k: k["c4pc.l10a"]["reading"] == "another path" and k["c4pc.l10a"]["n_on"] == 0
     and k["c4pc.l10b"]["gate"] is True and k["c4pc.l10b"]["n_beyond"] == k["c4pc.l10b"]["n"] == 12
     and k["c4pc.l10b_ratio"]["320"] > 7 and 1 < k["c4pc.l10b_late_max"] < 4 / 3
     and all(v > 1 for v in k["c4pc.l10b_ratio"].values())),
    ("§7 C4′ (c): the replicate harness arm's centred date equals the first's and its E1 date is one grid step "
     "earlier; the first pair's labels stay neither; the replicate's centred label is neither and its E1 label is "
     "the summed rate's, with the flat arm's date inside that band and the first pair's just below it",
     lambda k: k["c4pc.cen_a0p"] == [640] and k["c4pc.v_a0p"] == 320 and k["c4.v_a0"] == 384
     and all(k["c4pc.q"][a] == 1.0 for a in k["c4pc.arms"])
     and k["c4pc.labels"] == {"M2_R2_centred": "neither", "M2_R3_V": "neither", "M3_R2_centred": "neither",
                              "M3_R3_V": "consistent with cumulative"}
     and k["c4pc.m3_v_band"][0] <= k["c4pc.m3_v"]["F"] <= k["c4pc.m3_v_band"][1] and k["c4pc.m3_cen_f"] == [48]
     and k["c4.v_f"] < k["c4.v_band"]["cumulative"][0]),
    # C9 (the close-out with U4; /challenge-pr on #385, finding 3: each worded claim asserted)
    ("§4: at the break ‖m‖² falls at every counted drop on every run U1 dated, and the mean's term is over half "
     "of each drop there on every such run but GPT-2 small's",
     lambda k: k["c9u1.mfall_break_all"] is True and k["c9u1.M_break_rest_all1"] is True
     and k["c9u1.M_break_gpt2"][1] < 1.0),
    ("table 2: M 'carries' on every model but warmup01, 'partly' there, and on 160m's ten seeds",
     lambda k: k["c9u1.label"] == {s: ("partly" if s == "w01" else "carries") for s in C9_MODELS}
     and k["c9u3.label"] == "carries" and k["c9u1.M"]["w01"] < k["c9u1.bar"] <= k["c9u3.M"]),
    ("table 2: 160m's E₁ break 256 on every seed; the centred date 1000 or 512–1000 on every seed",
     lambda k: k["c9u3.e1_256"] == k["c9u3.n"] == 10 and k["c9u3.e1c_1000"] + k["c9u3.e1c_split"] == k["c9u3.n"]
     and k["c9u3.at512_read1000_max"] < 0.5 <= k["c9u3.at512_read512"][0]),
    ("§5: on GPT-2 small every gated row's snapped arm fails on every seed, so no row passes",
     lambda k: all(k[f"c9g.{s}"]["snapped_fails"] and sorted(k[f"c9g.{s}"]["snapped_fails"]) == k[f"c9g.{s}"]["rows"]
                   and not k[f"c9g.{s}"]["any_pass"] for s in C9_GPT2) and k["c9u2b.gpt2_rows_refused"] is True),
    ("§5: one pair read off 410m, A0's E₁–E3, aligned and replicating seed 0's verdict, E₁ first on A0's grid",
     lambda k: k["c9u2b.n_read"] == 1 and k["c9u2b.a0_e1e3"]["verdict"] == "aligned"
     and k["c9u2b.a0_e1e3"]["replicates"] is True and k["c9u2b.a0_e1e3"]["E1"] < k["c9u2b.a0_e1e3"]["E3"]),
    # C8′ (`draft-C8-paper.md`; each worded claim of the paragraph's last sentences)
    ("C8 draft: on test early above late on both scales, within R, below it (P-SCH12 failed); a quarter to a third of the control",
     lambda k: k["c8pm.cells"] == {"M": "A above, within re-run spread", "X": "A above, within re-run spread"}
     and k["c8pm.early_late"][1] < k["c8pm.R"][0] and 0.25 <= k["c8pm.frac_control"][0] <= k["c8pm.frac_control"][1] <= 0.35
     and k["c8pm.n"] == k["c8pn.n"] == 256 and k["c8pm.n_tau"] == 3),
    # by each pair's own cell, not its mean against R (/challenge-pr on #430, finding 3)
    ("C8 draft: the other order gives the same sign, again within R",
     lambda k: k["c8pn.R_n"] == "early above late on both data orders"
     and set(k["c8pn.cells"].values()) == {"A above, within re-run spread"} and 0 < k["c8pn.order2"][0]),
    ("C8 draft: at equally old steps the early arms are still above, and every arm's count rises again (320→352)",
     lambda k: k["c8po.R_o"] == "early above late at shared steps on both data orders" and k["c8po.shared"][0] > 0
     and len(k["c8po.rise"]) == 9 and min(k["c8po.rise"].values()) > 0),
    # size and timing apart (/challenge-pr on #430, finding 1: BKM, BKX and BKL are one size)
    ("C8 draft: the rise is larger after the full overshoot than the smaller early ones (same timing), "
     "and larger early than late at the same size",
     lambda k: k["c8po.rise"]["BKup"] > max(k["c8po.rise"]["BKM"], k["c8po.rise"]["BKX"])
     and min(k["c8po.rise"]["BKM"], k["c8po.rise"]["BKX"]) > k["c8po.rise"]["BKL"]
     and min(k["c8po.rise"]["BKM_R"], k["c8po.rise"]["BKX_R"]) > k["c8po.rise"]["BKL_R"]),
    # the 1.8 % sentence's verdicts (/challenge-pr on #431, finding 2)
    ("C8 draft: at the late overshoot's size an early one reads transient on one scale (BKM, (h)) and none on the "
     "other (BKX, (j), by one prompt), the two inside the 1.8 % band around BKL's step",
     lambda k: k["c8ph.R_size"].startswith("timing") and k["c8pj.R_scale"] == "none at the matched size"
     and k["c8pj.top304"] == [3] and k["c8pj.bkx_bkm_gap_pct"] <= k["c8pj.bkx_below_bkl_pct"] < 1.85),
    ("C8 one page: the bound is broken on B_K↑'s order's two pairs only",
     lambda k: k["c8pob.broken"] == ["M", "X"]),
]


def _st(k: Dict[str, object], row: str) -> int:
    return k["a3.rows"][row]["step"]


def check_claims(keys: Dict[str, dict]) -> List[str]:
    k = {n: v["value"] for n, v in keys.items()}
    return [name for name, ok in CLAIMS if not ok(k)]


def compute(records: Dict[str, object]) -> Dict[str, dict]:
    out = {}
    for key, (name, fn) in KEYS.items():
        if name not in RECORDS:
            raise Refused(f"refusing: key {key} names no record ({name})")
        out[key] = {"value": fn(records[name]), "record": RECORDS[name]}
    return out


def _flatten_cfg(c: dict) -> dict:
    """`optimizer.params.lr` sits inside a nested block the line reader also sees as `"lr"`."""
    if "lr" in c:
        c["optimizer_lr"] = c["lr"]
    return c


def produce(reread: Sequence[str] = ()) -> dict:
    hashes = {rid: sha256(resolve(rid)) for rid in RECORDS.values() if resolve(rid).is_file()}
    missing = [rid for rid in RECORDS.values() if rid not in hashes]
    if missing:
        raise Refused(f"refusing: records absent: {missing} (METS_DATA={DATA})")
    if TABLE.is_file():
        old = json.loads(TABLE.read_text())["records"]
        changed = [rid for rid, h in hashes.items() if rid in old and old[rid] != h and rid not in reread]
        if changed:
            raise Refused(f"refusing: records changed since the table was written: {changed}; "
                          f"read the change, then pass --reread for each")
    recs = {name: load(rid) for name, rid in RECORDS.items()}
    for name in recs:
        if name.startswith("cfg_"):
            recs[name] = _flatten_cfg(recs[name])
    audit, score_path = recs["a5_audit"], resolve(RECORDS["a5_score"])
    if audit["score_sha256"] != sha256(score_path):
        raise Refused("refusing: score.json is not the one P-A5's tracked real-run record hashes")
    keys = compute(recs)
    false = check_claims(keys)
    if false:
        raise Refused(f"refusing: the draft's sentences no longer hold: {false}")
    if TABLE.is_file():
        old = json.loads(TABLE.read_text())["keys"]
        moved = [n for n, v in keys.items() if n in old and old[n] != v
                 and n not in reread and v["record"] not in reread]
        if moved:
            raise Refused(f"refusing: keys changed value or record with no record's change named: {moved}; "
                          f"read the change, then pass --reread for each key or record")
    return {"producer": "python -m trackC_writeup.numbers produce",
            "code": sha256(Path(__file__))[:12],
            "records": hashes, "keys": keys}


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------

_SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def _num(v) -> str:
    if isinstance(v, bool):
        raise Refused(f"refusing: {v!r} is a flag; name a format")
    if isinstance(v, int) or (isinstance(v, float) and v.is_integer()):
        return _grouped(int(v))
    raise Refused(f"refusing: {v!r} is not an integer; name a format (f1, f2, f3, sci)")


def _grouped(n: int) -> str:
    """143 000, as the draft writes it; four-digit numbers stay whole (1430)."""
    s = str(abs(n))
    if len(s) > 4:
        s = f"{int(s):,}".replace(",", " ")
    return ("−" if n < 0 else "") + s


def _sci(v: float) -> str:
    m, e = f"{v:.1e}".split("e")
    m = m.rstrip("0").rstrip(".")
    return f"{m} × 10{str(int(e)).translate(_SUP)}" if m != "1" else f"10{str(int(e)).translate(_SUP)}"


def _andstr(xs: Sequence[str]) -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def _and(xs: Sequence) -> str:
    return _andstr([_num(x) for x in xs])


FORMATS: Dict[str, Callable] = {
    "f0": lambda v: _grouped(round(v)), "f1": lambda v: f"{v:.1f}", "f2": lambda v: f"{v:.2f}", "f3": lambda v: f"{v:.3f}",
    "sci": _sci, "int": _num, "str": str,
    "list": lambda v: ", ".join(_num(x) for x in v),
    "and": _and,
    "ands": lambda v: _andstr(list(v)),
    "or": lambda v: _and(sorted(set(v))).replace(" and ", " or "),
    "range": lambda v: f"{_num(v[0])}–{_num(v[1])}",
    "range0": lambda v: f"{_grouped(round(v[0]))}–{_grouped(round(v[1]))}",
    "range1": lambda v: f"{v[0]:.1f}–{v[1]:.1f}",
    "range2": lambda v: f"{v[0]:.2f}–{v[1]:.2f}",
    "range3": lambda v: f"{v[0]:.3f}–{v[1]:.3f}",
    "date": lambda v: v[:10],
    "onoff": lambda v: "on" if v else "off",
    "tz": lambda v: "UTC" + ("+" if v[19] == "+" else "−") + str(int(v[20:22])),
    "scis": lambda v: _andstr([_sci(x) for x in v]),
    "word": lambda v: WORDS[int(v)], "Word": lambda v: WORDS[int(v)].capitalize(),
    "uniq": lambda v: _and(sorted(set(v))) if len(set(v)) > 1 else _num(v[0]),
    "step": lambda v: ("refused" if v["reading"].startswith("refused") else
                       f"censored at {_num(v['step'])}" if v["censored"] else _num(v["step"])),
    "time": lambda v: v[11:16],
    "utc": lambda v: _utc(v).strftime("%H:%M"),
    "v": lambda c: _num(c["value"]),
    "span": lambda c: f"{_num(c['min'])}–{_num(c['max'])}",
    "minmax": lambda v: f"{_num(min(v))}–{_num(max(v))}" if min(v) != max(v) else _num(v[0]),
}
WORDS = ("none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
SLOT = re.compile(r"\{\{([\w.]+)(?:\[(\w+)\])?(?:\|(\w+))?\}\}")


def slot_text(m: re.Match, keys: Dict[str, dict]) -> str:
    """One `{{key}}` / `{{key[sub]|fmt}}` slot as the draft prints it."""
    key, sub, fmt = m.groups()
    if key not in keys:
        raise Refused(f"refusing: {{{{{key}}}}} has no record (not in {TABLE.name})")
    v = keys[key]["value"]
    if sub is not None:
        v = v[sub] if isinstance(v, dict) else v[int(sub)]
    if fmt is None:
        return _num(v) if not isinstance(v, str) else v
    if fmt not in FORMATS:
        raise Refused(f"refusing: format {fmt!r} unknown ({sorted(FORMATS)})")
    return FORMATS[fmt](v)


def render(source: str, keys: Dict[str, dict]) -> str:
    def one(m: re.Match) -> str:
        return slot_text(m, keys)
    head = (f"<!-- trackC_writeup/draft-C2.md — rendered by `python -m trackC_writeup.numbers render` "
            f"from draft-C2.src.md and numbers.json; edit the source, not this file. -->\n")
    body = re.sub(r"\A<!--.*?-->\n", "", source, count=1, flags=re.S)
    return head + SLOT.sub(one, body)


# ---------------------------------------------------------------------------
# Figures (from the table alone)
# ---------------------------------------------------------------------------

INK, MUTED, RULE = "#0b0b0b", "#52514e", "#d8d7d2"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")          # dataviz reference palette, slots 1–3
WARM = "#efeee9"
LANE_FLOOR = -1.2      # figure 2 cuts a lane here: its late fall (E5, E6u) is not what it dates


def _style(plt) -> None:
    plt.rcParams.update({"svg.hashsalt": "c2", "svg.fonttype": "none", "font.size": 9,
                         "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": RULE, "grid.linewidth": 0.6,
                         "lines.linewidth": 1.6, "legend.frameon": False})


def _xpos(steps: Sequence[int]) -> List[float]:
    """log2(step), with step 0 drawn one octave left of step 2 (the grid has no step 1)."""
    import math
    return [math.log2(s) if s else 0.0 for s in steps]


def _tick(s: int) -> str:
    return f"{s // 1000}k" if s >= 1000 else str(s)


def _xaxis(ax, steps: Sequence[int], warmup: int) -> None:
    import math
    ticks = [s for s in steps if s in (0, 2, 8, 32, 128, 512, 2000, 8000, 32000, 143000)]
    ax.set_xticks(_xpos(ticks), [_tick(s) for s in ticks])
    ax.axvspan(_xpos([2])[0] - 1, math.log2(warmup), color=WARM, zorder=0, lw=0)
    ax.set_xlim(-0.3, math.log2(steps[-1]) + 0.3)


def _save(fig, name: str) -> Path:
    """The SVG (the Markdown draft's) in `fig/`, and a PDF in `tex/fig/` (the LaTeX draft's, `to_tex.py`)."""
    FIGDIR.mkdir(exist_ok=True)
    path = FIGDIR / name
    fig.savefig(path, format="svg", metadata={"Date": None, "Creator": None}, bbox_inches="tight")
    PDFDIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PDFDIR / path.with_suffix(".pdf").name, format="pdf", bbox_inches="tight",
                metadata={"CreationDate": None, "ModDate": None, "Creator": None, "Producer": None})
    return path


def _toy(n: int = 40, beta: float = 1.0, dt: float = 0.02, t_end: float = 8.0, seed: int = 0):
    """Figure 6's illustration, not a record: n tokens on S² under the identity-weight dynamics
    ẋᵢ = P_{xᵢ}(Σⱼ softmaxⱼ(β⟨xᵢ, xⱼ⟩) xⱼ) [Geshkovski et al. 2023], Euler steps renormalised to
    the sphere, and E_β along it. Refuses if E_β ever falls (§2.1's monotonicity, the known answer)."""
    import numpy as np
    x = np.random.default_rng(seed).normal(size=(n, 3))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    ts, xs, es = [], [], []
    for i in range(int(round(t_end / dt)) + 1):
        g = x @ x.T
        ts.append(i * dt), xs.append(x.copy()), es.append(np.exp(beta * g).sum() / (2 * beta * n * n))
        w = np.exp(beta * (g - g.max(axis=1, keepdims=True)))
        v = (w / w.sum(axis=1, keepdims=True)) @ x
        v -= (v * x).sum(axis=1, keepdims=True) * x
        x = x + dt * v
        x /= np.linalg.norm(x, axis=1, keepdims=True)
    if min(np.diff(es)) < -1e-12:
        raise Refused("refusing: the toy's E_β fell, so figure 6 would not show §2.1's picture")
    return ts, xs, es


def figures(keys: Dict[str, dict]) -> List[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    k = {n: v["value"] for n, v in keys.items()}
    steps, warmup, x = k["grid.steps"], k["cfg.warmup_steps"], _xpos(k["grid.steps"])
    out = []

    # Figure 1: V by step on the 10 seeds, raw and against each seed's plateau
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharex=True)
    runs = {"0": (k["s0.V"], k["s0.plateau"])}
    runs.update({s: (k["a5.V"][s], k["a5.plateaus"][int(s) - 1]) for s in SEEDS})
    early = {str(s) for s in k["a5.at256"]}
    for s, (v, plat) in sorted(runs.items(), key=lambda r: (r[0] == "0", r[0] in early)):
        col, lw, z = ((SERIES[0], 2.2, 3) if s == "0" else (SERIES[1], 1.4, 2) if s in early
                      else ("#9a9893", 1.0, 1))
        axs[0].plot(x, v, color=col, lw=lw, zorder=z)
        axs[1].plot(x, [y / plat for y in v], color=col, lw=lw, zorder=z)
    axs[1].axhline(0.5, color=INK, lw=0.8, ls=(0, (3, 2)))
    axs[1].text(x[1], 0.53, "half the 1000–4000 plateau", color=MUTED, fontsize=8)
    for ax in axs:
        _xaxis(ax, steps, warmup)
        ax.axvspan(x[steps.index(128)], x[steps.index(512)], color=SERIES[0], alpha=0.08, lw=0)
        ax.set_xlabel("training step (log scale)")
    axs[0].set_ylabel("V, layer-to-layer drops in E₁")
    axs[1].set_ylabel("V / plateau median")
    from matplotlib.lines import Line2D
    axs[0].legend([Line2D([], [], color=SERIES[0], lw=2.2), Line2D([], [], color=SERIES[1], lw=1.4),
                   Line2D([], [], color="#9a9893", lw=1.0)],
                  ["seed 0", f"seeds {_and(k['a5.at256'])} (dated {_num(256)})",
                   f"seeds {_and([int(s) for s in SEEDS if int(s) not in k['a5.at256']])}"],
                  loc="upper left", fontsize=8)
    out.append(_save(fig, "fig1_break.svg"))
    plt.close(fig)

    # Figure 2: A3's rows on seed 0, one lane each, with the centred cloud (unit 3) beside the 1000 tie
    lanes = dict(k["a3.lanes"], E1c=k["c3s.s0_lane"])
    rows = list(A3_ROWS[:-1]) + ["E1c", A3_ROWS[-1]]
    fig, axs = plt.subplots(len(rows), 1, figsize=(7.2, 0.62 * len(rows) + 0.6), sharex=True)
    for ax, r in zip(axs, rows):
        lane = lanes[r]
        ax.plot(x, lane["y"], color={"E10": SERIES[2], "E1c": SERIES[1]}.get(r, SERIES[0]), lw=1.4)
        if lane["step"] is not None:
            ax.plot([x[steps.index(lane["step"])]], [lane["y"][steps.index(lane["step"])]], "o",
                    ms=5, color=INK, zorder=4)
        ax.set_yticks([0, 1])
        ax.set_ylim(max(LANE_FLOOR, min(-0.25, min(lane["y"]) - 0.1)), max(1.35, max(lane["y"]) + 0.1))
        ax.grid(axis="x", visible=True)
        ax.text(1.01, 0.5, f"{r}  {_num(lane['step'])}", transform=ax.transAxes, va="center",
                fontsize=8, color=INK)
        _xaxis(ax, steps, warmup)
    axs[-1].set_xlabel("training step (log scale); dot: the row's dated step; shaded: the LR warmup")
    out.append(_save(fig, "fig2_timeline.svg"))
    plt.close(fig)

    # Figure 3: S2's R1 cells and G3′ against their 40 random edits, base V beside
    panels = (("s2.a", "a: symmetric part"), ("s2.b", "b: rotation removed"),
              ("s2.g3p", "every head's step-128 OV map"))
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for ax, (key, title) in zip(axs, panels):
        cells = k[key]
        st = [int(s) for s in S2_STEPS if s in cells]
        xs = [S2_STEPS.index(str(s)) for s in st]          # evenly spaced: the cells, not the axis
        base = [k["s0.V"][steps.index(s)] for s in st]
        ax.plot(xs, base, color="#9a9893", lw=1.0, marker="o", ms=3, label="unedited")
        for xi, s in zip(xs, st):
            c = cells[str(s)]
            ax.plot([xi, xi], [c["min"], c["max"]], color=SERIES[1], lw=3, alpha=0.45,
                    solid_capstyle="round")
        ax.plot(xs, [cells[str(s)]["value"] for s in st], color=SERIES[0], marker="o", ms=4, lw=1.4,
                label="edited")
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")
        ax.set_xticks(xs, [_tick(s) for s in st], fontsize=7.5)
        ax.set_xlim(-0.5, len(S2_STEPS) - 0.5)
        ax.set_xlabel("step")
    axs[0].set_ylabel("V")
    from matplotlib.lines import Line2D
    axs[0].legend([Line2D([], [], color=SERIES[0], marker="o", ms=4), Line2D([], [], color="#9a9893", marker="o", ms=3),
                   Line2D([], [], color=SERIES[1], lw=3, alpha=0.45)],
                  ["edited", "unedited", "40 random edits of the same size (range)"],
                  loc="upper center", bbox_to_anchor=(0.5, -0.02), bbox_transform=fig.transFigure,
                  ncol=3, fontsize=8)
    out.append(_save(fig, "fig3_ov.svg"))
    plt.close(fig)

    # Figure 4: the other schedules (§7): Pythia 70m / 160m against seed 0, and GPT-2 small's E₁
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax = axs[0]
    ax.plot(x, [v / k["s0.plateau"] for v in k["s0.V"]], color=SERIES[0], lw=2.0, label="410m, seed 0")
    for (size, col) in (("70m", SERIES[1]), ("160m", SERIES[2])):
        r = k["c3b.V"][size]
        ax.plot(x, [v / r["pu"] for v in r["u"]], color=col, lw=1.4, label=f"{size}, E₁")
        ax.plot(x, [v / r["pc"] for v in r["c"]], color=col, lw=1.2, ls=(0, (3, 2)), label=f"{size}, centred")
    ax.axhline(0.5, color=INK, lw=0.8, ls=(0, (1, 2)))
    _xaxis(ax, steps, warmup)
    ax.set_xlabel("training step (log scale)")
    ax.set_ylabel("V / plateau median")
    ax.legend(loc="upper left", fontsize=7)
    ax = axs[1]
    g = k["c3c.grid"]
    gx = _xpos(g)
    for lo_hi, col in ((k["c3c.pred"]["cumulative"], SERIES[1]), (k["c3c.pred"]["step"], SERIES[0])):
        ax.axvspan(*_xpos(lo_hi), color=col, alpha=0.10, lw=0)
    for i, s in enumerate(C3C_SEEDS):          # unit 5b (R8): over each seed's frozen plateau
        ax.plot(gx, [v / k["c3c.plateaus"][i] for v in k["c3c.Vu"][s]], color="#6f6d68", lw=1.0)
    for ys in k["c3c.Vc_med"].values():
        ax.plot(gx, ys, color=SERIES[1], lw=1.0, ls=(0, (3, 2)))
    lr = k["gpt2.lr_frac"]
    ax.plot(_xpos([t for t, _ in lr]), [f for _, f in lr], color=SERIES[2], lw=1.2)
    ax.axhline(0.5, color=INK, lw=0.8, ls=(0, (1, 2)))
    ticks = [s for s in g if s in (0, 20, 100, 350, 1000, 4000, 16000)]
    ax.set_xticks(_xpos(ticks), [_tick(s) for s in ticks])
    ax.set_xlim(-0.3, _xpos([g[-1]])[0] + 0.3)
    ax.text(_xpos([k["c3c.pred"]["cumulative"][0]])[0], ax.get_ylim()[1] * 0.92, "cumulative", fontsize=7, color=MUTED)
    ax.text(_xpos([k["c3c.pred"]["step"][0]])[0], ax.get_ylim()[1] * 0.80, "step", fontsize=7, color=MUTED)
    ax.legend([Line2D([], [], color="#6f6d68", lw=1.0), Line2D([], [], color=SERIES[1], lw=1.0, ls=(0, (3, 2))),
               Line2D([], [], color=SERIES[2], lw=1.2)],
              ["E₁, each seed", "centred, each tolerance (seed median)", "learning rate / peak"],
              loc="center left", bbox_to_anchor=(0.0, 0.62), fontsize=6.5)
    ax.set_xlabel("GPT-2 small training step (log scale)")
    ax.set_ylabel("V / plateau median; LR / peak")
    out.append(_save(fig, "fig4_schedules.svg"))
    plt.close(fig)

    # Figure 5 (appendix C; unit 5b, R2 and R7): where the drops sit, and E₁ by depth
    from matplotlib.colors import LinearSegmentedColormap
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.2, 1], "wspace": 0.5})
    ax = axs[0]
    seq = LinearSegmentedColormap.from_list("seq", ["#ffffff", SERIES[0], "#0d2f5c"])
    im = ax.imshow(k["rd.map"], aspect="auto", cmap=seq, vmin=0, vmax=70, interpolation="nearest",
                   extent=(-0.5, len(steps) - 0.5, len(k["rd.map"]) + 0.5, 0.5))
    shown = [s for s in steps if s in (0, 8, 128, 512, 2000, 8000, 32000, 143000)]
    ax.set_xticks([steps.index(s) for s in shown], [_tick(s) for s in shown], fontsize=7.5)
    ax.set_yticks([1, 6, 12, 18, 24])
    ax.grid(False)
    ax.set_xlabel("training step (grid order)")
    ax.set_ylabel("transition (1 = embeddings → block 0)")
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label("drops, of 70", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    ax = axs[1]
    ramp = ("#9cc3ee", "#5a9be0", SERIES[0], "#0d2f5c")    # one hue, light to dark with the step
    depth = k["rd.depth"]
    states = list(range(len(depth["0"]["128"])))
    for col, st in zip(ramp, ("128", "512", "1000", "143000")):
        others = [depth[s][st] for s in depth if s != "0"]
        ax.fill_between(states, [min(c) for c in zip(*others)], [max(c) for c in zip(*others)],
                        color=col, alpha=0.15, lw=0)
        ax.plot(states, depth["0"][st], color=col, lw=1.6, label=f"step {_tick(int(st))}")
    ax.set_xlabel("state (0 = embeddings)")
    ax.set_ylabel("E₁, mean over prompts")
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.legend(loc="upper left", fontsize=7)
    out.append(_save(fig, "fig5_count.svg"))
    plt.close(fig)

    # Figure 6 (§2.1; an illustration from `_toy`, no record): the identity-weight picture
    import numpy as np
    ts, xs, es = _toy()
    fig = plt.figure(figsize=(7.2, 2.3))
    snaps = (0.0, 2.0, 3.5)
    for j, t in enumerate(snaps):
        ax = fig.add_axes([0.01 + 0.19 * j, 0.08, 0.18, 0.80])
        p = xs[min(range(len(ts)), key=lambda i: abs(ts[i] - t))]
        ax.add_patch(plt.Circle((0, 0), 1, fill=False, color=MUTED, lw=0.8))
        front = p[:, 2] >= 0
        ax.scatter(p[front, 0], p[front, 1], s=12, color=SERIES[0], zorder=3, lw=0)
        ax.scatter(p[~front, 0], p[~front, 1], s=12, facecolor="none", edgecolor=SERIES[0], lw=0.7, zorder=2)
        ax.set_xlim(-1.08, 1.08), ax.set_ylim(-1.08, 1.08), ax.set_aspect("equal"), ax.axis("off")
        ax.set_title(f"depth t = {t:g}", fontsize=8.5, color=INK)
    ax = fig.add_axes([0.66, 0.2, 0.32, 0.68])
    ax.plot(ts, es, color=SERIES[0], lw=1.6)
    for t in snaps:
        ax.axvline(t, color=RULE, lw=0.8, zorder=0)
    ax.set_xlabel("depth t (layers, read as time)")
    ax.set_ylabel("E₁")
    out.append(_save(fig, "fig6_picture.svg"))
    plt.close(fig)

    # Figure 7 (§4.1; units 3 and 3s): the two events on the ten seeds, uncentred and centred
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    ser, plat = k["f7.series"], k["f7.plateaus"]
    for s in sorted(ser, key=lambda s: s == "0"):
        col, lw, z = (INK, 2.0, 3) if s == "0" else ("#9a9893", 1.0, 1)
        for ax, part, pi in ((axs[0], "u", 0), (axs[1], "c", 1)):
            ax.plot(x, [v / plat[s][pi] for v in ser[s][part]], color=col if s == "0" else
                    (SERIES[0] if part == "u" else SERIES[1]), lw=lw, alpha=1 if s == "0" else 0.55, zorder=z)
    for ax, title in zip(axs, ("E₁ as read (uncentred)", "each prompt's mean token removed (centred, τ = 10⁻⁴)")):
        _xaxis(ax, steps, warmup)
        ax.axhline(0.5, color=INK, lw=0.8, ls=(0, (3, 2)))
        ax.axvline(x[steps.index(512)], color=SERIES[0], lw=0.8, ls=(0, (1, 2)))
        ax.axvline(x[steps.index(1000)], color=SERIES[1], lw=0.8, ls=(0, (1, 2)))
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")
        ax.set_xlabel("training step (log scale)")
    axs[0].set_ylabel("V / plateau median")
    for ax, col in zip(axs, SERIES[:2]):
        ax.legend([Line2D([], [], color=INK, lw=2.0), Line2D([], [], color=col, lw=1.0, alpha=0.55)],
                  ["seed 0", "seeds 1–9"], loc="upper left", fontsize=7.5)
    out.append(_save(fig, "fig7_events.svg"))
    plt.close(fig)

    # Figure 8 (§2.1, appendix C; unit 5b): E₁ and its mean term by depth, and how often they move together
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.2, 1], "wspace": 0.35})
    ax = axs[0]
    for col, st in ((SERIES[0], "512"), ("#0d2f5c", "1000")):
        e1, m2 = k["rd.depth"]["0"][st], k["f8.mean_depth"][st]
        mterm = [0.5 + 0.5 * v for v in m2]
        states = list(range(len(e1)))
        ax.plot(states, e1, color=col, lw=1.6, label=f"E₁, step {_tick(int(st))}")
        ax.plot(states, mterm, color=col, lw=1.2, ls=(0, (3, 2)), label=f"½ + ½‖m‖², step {_tick(int(st))}")
        falls = [i + 1 for i in range(len(e1) - 1) if e1[i + 1] < e1[i]]
        ax.plot(falls, [e1[i] for i in falls], "v", color=SERIES[1], ms=4, zorder=4)
    ax.plot([], [], "v", color=SERIES[1], ms=4, label="a drop in E₁")
    ax.set_xlabel("state (0 = embeddings)")
    ax.set_ylabel("mean over the 7 prompts")
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.legend(loc="upper left", fontsize=6.5, ncol=1)
    ax = axs[1]
    sd = k["f8.same_dir"]
    ax.plot(x, [sd[str(s)] for s in steps], color=SERIES[0], marker="o", ms=3, lw=1.4)
    _xaxis(ax, steps, warmup)
    ax.set_xticks(_xpos([0, 8, 128, 2000, 32000]), [_tick(s) for s in (0, 8, 128, 2000, 32000)])
    ax.set_ylim(0.9, 1.005)
    ax.set_xlabel("training step (log scale)")
    ax.set_ylabel("share of transitions where E₁\nand ‖m‖² move the same way")
    out.append(_save(fig, "fig8_mean.svg"))
    plt.close(fig)

    # Figure 9 (§4.1; C5 unit 1): the massive-activation coordinates arrive long after both events
    fig, ax = plt.subplots(figsize=(4.8, 2.8))
    for s in range(10):
        ax.plot(x, k["f9.ratio"][str(s)], color=INK if s == 0 else "#9a9893", lw=2.0 if s == 0 else 1.0,
                zorder=3 if s == 0 else 1)
    ax.set_yscale("log")
    ax.axhline(k["f9.r_min"], color=SERIES[1], lw=0.9, ls=(0, (3, 2)))
    ax.text(x[1], k["f9.r_min"] * 1.15, f"{_num(k['f9.r_min'])}×, the set's threshold", fontsize=7.5, color=MUTED)
    _xaxis(ax, steps, warmup)
    ax.axvspan(x[steps.index(128)], x[steps.index(1000)], color=SERIES[0], alpha=0.08, lw=0)
    ax.set_xlabel("training step (log scale); blue band: 128–1000")
    ax.set_ylabel("largest coordinate of the set,\nover the median coordinate's")
    ax.legend([Line2D([], [], color=INK, lw=2.0), Line2D([], [], color="#9a9893", lw=1.0)],
              ["seed 0", "seeds 1–9"], loc="upper left", fontsize=7.5)
    out.append(_save(fig, "fig9_massive.svg"))
    plt.close(fig)

    # Figure 10 (§4.1; C5 unit 2): how many coordinates hold half of ‖m‖², against a random basis
    fig, ax = plt.subplots(figsize=(4.8, 2.8))
    lev, rot = k["f10.level"], k["f10.rotated"]
    lo, hi = [min(c) for c in zip(*rot.values())], [max(c) for c in zip(*rot.values())]
    ax.fill_between(x, lo, hi, color="#9a9893", alpha=0.35, lw=0, label="the same means, random bases (range)")
    for edge in (lo, hi):           # drawn over the seeds' lines, which cover the band at 0–4000
        ax.plot(x, edge, color=MUTED, lw=0.9, ls=(0, (2, 1.5)), zorder=4)
    for s in sorted(lev, key=lambda s: s == "0"):
        ax.plot(x, lev[s], color=INK if s == "0" else SERIES[0], lw=2.0 if s == "0" else 1.0,
                alpha=1 if s == "0" else 0.6, zorder=3 if s == "0" else 2)
    ax.plot([], [], color=INK, lw=2.0, label="seed 0, the model's coordinates")
    ax.plot([], [], color=SERIES[0], lw=1.0, label="seeds 1–9")
    ax.set_yscale("log")
    _xaxis(ax, steps, warmup)
    ax.axvspan(x[steps.index(128)], x[steps.index(1000)], color=SERIES[0], alpha=0.08, lw=0)
    ax.set_xlabel("training step (log scale); blue band: 128–1000")
    ax.set_ylabel("coordinates holding half of ‖m‖²\n(median over states, of 1024)")
    ax.legend(loc="lower left", fontsize=7)
    out.append(_save(fig, "fig10_level.svg"))
    plt.close(fig)
    return out


S1_LABELS = {"qk_query": "query", "qk_key": "key", "ov_write": "OV write", "ov_cplx": "OV complex",
             "ov_read": "OV read", "ov_neg": "OV negative", "ov_pos": "OV positive"}


def row_panels(keys: Dict[str, dict]) -> List[Path]:
    """Appendix D: figure 5's lanes one at a time, with the locator's two lines (the reference, 1,
    and half of it, not drawn for the rows dated at their minimum) and the reference step ringed where
    the row has one (`fig/paper/figD_<row>.pdf`)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    k = {n: v["value"] for n, v in keys.items()}
    steps, warmup, x = k["grid.steps"], k["cfg.warmup_steps"], _xpos(k["grid.steps"])
    lanes = dict(k["a3.lanes"], E1c=k["c3s.s0_lane"])
    PAPERFIG.mkdir(parents=True, exist_ok=True)
    out = []
    for r in list(A3_ROWS[:-1]) + ["E1c", A3_ROWS[-1]]:
        lane = lanes[r]
        fig, ax = plt.subplots(figsize=(4.8, 1.7))
        ax.axhline(1.0, color=MUTED, lw=0.8)
        if r not in ("E6u", "E6b"):                     # dated at the minimum, not the half-point
            ax.axhline(0.5, color=INK, lw=0.8, ls=(0, (3, 2)))
        ax.plot(x, lane["y"], color={"E10": SERIES[2], "E1c": SERIES[1]}.get(r, SERIES[0]), lw=1.4)
        if r in k["a3.ref_step"]:
            i = steps.index(k["a3.ref_step"][r])
            ax.plot([x[i]], [lane["y"][i]], "o", ms=7, mfc="none", mec=MUTED, mew=1.0, zorder=4)
        if lane["step"] is not None:
            i = steps.index(lane["step"])
            ax.plot([x[i]], [lane["y"][i]], "o", ms=5, color=INK, zorder=5)
        ax.set_ylim(max(LANE_FLOOR, min(-0.25, min(lane["y"]) - 0.1)), max(1.35, max(lane["y"]) + 0.1))
        ax.set_yticks([0, 0.5, 1])
        ax.grid(axis="x", visible=True)
        _xaxis(ax, steps, warmup)
        ax.set_ylabel("share of change", fontsize=8)
        ax.set_title(f"{r}, dated {_num(lane['step'])}", fontsize=9, loc="left")
        path = PAPERFIG / f"figD_{r}.pdf"
        fig.savefig(path, format="pdf", bbox_inches="tight",
                    metadata={"CreationDate": None, "ModDate": None, "Creator": None, "Producer": None})
        plt.close(fig)
        out.append(path)
    return out


def paper_figures(keys: Dict[str, dict]) -> List[Path]:
    """Figure 11 (appendix A; the referee's m25): ρ by family and step, S1's records; figure 12, the
    energy ridgeline (`ridge_figure`); and appendix D's row panels (`row_panels`)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    k = {n: v["value"] for n, v in keys.items()}
    steps = [int(s) for s in S1_STEPS]
    x = _xpos(steps)
    rho = {f: [dict(k["s1.rho_qk"][s], **k["s1.rho_ov"][s])[f] for s in S1_STEPS] for f in S1_FAMILIES}
    fig, ax = plt.subplots(figsize=(4.8, 2.8))
    colors = dict(zip(S1_FAMILIES, (SERIES[0], SERIES[0], SERIES[1], SERIES[1], SERIES[2], SERIES[2], INK)))
    dashed = {"qk_key", "ov_cplx", "ov_neg"}
    for f in S1_FAMILIES:
        ax.plot(x, rho[f], color=colors[f], lw=1.2, ls=(0, (3, 2)) if f in dashed else "-", marker="o", ms=2.5,
                label=S1_LABELS[f])
    ax.axhline(1.0, color=MUTED, lw=0.8)
    ax.axvspan(x[0], _xpos([k["cfg.warmup_steps"]])[0], color=WARM, lw=0, zorder=0)
    shown = (0, 128, 512, 2000, 4000, 143000)
    ax.set_xticks(_xpos(shown), [_tick(s) for s in shown], fontsize=7)
    ax.set_xlabel("training step (log scale); shaded: the warmup")
    ax.set_ylabel("ρ = PR / PR₀ (1: the Haar null)")
    ax.legend(loc="lower left", fontsize=6.5, ncol=2)
    PAPERFIG.mkdir(parents=True, exist_ok=True)
    path = PAPERFIG / "fig11_rho.pdf"
    fig.savefig(path, format="pdf", bbox_inches="tight",
                metadata={"CreationDate": None, "ModDate": None, "Creator": None, "Producer": None})
    plt.close(fig)
    return [path, ridge_figure(keys)] + row_panels(keys) + [grid_figure(keys)]


RIDGE_AMP = 2.4      # a ridge's height, in rows; at 3.4 step 16 hid 69 % of step 8 (/challenge-pr on #280, 1)


def ridge_hidden(e1: Sequence[Sequence[float]], amp: float, per_seg: int = 20) -> List[float]:
    """Each ridge's share of sampled points that a ridge in front of it (a later step, drawn over it
    with an opaque fill) covers, at height `amp` rows on one scale; figure 12 refuses above 0."""
    lo, hi, n, m = min(min(e) for e in e1), max(max(e) for e in e1), len(e1), len(e1[0])
    xs = [i / per_seg for i in range((m - 1) * per_seg + 1)]

    def y(si, x):
        j = min(int(x), m - 2)
        e = e1[si][j] + (e1[si][j + 1] - e1[si][j]) * (x - j)
        return n - 1 - si + (e - lo) / (hi - lo) * amp

    return [sum(any(y(sj, x) > y(si, x) for sj in range(si + 1, n)) for x in xs) / len(xs) for si in range(n)]


def ridge_figure(keys: Dict[str, dict]) -> Path:
    """Figure 12 (the user's, 2026-10-28; `c2_ridge.py`): left, the identity-weight flow from step 0's
    embeddings, both masks, with the model at step 0 beside; right, seed 0's E₁ (mean over the prompts)
    against depth at every step on one height scale, step 0 at the back, drawn in the drop colour where
    that mean itself drops by A5's rule; V (each prompt's drops, summed) at the right. Refuses if a
    ridge is covered by one in front of it."""
    import math
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    _style(plt)
    k = {n: v["value"] for n, v in keys.items()}
    steps, e1, falls, v = k["grid.steps"], k["ridge.e1"], k["ridge.mean_drops"], k["ridge.V"]
    n, states = len(steps), list(range(len(e1[0])))
    hidden = ridge_hidden(e1, RIDGE_AMP)
    if max(hidden) > 0:
        raise Refused(f"refusing: figure 12 hides {max(hidden):.0%} of step {steps[hidden.index(max(hidden))]}'s "
                      f"ridge at height {RIDGE_AMP}")
    fig = plt.figure(figsize=(7.2, 4.6))

    ax = fig.add_axes([0.07, 0.47, 0.25, 0.45])
    beta = k["ridge.ident_beta"]
    ceiling = math.exp(beta) / (2 * beta)            # E_β of one point
    curves = (k["ridge.ident_full"], k["ridge.ident_causal"], e1[0])
    ax.axhline(ceiling, color=MUTED, lw=0.8, ls=(0, (1, 2)))
    ax.text(0.3, ceiling - 0.02, "exp(β) / 2β: one point", ha="left", va="top", fontsize=7, color=MUTED)
    ax.plot(states, curves[0], color=SERIES[2], lw=1.6, label="identity, full mask")
    ax.plot(states, curves[1], color=SERIES[2], lw=1.2, ls=(0, (3, 2)), label="identity, causal mask")
    ax.plot(states, curves[2], color=INK, lw=1.0, label="the model at step 0")
    t_end = k["ridge.ident_T"]
    ax.set_xticks([0, 12, 24], ["0", f"{t_end / 2:g}", f"{t_end:g}"])
    ax.set_xlabel("t, read at 25 equal times\n(the model: state 0–24)", fontsize=8)
    ax.set_ylabel(f"E at β = {beta:g}, mean over the prompts")
    ax.set_ylim(min(min(c) for c in curves) - 0.07, max(ceiling, max(max(c) for c in curves)) + 0.06)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.045, 0.30), fontsize=7)
    ax.set_title("Q = K = V = I, from step 0's embeddings", fontsize=8.5, loc="left", color=INK)

    ax = fig.add_axes([0.42, 0.06, 0.50, 0.90])
    lo, hi, amp = min(min(e) for e in e1), max(max(e) for e in e1), RIDGE_AMP
    for si in range(n):
        base = n - 1 - si
        y = [base + (e - lo) / (hi - lo) * amp for e in e1[si]]
        z = 2 * si + 2
        ax.fill_between(states, base, y, color="white", lw=0, zorder=z)
        ax.fill_between(states, base, y, color=SERIES[0], alpha=0.04 + 0.10 * si / (n - 1), lw=0, zorder=z)
        ax.plot([states[0], states[-1]], [base, base], color=RULE, lw=0.6, zorder=z)
        segs = [[(t, y[t]), (t + 1, y[t + 1])] for t in range(len(y) - 1)]
        ax.add_collection(LineCollection([s for s, f in zip(segs, falls[si]) if not f], colors=INK,
                                         linewidths=1.0, zorder=z + 1))
        ax.add_collection(LineCollection([s for s, f in zip(segs, falls[si]) if f], colors=SERIES[1],
                                         linewidths=2.0, zorder=z + 1))
        ax.text(-0.7, base, _tick(steps[si]), ha="right", va="center", fontsize=7,
                color=INK if steps[si] <= k["cfg.warmup_steps"] else MUTED)
        ax.text(len(states) - 0.3, base, f"{v[si]}", ha="left", va="center", fontsize=7,
                color=SERIES[1] if v[si] else MUTED)
    last_warm = max(i for i, s in enumerate(steps) if s <= k["cfg.warmup_steps"])
    ax.plot([-3.2, -3.2], [n - 1, n - 1 - last_warm], color=SERIES[0], lw=1.4, clip_on=False)
    ax.text(-3.7, n - 1 - last_warm / 2, "warmup", rotation=90, ha="center", va="center", fontsize=7,
            color=SERIES[0])
    ax.text(-0.7, n - 0.2, "step", ha="right", va="center", fontsize=7, color=MUTED)
    ax.text(len(states) - 0.3, n - 0.2, "V", ha="left", va="center", fontsize=7, color=MUTED)
    ax.legend([Line2D([], [], color=INK, lw=1.0), Line2D([], [], color=SERIES[1], lw=2.0)],
              ["E₁, mean over the prompts", "where that mean drops (A5's rule)"], loc="upper right",
              bbox_to_anchor=(1.0, 1.0), fontsize=7)
    ax.set_xlim(0, len(states) - 1)
    ax.set_ylim(-0.4, n - 1 + amp + 1.2)
    ax.set_xticks([0, 4, 8, 12, 16, 20, 24], ["emb", "4", "8", "12", "16", "20", "24"])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_axisbelow(True)
    ax.set_xlabel("state (0 = embeddings)")
    PAPERFIG.mkdir(parents=True, exist_ok=True)
    path = PAPERFIG / "fig12_ridge.pdf"
    fig.savefig(path, format="pdf", bbox_inches="tight",
                metadata={"CreationDate": None, "ModDate": None, "Creator": None, "Producer": None})
    plt.close(fig)
    return path


def grid_figure(keys: Dict[str, dict]) -> Path:
    """Figure 13 (the user's, 2026-10-29): effective rank, mass near 1, energy change and E2 per
    block (Blocked 116″, the user's, 2026-12-10; before it the share of repulsive OV directions,
    116′ (b)) by depth and step on seed 0, means over the 7 prompts (E2 is the weights', the median
    over each block's heads; `c2_grid.py`), into `fig/paper/fig13_grid.pdf`."""
    import math

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap, LogNorm, SymLogNorm, TwoSlopeNorm
    _style(plt)
    k = {n: v["value"] for n, v in keys.items()}
    steps, warmup = k["lxs.steps"], k["cfg.warmup_steps"]
    seq = LinearSegmentedColormap.from_list("seq", ["#ffffff", SERIES[0], "#0d2f5c"])
    div = LinearSegmentedColormap.from_list("div", ["#8a3510", SERIES[1], "#f2f1ee", SERIES[0], "#0d2f5c"])
    de_lim = max(abs(np.min(k["lxs.de"])), np.max(k["lxs.de"]))
    fr_lim = float(np.max(np.abs(np.asarray(k["lxs.e2_block"], float) - 0.5)))
    panels = (
        ("effective rank of the unit tokens", "lxs.eff_rank", seq, LogNorm(), "state", 0),
        ("mass near 1 (share of pairs with cosine > 0.9)", "lxs.mass", seq, LogNorm(), "state", 0),
        ("energy change ΔE₁ / E₁, prompt mean", "lxs.de", div,
         SymLogNorm(linthresh=1e-3, vmin=-de_lim, vmax=de_lim, base=10), "transition t", 1),
        ("OV: E2, heads' attractive energy share (median per block)", "lxs.e2_block", div,
         TwoSlopeNorm(0.5, 0.5 - fr_lim, 0.5 + fr_lim), "block", 0),
    )
    i0 = steps.index(1000)
    x_warm = i0 + (math.log(warmup) - math.log(1000)) / (math.log(steps[i0 + 1]) - math.log(1000))
    shown = [s for s in steps if s in (0, 8, 128, 512, 2000, 8000, 32000, 143000)]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4), gridspec_kw={"hspace": 0.55, "wspace": 0.35})
    for ax, (title, key, cmap, norm, ylab, first) in zip(axs.flat, panels):
        z = np.asarray(k[key], float).T                       # depth × step
        im = ax.imshow(z, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest",
                       extent=(-0.5, len(steps) - 0.5, first + len(z) - 0.5, first - 0.5))
        ax.axvline(x_warm, color=INK, lw=0.8, ls=(0, (3, 2)))
        ax.set_xticks([steps.index(s) for s in shown], [_tick(s) for s in shown], fontsize=7)
        ax.set_yticks([first, 6, 12, 18, first + len(z) - 1])
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(False)
        ax.set_title(title, fontsize=8, loc="left")
        ax.set_ylabel(ylab, fontsize=8)
        cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
        cb.ax.tick_params(labelsize=6.5)
    for ax in axs[1]:
        ax.set_xlabel("training step (grid order); dashed: end of warmup", fontsize=8)
    PAPERFIG.mkdir(parents=True, exist_ok=True)
    path = PAPERFIG / "fig13_grid.pdf"
    fig.savefig(path, format="pdf", bbox_inches="tight",
                metadata={"CreationDate": None, "ModDate": None, "Creator": None, "Producer": None})
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="C2's numbers, draft and figures from their records")
    ap.add_argument("step", choices=("produce", "render", "check", "figures", "paper-figures"))
    ap.add_argument("--reread", action="append", default=[],
                    help="a record id or key whose change has been read (produce only)")
    a = ap.parse_args(argv)
    if a.step == "produce":
        table = produce(a.reread)
        TABLE.write_text(json.dumps(table, indent=1, ensure_ascii=False) + "\n")
        print(f"wrote {TABLE.relative_to(REPO)}: {len(table['keys'])} keys from {len(table['records'])} records")
        return 0
    keys = json.loads(TABLE.read_text())["keys"]
    if a.step in ("figures", "paper-figures"):
        for p in (figures if a.step == "figures" else paper_figures)(keys):
            print(f"wrote {p.relative_to(REPO)}")
        return 0
    text = render(SOURCE.read_text(), keys)
    if a.step == "render":
        DRAFT.write_text(text)
        print(f"wrote {DRAFT.relative_to(REPO)}")
        return 0
    if DRAFT.read_text() != text:
        print(f"{DRAFT.relative_to(REPO)} is not the render of {SOURCE.name} and {TABLE.name}; "
              f"run `python -m trackC_writeup.numbers render`", file=sys.stderr)
        return 1
    print(f"{DRAFT.relative_to(REPO)} matches its render")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
