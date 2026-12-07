"""
trackC_writeup/c8ps1.py — C8′ (s1): weight patching, where the early transient lives
(`design-C8ps1.md`). The early arm A = BKd158_3 (1.58 over 257–272, the third order) and its twin
B = BK_3; hybrids in(G) = B with A's group G, out(G) = A with B's G, at 288, 304, 320, 352; the
energy excess over B re-read on `val`'s first 256. The rules are the pure functions ``spec``,
``shares``, ``r_loc``, ``b_star`` and ``read_rules`` here (tested in `tests/test_trackC_c8ps1.py`).

    export METS_DATA=/run/media/system/WDS_500/Mets/data
    python -m trackC_writeup.c8ps1 ka --out "$METS_DATA/trackC/c8p/<date>-s1"          # GPU ≈ 1 min; checks 1–3
    python -m trackC_writeup.c8ps1 records --out … --partition L M                      # GPU
    python -m trackC_writeup.c8ps1 records --out … --partition b                        # after L: b* from its σ
    python -m trackC_writeup.c8ps1 read --out …                                         # CPU
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence

import numpy as np

from trackA_force.a1a import REPO

DATA = Path(os.environ.get("METS_DATA", "/run/media/system/WDS_500/Mets/data"))
HDD = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8p")
ARM, TWIN = "BKd158_3", "BK_3"
A_ROOT, B_ROOT = HDD / "p" / ARM, HDD / "n2" / TWIN
P_OUT = DATA / "trackC/c8p/2026-12-06-p"          # (p): BKd158_3's records and pinned S
P_READING_SHA = "39d72f9dc72f"
N2_OUT = DATA / "trackC/c8p/2026-12-06-n2"        # (n2): BK_3's records
STATES = (288, 304, 320, 352)                     # offsets 32, 48, 64, 96 from 256: S's states
TAUS = ("9.61e-05", "0.0001", "0.0003")
BAR_TAU = "9.61e-05"
N_LAYERS, N_HEADS, HEAD = 6, 8, 64
KA_N, KA_STATE = 8, 288
THRESH = 0.5
N_BOOT, SEED_BOOT = 2000, 0
PARTITIONS = ("L", "M", "b")
KINDS = ("QK", "OV", "MLP", "LN")
DIRS = ("in", "out")

CONC = "concentrated in {}"
JOINT = "jointly needed"
SPREAD = "spread"
MIXED = "mixed"
CHECK_FAILED = "descriptive (a check failed)"


class C8ps1Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/c8ps1.py").read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- the groups (pure)

_LAYER = re.compile(r"^gpt_neox\.layers\.(\d+)\.(.+)$")


def where(key: str) -> tuple:
    """(block or None, kind) of one parameter; kind 'QKV' for the fused projection (split by rows)."""
    m = _LAYER.match(key)
    if not m:
        if key.startswith(("gpt_neox.embed_in.", "gpt_neox.final_layer_norm.", "embed_out.")):
            return None, "E"
        raise C8ps1Refused(f"unplaced parameter {key}")
    b, rest = int(m.group(1)), m.group(2)
    if rest.startswith("attention.query_key_value."):
        return b, "QKV"
    if rest.startswith("attention.dense."):
        return b, "OV"
    if rest.startswith("mlp."):
        return b, "MLP"
    if rest.startswith(("input_layernorm.", "post_attention_layernorm.")):
        return b, "LN"
    raise C8ps1Refused(f"unplaced parameter {key}")


def qkv_rows(part: str, n_heads: int = N_HEADS, head: int = HEAD) -> np.ndarray:
    """transformers 4.44.2's GPT-NeoX split: per head h, rows 3·head·h + [0, head) q, [head, 2 head) k,
    [2 head, 3 head) v. ``part`` 'QK' or 'OV' (v)."""
    j = np.arange(3 * head * n_heads) % (3 * head)
    return np.flatnonzero(j < 2 * head) if part == "QK" else np.flatnonzero(j >= 2 * head)


def spec(partition: str, keys: Sequence[str], b: Optional[int] = None) -> Dict[str, Dict[str, object]]:
    """{group: {key: rows or None (all)}} for one partition over the parameter names ``keys``."""
    out: Dict[str, Dict[str, object]] = {}

    def put(g, k, rows=None):
        out.setdefault(g, {})[k] = rows
    for k in keys:
        blk, kind = where(k)
        if partition == "L":
            put("E" if blk is None else f"B{blk}", k)
        elif partition in ("M", "b"):
            if partition == "b":
                if b is None:
                    raise C8ps1Refused("partition b needs b*")
                if blk != b:
                    continue
            if kind == "QKV":
                put("QK", k, qkv_rows("QK"))
                put("OV", k, qkv_rows("OV"))
            else:
                put(kind, k)
        else:
            raise C8ps1Refused(f"partition {partition!r}")
    return out


def coverage(sp: Mapping[str, Mapping[str, object]], shapes: Mapping[str, tuple]) -> dict:
    """Every (key, row) of the covered keys in exactly one group: {key: number of rows covered}."""
    cnt: Dict[str, np.ndarray] = {}
    for g in sp.values():
        for k, rows in g.items():
            c = cnt.setdefault(k, np.zeros(shapes[k][0], int))
            if rows is None:
                c += 1
            else:
                c[np.asarray(rows)] += 1
    bad = [k for k, c in cnt.items() if not np.all(c == 1)]
    if bad:
        raise C8ps1Refused(f"groups overlap or leave rows out at {bad[:3]}")
    return {k: int(c.size) for k, c in cnt.items()}


# ---------------------------------------------------------------- the rules (pure)

def ratio_ci(num: np.ndarray, den: np.ndarray, n: int = N_BOOT, seed: int = SEED_BOOT) -> list:
    num, den = np.asarray(num, float), np.asarray(den, float)
    idx = np.random.default_rng(seed).integers(0, len(num), size=(n, len(num)))
    r = num[idx].mean(axis=1) / den[idx].mean(axis=1)
    return [float(x) for x in np.percentile(r, [2.5, 97.5])]


def shares(S_A: Sequence[float], S_in: Mapping[str, Sequence[float]],
           S_out: Mapping[str, Sequence[float]]) -> dict:
    """σ_G = mean S_in / mean S_A, ν_G = 1 − mean S_out / mean S_A, with bootstrap CIs over items."""
    a = np.asarray(S_A, float)
    if a.ndim != 1 or len(a) < 2 or not a.mean() > 0:
        raise C8ps1Refused(f"S_A mean {a.mean() if a.size else None}: no excess to share")
    res = {}
    for g in S_in:
        si, so = np.asarray(S_in[g], float), np.asarray(S_out[g], float)
        if si.shape != a.shape or so.shape != a.shape:
            raise C8ps1Refused(f"{g}: item counts differ")
        lo, hi = ratio_ci(so, a)
        res[g] = {"sigma": float(si.mean() / a.mean()), "sigma_ci": ratio_ci(si, a),
                  "nu": float(1 - so.mean() / a.mean()), "nu_ci": [1 - hi, 1 - lo]}
    return res


def r_loc(sh: Mapping[str, Mapping[str, float]], ok: bool) -> str:
    if not ok:
        return CHECK_FAILED
    both = [g for g, v in sh.items() if v["sigma"] >= THRESH and v["nu"] >= THRESH]
    if len(both) == 1:
        return CONC.format(both[0])
    if sum(v["nu"] >= THRESH for v in sh.values()) >= 2:
        return JOINT
    if all(v["sigma"] < THRESH and v["nu"] < THRESH for v in sh.values()):
        return SPREAD
    return MIXED


def marginal(sh: Mapping[str, Mapping[str, object]]) -> list:
    return sorted(g for g, v in sh.items()
                  if v["sigma_ci"][0] < THRESH <= v["sigma_ci"][1] or v["nu_ci"][0] < THRESH <= v["nu_ci"][1])


def b_star(sh_L: Mapping[str, Mapping[str, float]]) -> int:
    """The P_L block with the largest σ (ties: the lower index); E never."""
    blocks = sorted((int(g[1:]) for g in sh_L if g.startswith("B")))
    if blocks != list(range(N_LAYERS)):
        raise C8ps1Refused(f"P_L's blocks {blocks}")
    return max(blocks, key=lambda i: (sh_L[f"B{i}"]["sigma"], -i))


def read_rules(S_A: Mapping[str, Sequence[float]], S_in: Mapping[str, Mapping[str, Sequence[float]]],
               S_out: Mapping[str, Mapping[str, Sequence[float]]], ok: bool, taus=TAUS) -> dict:
    """One partition: shares at every τ, R_loc at BAR_TAU."""
    if tuple(taus) != TAUS:
        raise C8ps1Refused(f"τ {tuple(taus)}")
    if set(S_in) != set(TAUS) or set(S_out) != set(TAUS) or set(S_A) != set(TAUS):
        raise C8ps1Refused("τ keys differ")
    sh = {k: shares(S_A[k], S_in[k], S_out[k]) for k in taus}
    b = sh[BAR_TAU]
    return {"shares": sh, "R_loc": r_loc(b, ok), "marginal": marginal(b),
            "sum_sigma": {k: float(sum(v["sigma"] for v in sh[k].values())) for k in taus},
            "sum_nu": {k: float(sum(v["nu"] for v in sh[k].values())) for k in taus}}


# ---------------------------------------------------------------- counts

def outside_vio(e1c: Sequence[float], tau: str) -> np.ndarray:
    """Per transition 0/1, violated and outside C4's end set (the columns `c8pk_rules.outside_count` keeps)."""
    from core.metrics import energy_violation_severity
    from trackC_writeup import c8pk_rules as pk
    vio = np.zeros(len(e1c) - 1, int)
    for layer in energy_violation_severity(list(e1c), rel_tol=float(tau))["violation_layers"]:
        vio[layer - 1] = 1
    vio[[t for t in range(len(vio)) if t in pk.rl.END_SET]] = 0
    return vio


def count_of(e1c: Sequence[float], tau: str) -> int:
    from trackC_writeup import c8pk_rules as pk
    vio = np.zeros((1, len(e1c) - 1), int)
    from core.metrics import energy_violation_severity
    for layer in energy_violation_severity(list(e1c), rel_tol=float(tau))["violation_layers"]:
        vio[0, layer - 1] = 1
    return int(pk.outside_count(vio)[0])


# ---------------------------------------------------------------- the model side

def _items():
    from trackC_writeup import c8pn2 as n2
    return n2._items()


def stored(arm: str, s: int, key: str) -> dict:
    from trackC_writeup import c8pn2 as n2
    base = P_OUT if arm == ARM else N2_OUT
    return json.loads(n2.rec_path(base, arm, s, key).read_text())


def _sd(root: Path, s: int) -> dict:
    from core import train_guard as tg
    from safetensors.torch import load_file
    tg.check_readable(root, s)
    return load_file(str(root / "ckpt" / f"step{s}" / "model.safetensors"))


def hybrid(base: Mapping, donor: Mapping, group: Mapping[str, object]) -> dict:
    """``base`` with ``group``'s entries (whole tensors, or rows) taken from ``donor``."""
    import torch
    out = dict(base)
    for k, rows in group.items():
        if rows is None:
            out[k] = donor[k]
        else:
            t = base[k].clone()
            r = torch.as_tensor(np.asarray(rows), dtype=torch.long)
            t[r] = donor[k][r]
            out[k] = t
    return out


def _union(sp: Mapping[str, Mapping[str, object]]) -> dict:
    """One group made of every group of a partition (rows united per key; None = all rows)."""
    rows: Dict[str, list] = {}
    for g in sp.values():
        for k, r in g.items():
            rows.setdefault(k, []).append(r)
    return {k: None if any(r is None for r in rs) else np.unique(np.concatenate([np.asarray(r) for r in rs]))
            for k, rs in rows.items()}


def builder_check(A: Mapping, B: Mapping, b: Optional[int] = None) -> dict:
    """Check 1: disjoint, covering groups; in(all) = A, in(none) = B; buffers equal between A and B."""
    import torch
    keys = [k for k in A if k in B]
    if sorted(A) != sorted(B):
        raise C8ps1Refused("A and B hold different parameters")
    pkeys = [k for k in keys if where_safe(k)]
    shapes = {k: tuple(A[k].shape) for k in pkeys}
    res = {}
    for p in ("L", "M") + (("b",) if b is not None else ()):
        sp = spec(p, pkeys, b)
        cov = coverage(sp, shapes)
        want = [k for k in pkeys if p != "b" or where(k)[0] == b]
        if sorted(cov) != sorted(want):
            raise C8ps1Refused(f"partition {p} covers {len(cov)} of {len(want)} parameters")
        allin = hybrid(B, A, _union(sp))
        for k in want:
            if not torch.equal(allin[k], A[k]):
                raise C8ps1Refused(f"partition {p}: in(all) differs from A at {k}")
        res[p] = {"groups": sorted(sp), "params": len(cov)}
    nonp = [k for k in keys if not where_safe(k)]
    for k in nonp:
        if not torch.equal(A[k], B[k]):
            raise C8ps1Refused(f"non-parameter entry {k} differs between A and B")
    return {"partitions": res, "other_entries": nonp}


def where_safe(k: str) -> bool:
    try:
        where(k)
        return True
    except C8ps1Refused:
        return False


def e1c_of(model, tok, device, text: str) -> tuple:
    """(n2)'s forward path (`c8pm.states_text`) and `c2_aniso.state_row`'s e1c, nothing else."""
    import torch
    from core.models import layernorm_to_sphere
    from trackC_writeup import c2_aniso as ca
    from trackC_writeup import c8pm as cm
    hs, ids = cm.states_text(model, tok, text, device)
    e = [float(ca.energy(ca.centred(layernorm_to_sphere(torch.from_numpy(h)).numpy()))) for h in hs]
    return e, hashlib.sha256(str(ids).encode()).hexdigest()[:12]


def _model(device):
    from trackC_writeup import c4_read as cr
    return cr.load_local(A_ROOT / "ckpt" / f"step{KA_STATE}", device)


def _load(model, sd: Mapping) -> None:
    missing, unexpected = model.load_state_dict(dict(sd), strict=False)
    if unexpected or [k for k in missing if where_safe(k)]:
        raise C8ps1Refused(f"load: missing {missing[:3]}, unexpected {unexpected[:3]}")


def _qkv_out(model, tok, device, text: str):
    """Block 0's fused qkv projection output for one text (check 3)."""
    import torch
    got = {}
    h = model.gpt_neox.layers[0].attention.query_key_value.register_forward_hook(
        lambda m, i, o: got.__setitem__("o", o.detach().clone()))
    enc = tok(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        model(**{k: v.to(device) for k, v in enc.items()})
    h.remove()
    return got["o"][0]


def ka(a) -> int:
    from core.records import write_record
    from trackC_writeup import c8pm as cm
    out = Path(a.out).resolve()
    torch, device, tok, cr = cm._setup()
    A, B = _sd(A_ROOT, KA_STATE), _sd(B_ROOT, KA_STATE)
    chk1 = builder_check(A, B, b=0)
    model = _model(device)
    items = _items()[:KA_N]
    rows, t0 = [], time.time()
    for name, sd, arm in (("A", A, ARM), ("B", B, TWIN)):
        _load(model, sd)
        for it in items:
            e, ids = e1c_of(model, tok, device, it.text)
            r = stored(arm, KA_STATE, it.key)
            err = float(np.max(np.abs(np.subtract(e, r["e1c"])) / np.abs(r["e1c"])))
            if ids != r["ids_sha"] or err > cm.KA_RTOL:
                raise C8ps1Refused(f"known answer {arm} {it.key}: ids {ids} vs {r['ids_sha']}, rel err {err:.2e}")
            rows.append({"arm": arm, "item": it.key, "e1c_rel_err": err})
    sec_per_item = (time.time() - t0) / (2 * KA_N)
    keys = [k for k in A if where_safe(k)]
    spM = spec("M", keys)
    text = items[0].text
    q = {}
    for name, sd in (("B", B), ("A", A), ("in_OV", hybrid(B, A, spM["OV"])), ("in_QK", hybrid(B, A, spM["QK"])),
                     ("out_OV", hybrid(A, B, spM["OV"]))):
        _load(model, sd)
        q[name] = _qkv_out(model, tok, device, text)
    qk, v = torch.as_tensor(qkv_rows("QK")).to(device), torch.as_tensor(qkv_rows("OV")).to(device)
    split = {"in_OV_qk_equals_B": bool(torch.equal(q["in_OV"][:, qk], q["B"][:, qk])),
             "in_OV_v_differs_B": not bool(torch.equal(q["in_OV"][:, v], q["B"][:, v])),
             "in_QK_qk_differs_B": not bool(torch.equal(q["in_QK"][:, qk], q["B"][:, qk])),
             "in_QK_v_equals_B": bool(torch.equal(q["in_QK"][:, v], q["B"][:, v])),
             "out_OV_qk_equals_A": bool(torch.equal(q["out_OV"][:, qk], q["A"][:, qk]))}
    if not all(split.values()):
        raise C8ps1Refused(f"check 3, the qkv split: {split}")
    write_record(out / "ka.json", {"code": code_sha(), "state": KA_STATE, "builder": chk1, "rows": rows,
                                   "max_rel_err": max(r["e1c_rel_err"] for r in rows), "split": split,
                                   "sec_per_item": sec_per_item},
                 require=("rows",), allow_constant={"rows": "an exact reproduction gives 0 everywhere",
                                                    "split": "every check is True when it passes"})
    print(json.dumps({"ka": "pass", "max_rel_err": max(r["e1c_rel_err"] for r in rows), "split": split,
                      "sec_per_item": round(sec_per_item, 3),
                      "est_h_L_M": round(sec_per_item * 256 * len(STATES) * 2 * 12 / 3600, 2)}))
    return 0


def _ka_ok(out: Path) -> dict:
    f = out / "ka.json"
    k0 = json.loads(f.read_text()) if f.exists() else {}
    if k0.get("code") != code_sha():
        raise C8ps1Refused("no known answer under this code: run `ka` first")
    return k0


def hyb_path(out: Path, part: str, d: str, g: str, s: int) -> Path:
    return out / "records" / part / f"{d}_{g}" / f"step{s}.json"


def _bstar_from(out: Path) -> int:
    return b_star(partition_read(out, "L", _items(), ok=True)["shares"][BAR_TAU])


def records(a) -> int:
    from trackC_writeup import c8pm as cm
    out = Path(a.out).resolve()
    _ka_ok(out)
    items = _items()
    torch, device, tok, cr = cm._setup()
    model = _model(device)
    first = True
    parts = list(a.partition)
    b = _bstar_from(out) if "b" in parts else None
    for s in STATES:
        A, B = _sd(A_ROOT, s), _sd(B_ROOT, s)
        builder_check(A, B, b=b)
        keys = [k for k in A if where_safe(k)]
        _norms(out, s, A, B, keys)
        for p in parts:
            sp = spec(p, keys, b)
            for g in sorted(sp):
                for d in DIRS:
                    f = hyb_path(out, p, d, g, s)
                    if f.exists():
                        r = json.loads(f.read_text())
                        if r.get("code") != code_sha() or r.get("b_star") != b:
                            raise C8ps1Refused(f"{f}: made under other code or another b*")
                        continue
                    _load(model, hybrid(B, A, sp[g]) if d == "in" else hybrid(A, B, sp[g]))
                    e1c, t0 = {}, time.time()
                    for it in items:
                        e1c[it.key], _ = e1c_of(model, tok, device, it.text)
                    f.parent.mkdir(parents=True, exist_ok=True)
                    tmp = f.with_suffix(".tmp")
                    tmp.write_text(json.dumps({"code": code_sha(), "partition": p, "dir": d, "group": g,
                                               "step": s, "b_star": b, "arm": ARM, "twin": TWIN,
                                               "item_sha": {it.key: it.sha256 for it in items},
                                               "e1c": e1c}) + "\n")  # json-writer: one hybrid's raw e1c, read back by read
                    os.replace(tmp, f)
                    if first:
                        k0 = items[0].key
                        print(f"first hybrid populated: {p} {d}_{g} {s} n {len(e1c)} e1c[{k0}][:3] "
                              f"{[round(x, 6) for x in e1c[k0][:3]]} ({time.time() - t0:.0f} s)", flush=True)
                        first = False
                    else:
                        print(f"{p} {d}_{g} {s} done ({time.time() - t0:.0f} s)", flush=True)
        del A, B
    return 0


def _norms(out: Path, s: int, A: Mapping, B: Mapping, keys: Sequence[str]) -> None:
    """Beside: ‖A_G − B_G‖ and ‖B_G‖ per (block, kind) cell; group norms are sums of squares of cells."""
    f = out / "norms" / f"step{s}.json"
    if f.exists():
        return
    cells: Dict[str, list] = {}
    for k in keys:
        blk, kind = where(k)
        d, bb = (A[k] - B[k]).double(), B[k].double()
        if kind == "QKV":
            for part in ("QK", "OV"):
                r = qkv_rows(part)
                c = cells.setdefault(f"B{blk}.{part}", [0.0, 0.0])
                c[0] += float((d[r] ** 2).sum())
                c[1] += float((bb[r] ** 2).sum())
        else:
            c = cells.setdefault("E" if blk is None else f"B{blk}.{kind}", [0.0, 0.0])
            c[0] += float((d ** 2).sum())
            c[1] += float((bb ** 2).sum())
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"code": code_sha(), "step": s, "sq": cells}) + "\n")  # json-writer: per-cell squared norms


# ---------------------------------------------------------------- read

def base_counts(items) -> dict:
    """count_A, count_B (items, states) at every τ from the stored records, and per-transition vio."""
    res = {}
    for arm in (ARM, TWIN):
        c = {k: np.zeros((len(items), len(STATES)), int) for k in TAUS}
        v = np.zeros((len(items), 6), int)
        for j, it in enumerate(items):
            for i, s in enumerate(STATES):
                r = stored(arm, s, it.key)
                if r.get("item_sha") != it.sha256 or r.get("step") != s or r.get("arm") != arm:
                    raise C8ps1Refused(f"stored record {arm} {s} {it.key}: another item or step")
                for k in TAUS:
                    c[k][j, i] = count_of(r["e1c"], k)
                v[j] += outside_vio(r["e1c"], BAR_TAU)
        res[arm] = {"c": c, "vio": v}
    return res


def hyb_counts(out: Path, part: str, d: str, g: str, items) -> dict:
    c = {k: np.zeros((len(items), len(STATES)), int) for k in TAUS}
    v = np.zeros((len(items), 6), int)
    for i, s in enumerate(STATES):
        f = hyb_path(out, part, d, g, s)
        r = json.loads(f.read_text())
        if r.get("code") != code_sha() or r.get("step") != s:
            raise C8ps1Refused(f"{f}: other code or step")
        for j, it in enumerate(items):
            if r["item_sha"].get(it.key) != it.sha256:
                raise C8ps1Refused(f"{f}: item {it.key} differs")
            for k in TAUS:
                c[k][j, i] = count_of(r["e1c"][it.key], k)
            v[j] += outside_vio(r["e1c"][it.key], BAR_TAU)
    return {"c": c, "vio": v}


def _groups(out: Path, part: str) -> list:
    d = out / "records" / part
    gs = sorted({p.name.split("_", 1)[1] for p in d.iterdir() if p.is_dir()}) if d.exists() else []
    for g in gs:
        for dd in DIRS:
            for s in STATES:
                if not hyb_path(out, part, dd, g, s).exists():
                    raise C8ps1Refused(f"partition {part}: {dd}_{g} at {s} missing")
    return gs


_BASE: dict = {}


def partition_read(out: Path, part: str, items, ok: bool) -> dict:
    key = tuple(it.key for it in items)
    if key not in _BASE:
        _BASE[key] = base_counts(items)
    base = _BASE[key]
    cA, cB = base[ARM]["c"], base[TWIN]["c"]
    S_A = {k: (cA[k] - cB[k]).sum(axis=1).astype(float) for k in TAUS}
    gs = _groups(out, part)
    if not gs:
        raise C8ps1Refused(f"partition {part}: no records")
    S_in, S_out, per_state, trans = {k: {} for k in TAUS}, {k: {} for k in TAUS}, {}, {}
    for g in gs:
        h = {d: hyb_counts(out, part, d, g, items) for d in DIRS}
        for k in TAUS:
            S_in[k][g] = (h["in"]["c"][k] - cB[k]).sum(axis=1).astype(float)
            S_out[k][g] = (h["out"]["c"][k] - cB[k]).sum(axis=1).astype(float)
        a = (cA[BAR_TAU] - cB[BAR_TAU]).mean(axis=0)
        per_state[g] = {"sigma": dict(zip(map(str, STATES), ((h["in"]["c"][BAR_TAU] - cB[BAR_TAU]).mean(axis=0)
                                                               / np.where(a == 0, np.nan, a)).tolist())),
                        "nu": dict(zip(map(str, STATES), (1 - (h["out"]["c"][BAR_TAU] - cB[BAR_TAU]).mean(axis=0)
                                                          / np.where(a == 0, np.nan, a)).tolist()))}
        trans[g] = {d: (h[d]["vio"] - base[TWIN]["vio"]).mean(axis=0).tolist() for d in DIRS}
    res = read_rules(S_A, S_in, S_out, ok)
    res.update(groups=gs, S_A_mean={k: float(S_A[k].mean()) for k in TAUS}, per_state=per_state,
               per_transition={"A": (base[ARM]["vio"] - base[TWIN]["vio"]).mean(axis=0).tolist(), **trans})
    return res


def norms_beside(out: Path) -> dict:
    res = {}
    for s in STATES:
        f = out / "norms" / f"step{s}.json"
        if not f.exists():
            continue
        sq = json.loads(f.read_text())["sq"]
        groups: Dict[str, list] = {}
        for cell, (d2, b2) in sq.items():
            blk, _, kind = cell.partition(".")
            for g in ({blk, kind} if cell != "E" else {"E"}):
                x = groups.setdefault(g, [0.0, 0.0])
                x[0] += d2
                x[1] += b2
        res[str(s)] = {g: {"dist": float(np.sqrt(d2)), "rel": float(np.sqrt(d2 / b2))}
                       for g, (d2, b2) in sorted(groups.items())}
        res[str(s)]["_cells"] = {c: {"dist": float(np.sqrt(d2)), "rel": float(np.sqrt(d2 / b2))}
                                 for c, (d2, b2) in sorted(sq.items())}
    return res


def read(a) -> int:
    from core.records import write_record
    from trackC_writeup import c8po as co
    out = Path(a.out).resolve()
    k0 = _ka_ok(out)
    items = _items()
    pinned = co._pinned(str((P_OUT / "reading.json").relative_to(DATA)), P_READING_SHA)
    base = base_counts(items)
    _BASE[tuple(it.key for it in items)] = base
    S_A = {k: (base[ARM]["c"][k] - base[TWIN]["c"][k]).sum(axis=1).tolist() for k in TAUS}
    s_ok = all(np.array_equal(np.asarray(S_A[k], float), np.asarray(pinned["S"][ARM][k], float)) for k in TAUS)
    ok = bool(s_ok and all(k0["split"].values()) and k0["max_rel_err"] <= 1e-5)
    parts = {p: partition_read(out, p, items, ok) for p in PARTITIONS if (out / "records" / p).exists()}
    bs = b_star(parts["L"]["shares"][BAR_TAU]) if "L" in parts else None
    if "b" in parts:
        made = {json.loads(f.read_text())["b_star"] for f in (out / "records" / "b").rglob("step*.json")}
        if made != {bs}:
            raise C8ps1Refused(f"P_b*'s records were made for b* {made}, the read gives {bs}")
    body = {"design": "trackC_writeup/design-C8ps1.md", "code": code_sha(), "arm": ARM, "twin": TWIN,
            "states": list(STATES), "split": "val", "k": len(items), "gated": list(TAUS),
            "p_reading": P_READING_SHA, "ka_json_sha": hashlib.sha256((out / "ka.json").read_bytes()).hexdigest()[:12],
            "checks": {"S_A_equals_p": bool(s_ok), "split": k0["split"], "ka_max_rel_err": k0["max_rel_err"],
                       "builder": k0["builder"]},
            "pass": ok, "b_star": bs, "partitions": parts, "beside": {"norms": norms_beside(out)}}
    write_record(out / "reading.json", body, require=(("partitions",),),
                 allow_constant={"checks": "every check is True when it passes"})
    print(json.dumps({"pass": ok, "b_star": bs, **{p: {"R_loc": r["R_loc"], "marginal": r["marginal"],
                      "sum_sigma": round(r["sum_sigma"][BAR_TAU], 3), "sum_nu": round(r["sum_nu"][BAR_TAU], 3),
                      "shares": {g: [round(v["sigma"], 3), round(v["nu"], 3)]
                                 for g, v in r["shares"][BAR_TAU].items()}} for p, r in parts.items()}}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="c8ps1")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("ka", "records", "read"):
        q = sub.add_parser(name)
        q.add_argument("--out", required=True)
        if name == "records":
            q.add_argument("--partition", nargs="+", required=True, choices=PARTITIONS)
    a = ap.parse_args(argv)
    return {"ka": ka, "records": records, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
