"""X19a″: the turned OV map's non-normal part (`design-X19p.md` "X19a″", frozen before any output).

    METS_DATA=<main>/data HF_HOME=… python -m trackC_writeup.x19p_nn pass    # CPU, weights only, resumable
    METS_DATA=<main>/data python -m trackC_writeup.x19p_nn gate              # planted maps + the dense known answers
    METS_DATA=<main>/data python -m trackC_writeup.x19p_nn read              # refuses without a passed gate

Per head, on M = O_h V_h (and M~ = O_h V_h Gamma Pi beside): eta = 1 - sum|lambda|^2 / ||M||_F^2 (Henrici's departure
from normality, as a share of the energy), E2_sym = the attractive share of the symmetric part's eigenvalues, E2 (C10's),
and the numerical and spectral abscissae over ||M||_F. Tier 1, description.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from core.records import write_record

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("METS_DATA", REPO / "data"))
OUT = DATA / "trackC" / "x19p" / "2026-12-17-nn"
RUNS = ("pythia-410m", "pythia-160m")
SEED = 20261217
N_BOOT = 5000
SCHUR_TOL = 1e-6                       # placed: eta against the dense complex Schur form (two eigensolvers on an
                                       # ill-conditioned spectrum; the rule's bands are 0.2 and 0.5 apart)
ETA_NIL = 0.99                         # placed: a planted nilpotent's eta (its computed eigenvalues are O(eps^(1/k)))
SYM_TOL = 1e-9                         # placed: the fast symmetric spectrum against eigvalsh, relative
KEYS = ("e2", "eta", "e2_sym", "num_absc", "spec_absc", "e2_eff", "eta_eff", "e2_sym_eff")


class Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/x19p_nn.py").read_bytes()).hexdigest()[:12]


def meas_sha() -> str:
    """The measurement's own code, the shared helpers included (CodeRabbit on #486): a record, the gate and the read
    must all carry this, so a change to the measurement (here or in x19a's helpers) refuses old records; a reader-
    only edit changes `code_sha` and not this."""
    import inspect
    from core import pythia_weights as pw
    from trackC_writeup import x19a
    fns = (e2_from_eigs, fro2, sym_eigs, stats, head_stats, x19a.head_factors, x19a.eff_B, pw.split_qkv_from_layer)
    conf = repr({"keys": KEYS})              # the measurement's configuration too (CodeRabbit on #486, round 2)
    return hashlib.sha256(("\n".join(inspect.getsource(f) for f in fns) + conf).encode()).hexdigest()[:12]


def weights_sha(src: Path) -> str:
    """The checkpoint's contents: sha256 over its config and weight files, in name order (CodeRabbit on #486, round 2:
    equal E2 does not show equal weights; a head rescaled as O R, R⁻¹ V keeps E2 and changes eta)."""
    h = hashlib.sha256()
    files = sorted(p for p in Path(src).iterdir() if p.name == "config.json" or p.suffix in (".safetensors", ".bin"))
    if not any(p.suffix in (".safetensors", ".bin") for p in files):
        raise Refused(f"{src}: no weight file")
    for p in files:
        h.update(p.name.encode())
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- statistics on factors (pure numpy; tested)


def e2_from_eigs(eigs: np.ndarray) -> float:
    """C10's attractive fraction: sum over Re > 0 of |lambda|^2 over the total."""
    tot = float(np.sum(np.abs(eigs) ** 2))
    return float(np.sum(np.abs(eigs[eigs.real > 0.0]) ** 2) / max(tot, 1e-300))


def fro2(O: np.ndarray, V: np.ndarray) -> float:
    """||O V||_F^2 = tr(O^T O V V^T) without forming the d x d map."""
    return float(np.sum((O.T @ O) * (V @ V.T)))


def sym_eigs(O: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Nonzero eigenvalues of S = (O V + V^T O^T) / 2: with W = [O, V^T] = Q R, S = Q (R K R^T) Q^T,
    K = [[0, I], [I, 0]] / 2."""
    k = O.shape[1]
    W = np.hstack([O, V.T])
    _, R = np.linalg.qr(W)
    K = np.zeros((2 * k, 2 * k))
    K[:k, k:] = K[k:, :k] = 0.5 * np.eye(k)
    A = R @ K @ R.T
    return np.linalg.eigvalsh(0.5 * (A + A.T))


def stats(O: np.ndarray, V: np.ndarray) -> Dict[str, float]:
    """eta, E2_sym, E2 and the two abscissae of M = O V (O: d x k, V: k x d)."""
    lam = np.linalg.eigvals(V @ O)
    f2 = fro2(O, V)
    f = np.sqrt(max(f2, 1e-300))
    mu = sym_eigs(O, V)
    s2 = float(np.sum(mu ** 2))
    return {"eta": float(1.0 - np.sum(np.abs(lam) ** 2) / max(f2, 1e-300)),
            "e2_sym": float(np.sum(mu[mu > 0] ** 2) / max(s2, 1e-300)),
            "e2": e2_from_eigs(lam),
            "num_absc": float(mu.max() / f), "spec_absc": float(lam.real.max() / f)}


def eta_dense_schur(M: np.ndarray) -> float:
    from scipy.linalg import schur
    T, _ = schur(M.astype(complex), output="complex")
    return float(np.sum(np.abs(np.triu(T, 1)) ** 2) / np.sum(np.abs(M) ** 2))


def label_eta(lo: float, hi: float) -> str:
    if lo >= 0.5:
        return "strongly non-normal"
    if hi <= 0.2:
        return "near-normal"
    return "partial"


def label_sym(lo: float, hi: float) -> str:
    if hi <= 0.35:
        return "repulsive as a quadratic form"
    if lo >= 0.65:
        return "attractive as a quadratic form"
    if lo >= 0.35 and hi <= 0.65:
        return "indefinite"
    return "not separated"


def reading_of(sym_label: str) -> str:
    if sym_label == "repulsive as a quadratic form":
        return "a repulsive field"
    if sym_label in ("indefinite", "attractive as a quadratic form"):
        return "spectral only"
    return "not separated"


def boot_median_ci(x: np.ndarray, rng, n: int = N_BOOT) -> Tuple[float, float]:
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    m = np.median(x[idx], axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def planted(Q: np.ndarray, rng, nonnormal_share: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Factors of M = Q (-D + N) Q^T, D positive diagonal, N strictly upper Gaussian with ||N||^2 = share * ||M||^2
    (share 0: normal; share 1: D = 0, nilpotent). Returns O, V and the k x k core X."""
    k = Q.shape[1]
    D = np.diag(rng.uniform(0.5, 2.0, k))
    N = np.triu(rng.standard_normal((k, k)), 1)
    if nonnormal_share >= 1.0:
        X = N
    elif nonnormal_share <= 0.0:
        X = -D
    else:
        N *= np.sqrt(nonnormal_share / (1 - nonnormal_share)) * np.linalg.norm(D) / np.linalg.norm(N)
        X = -D + N
    return Q, X @ Q.T, X


# ---------------------------------------------------------------- weights (model I/O)


def _snapshot(run: str, step: int) -> Path:
    from trackC_writeup.c10_u1 import path_of
    return path_of(run, step)


def head_stats(model) -> Dict[str, list]:
    from trackC_writeup.x19a import eff_B, head_factors
    out = {k: [] for k in KEYS}
    for layer in model.gpt_neox.layers:
        heads, g = head_factors(layer, model.config.num_attention_heads)
        row = {k: [] for k in KEYS}
        for O, V in heads:
            s = stats(O, V)
            se = stats(O, eff_B(V, g))
            for k in ("e2", "eta", "e2_sym", "num_absc", "spec_absc"):
                row[k].append(s[k])
            row["e2_eff"].append(se["e2"])
            row["eta_eff"].append(se["eta"])
            row["e2_sym_eff"].append(se["e2_sym"])
        for k in KEYS:
            out[k].append(row[k])
    return out


def rec_path(out: Path, run: str, step: int) -> Path:
    return out / run / f"step{step}.json"


def run_pass(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from trackC_writeup.c4_read import load_local
    from trackC_writeup.x19a import POLY, known_e2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_record(out / "plan.json", {"design": "trackC_writeup/design-X19p.md \"X19a″\"", "code": code_sha(),
                 "meas": meas_sha(), "runs": list(a.runs), "steps": list(POLY),
                 "dtype": "float64 statistics on the stored weights"},
                 require=["steps"])
    for run in a.runs:
        (out / run).mkdir(exist_ok=True)
        for step in POLY:
            f = rec_path(out, run, step)
            if f.exists():
                if json.loads(f.read_text()).get("meas") != meas_sha():
                    raise Refused(f"{f} was written by another measurement")
                continue
            t0 = time.time()
            wsha = weights_sha(_snapshot(run, step))
            model = load_local(_snapshot(run, step), "cpu")
            hs = head_stats(model)
            ke2 = known_e2(run, step, hs["e2"])
            del model
            for k in KEYS:
                x = np.asarray(hs[k], float)
                if x.size == 0 or not np.all(np.isfinite(x)):
                    raise Refused(f"{run} {step}: {k} empty or not finite")
            rec = {"run": run, "step": step, "code": code_sha(), "meas": meas_sha(), "weights_sha256": wsha,
                   "known": {"e2_max_abs": ke2}, **hs}
            write_record(f, rec, require=(("eta",), ("e2_sym",)), indent=None)
            print(json.dumps({"run": run, "step": step, "known_e2": ke2, "s": round(time.time() - t0, 1)}), flush=True)
    return 0


# ---------------------------------------------------------------- gate


def gate_inputs(out: Path) -> Dict[str, str]:
    f = rec_path(out, "pythia-410m", 1000)
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest()[:12]}


def gate(a) -> int:
    from trackC_writeup.c4_read import load_local
    from trackC_writeup.x19a import head_factors
    out = Path(a.out)
    rng = np.random.default_rng(SEED)
    model = load_local(_snapshot("pythia-410m", 1000), "cpu")
    res = {"code": code_sha(), "meas": meas_sha(), "inputs": gate_inputs(out)}
    rec1000 = load(out, "pythia-410m")[1000]
    g1, g2, g3, schur_err, sym_err = [], [], [], [], []
    e2_gate = []
    for layer in model.gpt_neox.layers:
        heads, _ = head_factors(layer, model.config.num_attention_heads)
        e2_gate.append([stats(Oh, Vh)["e2"] for Oh, Vh in heads])
        O, V = heads[0]
        Q, _ = np.linalg.qr(O)
        g1.append(stats(*planted(Q, rng, 0.0)[:2]))
        g2.append(stats(*planted(Q, rng, 1.0)[:2]))
        g3.append(stats(*planted(Q, rng, 0.6)[:2]))
        # known answers on the real head: the dense Schur form and the dense symmetric part
        M = O @ V
        schur_err.append(abs(eta_dense_schur(M) - stats(O, V)["eta"]))
        dense = np.linalg.eigvalsh(0.5 * (M + M.T))
        fast = np.sort(sym_eigs(O, V))
        top = np.sort(dense[np.argsort(-np.abs(dense))[: len(fast)]])
        sym_err.append(float(np.max(np.abs(top - fast)) / max(np.abs(dense).max(), 1e-300)))
    res["g1"] = {"eta_max": max(s["eta"] for s in g1), "e2_sym_max": max(s["e2_sym"] for s in g1),
                 "e2_max": max(s["e2"] for s in g1)}
    res["g2"] = {"eta_min": min(s["eta"] for s in g2), "e2_sym": [min(s["e2_sym"] for s in g2), max(s["e2_sym"] for s in g2)]}
    eta3 = np.array([s["eta"] for s in g3])
    lo, hi = boot_median_ci(eta3, rng)
    sym3 = np.array([s["e2_sym"] for s in g3])
    slo, shi = boot_median_ci(sym3, rng)
    res["g3"] = {"eta_ci": [lo, hi], "e2_sym_median": float(np.median(sym3)), "e2_sym_label": label_sym(slo, shi)}
    res["known"] = {"schur_max": float(max(schur_err)), "sym_max_rel": float(max(sym_err)),
                    # the gate's checkpoint is the pass's: its E2 equals the record's head for head (CodeRabbit on #486)
                    "same_weights_e2_max": float(np.abs(np.asarray(e2_gate) - np.asarray(rec1000["e2"])).max()),
                    "same_weights_sha": weights_sha(_snapshot("pythia-410m", 1000)) == rec1000.get("weights_sha256")}
    parts = {"g1": res["g1"]["eta_max"] <= 1e-9 and res["g1"]["e2_sym_max"] <= 1e-12 and res["g1"]["e2_max"] == 0.0,
             "g2": res["g2"]["eta_min"] >= ETA_NIL and 0.40 <= res["g2"]["e2_sym"][0] and res["g2"]["e2_sym"][1] <= 0.60,
             "g3": 0.55 <= lo and hi <= 0.65,
             "known": res["known"]["schur_max"] <= SCHUR_TOL and res["known"]["sym_max_rel"] <= SYM_TOL,
             "same_weights": res["known"]["same_weights_sha"] and res["known"]["same_weights_e2_max"] <= 1e-12}
    res["parts"] = {k: bool(v) for k, v in parts.items()}
    res["pass"] = bool(all(parts.values()))
    write_record(out / "gate.json", res, require=(("g1",),))
    print(json.dumps(res, indent=1))
    return 0 if res["pass"] else 2


# ---------------------------------------------------------------- reading


def load(out: Path, run: str) -> Dict[int, dict]:
    from trackC_writeup.x19a import POLY
    recs = {}
    for s in POLY:
        f = rec_path(out, run, s)
        if not f.exists():
            raise Refused(f"{run}: no record at {s}")
        recs[s] = json.loads(f.read_text())
    bad = sorted(s for s, r in recs.items() if r.get("meas") != meas_sha())
    if bad:
        raise Refused(f"{run}: records at {bad} not from this measurement ({meas_sha()})")
    return recs


def read_run(recs: Dict[int, dict], rng) -> dict:
    flat = {s: {k: np.asarray(r[k], float).ravel() for k in KEYS} for s, r in recs.items()}
    turned = flat[1000]["e2"] < 0.5
    out = {"n_turned_1000": int(turned.sum())}
    for k, lab in (("eta", label_eta), ("e2_sym", label_sym)):
        x = flat[1000][k][turned]
        lo, hi = boot_median_ci(x, rng)
        out[k] = {"median": float(np.median(x)), "ci": [lo, hi], "label": lab(lo, hi),
                  "median_eff": float(np.median(flat[1000][k + "_eff"][turned]))}
        d = x - flat[0][k][turned]
        dlo, dhi = boot_median_ci(d, rng)
        out[f"d_{k}_vs_0"] = {"median": float(np.median(d)), "ci": [dlo, dhi]}
    out["reading"] = reading_of(out["e2_sym"]["label"])
    out["abscissae_1000_turned"] = {"num_median": float(np.median(flat[1000]["num_absc"][turned])),
                                    "spec_median": float(np.median(flat[1000]["spec_absc"][turned])),
                                    "share_num_pos_spec_neg": float(np.mean((flat[1000]["num_absc"][turned] > 1e-9)
                                                                            & (flat[1000]["spec_absc"][turned] < 0)))}
    out["by_step_all_heads"] = {str(s): {k: float(np.median(flat[s][k])) for k in ("e2", "eta", "e2_sym")}
                                for s in sorted(flat)}
    return out


def read(a) -> int:
    out = Path(a.out)
    g = json.loads((out / "gate.json").read_text()) if (out / "gate.json").exists() else None
    if not g or not g.get("pass") or g.get("code") != code_sha() or g.get("meas") != meas_sha():
        raise Refused("no passed gate from this code and measurement: run `gate` first")
    if g.get("inputs") != gate_inputs(out):
        raise Refused("the gate was calibrated on other inputs: run `gate` again")
    rng = np.random.default_rng(SEED + 1)
    res = {"code": code_sha(), "meas": meas_sha(), "gate": "pass"}
    for run in a.runs:
        res[run] = read_run(load(out, run), rng)
    res["reading"] = res["pythia-410m"]["reading"]
    write_record(out / "reading.json", res, require=(("pythia-410m",),))  # a numeric key: "reading" is text
    print(json.dumps(res, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("pass", "gate", "read"))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--runs", nargs="+", default=list(RUNS))
    a = ap.parse_args(argv)
    return {"pass": run_pass, "gate": gate, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
