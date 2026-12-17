"""X20a: is the turned heads' antisymmetric energy transport? (`design-X20.md` "X20a", frozen before any output).

    METS_DATA=<main>/data HF_HOME=… python -m trackC_writeup.x20a pass    # CPU, weights only, resumable
    METS_DATA=<main>/data python -m trackC_writeup.x20a gate              # planted heads + known answers
    METS_DATA=<main>/data python -m trackC_writeup.x20a read              # refuses without a passed gate

Per head, on M = O_h V_h: omega = ||P_R M||_F^2 / ||M||_F^2 (P_R onto row(V_h), what the head reads: the share of
its write it can read back), rho = the spectrum's rotation share, eta (X19a″'s), phi = ||A||_F^2 / ||M||_F^2 from
tr(M^2) (the identity 1 - 2 phi = (1 - eta)(1 - 2 rho) is checked on every head), E2, omega_sub (the unweighted
principal-angle overlap of col(O_h) and row(V_h)); QK's phi and query/key overlap beside. Tier 1, description.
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
from trackC_writeup.x19p_nn import boot_median_ci, e2_from_eigs, fro2, weights_sha

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("METS_DATA", REPO / "data"))
OUT = DATA / "trackC" / "x20" / "2026-12-17-a"
X19P = DATA / "trackC" / "x19p" / "2026-12-17-nn"
RUNS = ("pythia-410m", "pythia-160m")
SEED = 20261217
TURN_STEP = 1000
KEYS = ("e2", "eta", "rho", "phi", "omega", "omega_sub", "phi_qk", "omega_sub_qk")
IDENT_TOL = 1e-9                       # placed: the identity and eta against X19a″'s records, absolute
ETA_NIL = 0.99                         # placed, as X19a″: a planted nilpotent's computed eta
RHO_BAR = 0.15                         # placed (design): "rotation present" if rho's interval lies wholly above
OM_LO, OM_HI = 0.2, 0.5                # placed (design): omega's bands
D_BAND = 0.05                          # placed (design): delta omega's band


class Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/x20a.py").read_bytes()).hexdigest()[:12]


def meas_sha() -> str:
    """The measurement's code with its shared helpers, so a change to any refuses old records."""
    import inspect
    from core import pythia_weights as pw
    from trackC_writeup import x19a
    fns = (e2_from_eigs, fro2, omega, omega_sub, head_metrics, head_stats, x19a.head_factors, qk_factors,
           pw.split_qkv_from_layer)
    return hashlib.sha256(("\n".join(inspect.getsource(f) for f in fns) + repr(KEYS)).encode()).hexdigest()[:12]


# ---------------------------------------------------------------- statistics (pure numpy; tested)


def omega(O: np.ndarray, V: np.ndarray) -> float:
    """||P_R O V||_F^2 / ||O V||_F^2, P_R the projector onto row(V): with X = Qr^T O, ||Qr X V||^2 = tr(X^T X V V^T)."""
    Qr, _ = np.linalg.qr(V.T)
    X = Qr.T @ O
    return float(np.sum((X.T @ X) * (V @ V.T)) / max(fro2(O, V), 1e-300))


def omega_sub(O: np.ndarray, V: np.ndarray) -> float:
    """tr(P_W P_R) / k: the mean cos^2 of the principal angles between col(O) and row(V)."""
    Qw, _ = np.linalg.qr(O)
    Qr, _ = np.linalg.qr(V.T)
    return float(np.sum((Qw.T @ Qr) ** 2) / O.shape[1])


def head_metrics(O: np.ndarray, V: np.ndarray) -> Dict[str, float]:
    """eta, rho, phi (from tr(M^2), not from the eigenvalues), E2, omega, omega_sub and the identity's residual."""
    C = V @ O
    lam = np.linalg.eigvals(C)
    f2 = fro2(O, V)
    a2 = float(np.sum(np.abs(lam) ** 2))
    eta = 1.0 - a2 / max(f2, 1e-300)
    rho = float(np.sum(lam.imag ** 2) / max(a2, 1e-300))
    phi = 0.5 * (1.0 - float(np.trace(C @ C)) / max(f2, 1e-300))
    return {"eta": eta, "rho": rho, "phi": phi, "e2": e2_from_eigs(lam), "omega": omega(O, V),
            "omega_sub": omega_sub(O, V), "ident": abs((1 - 2 * phi) - (1 - eta) * (1 - 2 * rho))}


def label_rho(lo: float, hi: float) -> str:
    return "rotation present" if lo >= RHO_BAR else "small"


def label_omega(lo: float, hi: float) -> str:
    if hi <= OM_LO:
        return "transport between subspaces"
    if lo >= OM_HI:
        return "mostly re-read"
    return "partial"


def label_delta(lo: float, hi: float) -> str:
    if lo >= D_BAND:
        return "built toward re-read"
    if hi <= -D_BAND:
        return "built away"
    if lo >= -D_BAND and hi <= D_BAND:
        return "as at init"
    return "not separated"


def reading_of(rho_label: str, om_label: str, d_label: str) -> str:
    if rho_label == "small":
        return f"the antisymmetric part is not rotation; it is {om_label}, {d_label}"
    return f"rotation present ({om_label}, {d_label})"


def _orth(rng, d: int, k: int, against: np.ndarray = None) -> np.ndarray:
    """A random d x k orthonormal basis, in the complement of `against`'s columns if given."""
    G = rng.standard_normal((d, k))
    if against is not None:
        G = G - against @ (against.T @ G)
    Q, _ = np.linalg.qr(G)
    return Q


def planted_O(O: np.ndarray, V: np.ndarray, rng, target: float = None) -> np.ndarray:
    """A write O' with O's singular values: target None a Haar-random basis (the null); else the share `target` of
    ||O' V||^2 in row(V) (1: re-read, 0: transport), built as a O_in + b O_out with O_in in R, O_out in R-perp."""
    d, k = O.shape
    s = np.linalg.svd(O, compute_uv=False)
    rot = _orth(rng, k, k)
    if target is None:
        return _orth(rng, d, k) @ np.diag(s) @ rot
    Qr, _ = np.linalg.qr(V.T)
    O_in = Qr @ np.diag(s) @ rot
    O_out = _orth(rng, d, k, Qr) @ np.diag(s) @ _orth(rng, k, k)
    if target >= 1.0:
        return O_in
    if target <= 0.0:
        return O_out
    e_in, e_out = fro2(O_in, V), fro2(O_out, V)
    return np.sqrt(target / e_in) * O_in + np.sqrt((1 - target) / e_out) * O_out


# ---------------------------------------------------------------- weights (model I/O)


def qk_factors(layer, n_heads: int):
    """Per head: Q_h^T (d, dh) and K_h (dh, d), raw, float64; the bilinear form Q_h^T K_h at RoPE offset 0."""
    from core.pythia_weights import split_qkv_from_layer
    q = split_qkv_from_layer(layer)
    Q, K = np.asarray(q["Q"], np.float64), np.asarray(q["K"], np.float64)
    dh = q["_geometry"]["head_size"]
    if q["_geometry"]["num_heads"] != n_heads:
        raise Refused("head count")
    return [(Q[h * dh:(h + 1) * dh].T, K[h * dh:(h + 1) * dh]) for h in range(n_heads)]


def head_stats(model) -> Dict[str, list]:
    from trackC_writeup.x19a import head_factors
    out = {k: [] for k in KEYS + ("ident",)}
    for layer in model.gpt_neox.layers:
        n = model.config.num_attention_heads
        heads, _ = head_factors(layer, n)
        row = {k: [] for k in out}
        for (O, V), (Qt, K) in zip(heads, qk_factors(layer, n)):
            m = head_metrics(O, V)
            mq = head_metrics(Qt, K)
            for k in ("e2", "eta", "rho", "phi", "omega", "omega_sub"):
                row[k].append(m[k])
            row["phi_qk"].append(mq["phi"])
            row["omega_sub_qk"].append(mq["omega_sub"])
            row["ident"].append(max(m["ident"], mq["ident"]))
        for k in out:
            out[k].append(row[k])
    return out


def _snapshot(run: str, step: int) -> Path:
    from trackC_writeup.c10_u1 import path_of
    return path_of(run, step)


def rec_path(out: Path, run: str, step: int) -> Path:
    return out / run / f"step{step}.json"


def known_eta(run: str, step: int, eta) -> float:
    f = X19P / run / f"step{step}.json"
    ref = np.asarray(json.loads(f.read_text())["eta"], float)
    err = float(np.abs(np.asarray(eta, float) - ref).max())
    if err > IDENT_TOL:
        raise Refused(f"{run} {step}: eta differs from X19a″'s record by {err:.2e}")
    return err


def run_pass(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from trackC_writeup.c4_read import load_local
    from trackC_writeup.x19a import POLY, known_e2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_record(out / "plan.json", {"design": "trackC_writeup/design-X20.md \"X20a\"", "code": code_sha(),
                 "meas": meas_sha(), "runs": list(a.runs), "steps": list(POLY),
                 "dtype": "float64 statistics on the stored weights"}, require=["steps"])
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
            del model
            ke2 = known_e2(run, step, hs["e2"])
            keta = known_eta(run, step, hs["eta"])
            ident = float(np.max(hs["ident"]))
            if ident > IDENT_TOL:
                raise Refused(f"{run} {step}: the identity misses by {ident:.2e}")
            for k in KEYS:
                x = np.asarray(hs[k], float)
                if x.size == 0 or not np.all(np.isfinite(x)):
                    raise Refused(f"{run} {step}: {k} empty or not finite")
            rec = {"run": run, "step": step, "code": code_sha(), "meas": meas_sha(), "weights_sha256": wsha,
                   "known": {"e2_max_abs": ke2, "eta_max_abs": keta, "identity_max_abs": ident},
                   **{k: hs[k] for k in KEYS}}
            write_record(f, rec, require=(("omega",), ("rho",)), indent=None)
            print(json.dumps({"run": run, "step": step, "known_e2": ke2, "known_eta": keta, "ident": ident,
                              "s": round(time.time() - t0, 1)}), flush=True)
    return 0


# ---------------------------------------------------------------- gate


def gate_inputs(out: Path) -> Dict[str, str]:
    f = rec_path(out, "pythia-410m", TURN_STEP)
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest()[:12]}


def _rule(x: np.ndarray, rng) -> Tuple[str, list]:
    lo, hi = boot_median_ci(x, rng)
    return label_omega(lo, hi), [lo, hi]


def gate(a) -> int:
    from trackC_writeup.c4_read import load_local
    from trackC_writeup.x19a import head_factors
    out = Path(a.out)
    rng = np.random.default_rng(SEED)
    model = load_local(_snapshot("pythia-410m", TURN_STEP), "cpu")
    rec = json.loads(rec_path(out, "pythia-410m", TURN_STEP).read_text())
    res = {"code": code_sha(), "meas": meas_sha(), "inputs": gate_inputs(out)}
    g = {k: [] for k in ("re", "tr", "tr_eta", "t30", "t05", "t80", "null", "null2")}
    e2_gate = []
    for layer in model.gpt_neox.layers:
        heads, _ = head_factors(layer, model.config.num_attention_heads)
        e2_gate.append([head_metrics(Oh, Vh)["e2"] for Oh, Vh in heads])
        O, V = heads[0]
        g["re"].append(omega(planted_O(O, V, rng, 1.0), V))
        Ot = planted_O(O, V, rng, 0.0)
        g["tr"].append(omega(Ot, V))
        g["tr_eta"].append(head_metrics(Ot, V)["eta"])
        for key, t in (("t30", 0.3), ("t05", 0.05), ("t80", 0.8)):
            g[key].append(omega(planted_O(O, V, rng, t), V))
        g["null"].append(omega(planted_O(O, V, rng), V))
        g["null2"].append(omega(planted_O(O, V, rng), V))
    g = {k: np.asarray(v) for k, v in g.items()}
    labels = {k: _rule(g[k], rng) for k in ("t30", "t05", "t80", "null")}
    d_toward = boot_median_ci(g["t30"] - g["null"], rng)
    d_same = boot_median_ci(g["null2"] - g["null"], rng)
    res["g1"] = {"re_min": float(g["re"].min())}
    res["g2"] = {"tr_max": float(g["tr"].max()), "eta_min": float(g["tr_eta"].min())}
    res["g3"] = {"err_max": float(max(np.abs(g["t30"] - 0.3).max(), np.abs(g["t05"] - 0.05).max(),
                                      np.abs(g["t80"] - 0.8).max())),
                 "labels": {k: labels[k][0] for k in ("t30", "t05", "t80")},
                 "delta_toward": [label_delta(*d_toward), list(d_toward)],
                 "delta_same": [label_delta(*d_same), list(d_same)]}
    res["g4"] = {"null_median": float(np.median(g["null"])), "label": labels["null"][0], "ci": labels["null"][1]}
    res["known"] = {"same_weights_e2_max": float(np.abs(np.asarray(e2_gate) - np.asarray(rec["e2"])).max()),
                    "same_weights_sha": weights_sha(_snapshot("pythia-410m", TURN_STEP)) == rec.get("weights_sha256")}
    parts = {"g1": res["g1"]["re_min"] >= 1 - 1e-9,
             "g2": res["g2"]["tr_max"] <= 1e-12 and res["g2"]["eta_min"] >= ETA_NIL,
             "g3": res["g3"]["err_max"] <= 1e-9
             and res["g3"]["labels"] == {"t30": "partial", "t05": "transport between subspaces",
                                         "t80": "mostly re-read"}
             and res["g3"]["delta_toward"][0] == "built toward re-read" and res["g3"]["delta_same"][0] == "as at init",
             "g4": 0.03 <= res["g4"]["null_median"] <= 0.10 and res["g4"]["label"] == "transport between subspaces",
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
    t = flat[TURN_STEP]
    turned = t["e2"] < 0.5
    out = {"n_turned_1000": int(turned.sum())}
    rlo, rhi = boot_median_ci(t["rho"][turned], rng)
    out["rho"] = {"median": float(np.median(t["rho"][turned])), "ci": [rlo, rhi], "label": label_rho(rlo, rhi)}
    olo, ohi = boot_median_ci(t["omega"][turned], rng)
    out["omega"] = {"median": float(np.median(t["omega"][turned])), "ci": [olo, ohi], "label": label_omega(olo, ohi)}
    d = t["omega"][turned] - flat[0]["omega"][turned]
    dlo, dhi = boot_median_ci(d, rng)
    out["d_omega_vs_0"] = {"median": float(np.median(d)), "ci": [dlo, dhi], "label": label_delta(dlo, dhi)}
    out["reading"] = reading_of(out["rho"]["label"], out["omega"]["label"], out["d_omega_vs_0"]["label"])
    out["beside_1000"] = {
        "turned": {k: float(np.median(t[k][turned])) for k in KEYS},
        "rest": {k: float(np.median(t[k][~turned])) for k in KEYS} if (~turned).any() else None,
        "init_same_heads": {k: float(np.median(flat[0][k][turned])) for k in KEYS}}
    out["by_step_all_heads"] = {str(s): {k: float(np.median(flat[s][k])) for k in KEYS} for s in sorted(flat)}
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
