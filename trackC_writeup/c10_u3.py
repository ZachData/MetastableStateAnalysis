"""
trackC_writeup/c10_u3.py — C10 U3's harness, built before its design is frozen (Blocked 233, the user's):
weights only, no forward pass, nothing scored. `design-C10.md` "U3 (proposed)".

`sizes`: per head, the two candidate edits' sizes, so the decisions are taken knowing them.
- **flip** (410m seed 0): the core E = V_h O_h's real Schur blocks with Re λ < 0 get their real part
  flipped (`tools/math_checks/c10_flip.py`), written as W_O ← O M, M = E′ E⁻¹. Per head: E2 before and
  after (read back from O M V's core, the known answer: 1 wherever a block was flipped), cond(E), and the
  edit's residual-metric size ‖K′ − K‖_F / ‖K‖_F with K = O V.
- **swap** (70m): head h's (W_V, W_O) from arm X put into arm Y at the same step. Per head: ‖K_X − K_Y‖_F /
  ‖K_Y‖_F for (F into A0) and (A0′ into A0, the order-only twin), at 768, 1000, 1250.

    METS_DATA=<main>/data python -m trackC_writeup.c10_u3 sizes

Tier 1, description (nothing here is registered).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict

import numpy as np

from trackC_writeup import c10_u1 as u1

OUT = u1.DATA / "trackC" / "c10" / "2026-12-10-u3-sizes"
FLIP_STEPS = (512, 1000, 2000, 4000, 143000)
SWAP_STEPS = (768, 1000, 1250)


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def flip_core(E: np.ndarray) -> np.ndarray:
    import scipy.linalg as sl
    T, Q = sl.schur(np.asarray(E, np.float64), output="real")
    T2 = T.copy()
    k, i = T.shape[0], 0
    while i < k:
        two = i + 1 < k and T[i + 1, i] != 0.0
        if T[i, i] < 0:
            T2[i, i] = -T[i, i]
            if two:
                T2[i + 1, i + 1] = -T[i + 1, i + 1]
        i += 2 if two else 1
    return Q @ T2 @ Q.T


def flip_residual(O: np.ndarray, V: np.ndarray):
    """The flip in the residual's metric: K = O V written in an orthonormal basis U of span(O) + span(Vᵀ)
    (2k dims), its real Schur form there, repulsive blocks' real parts flipped, and K′ = U Q T′ Qᵀ Uᵀ
    (rank ≤ 2k, S2's hook form). Returns (E2 of K′'s nonzero part read back, ‖K′ − K‖_F / ‖K‖_F)."""
    from trackC_writeup.c9_u2 import attractive_fraction
    U, _ = np.linalg.qr(np.concatenate([O, V.T], 1))
    Kc = (U.T @ O) @ (V @ U)                            # K in the basis U (2k × 2k), same nonzero spectrum
    Kp = flip_core(Kc)
    return attractive_fraction(Kp), float(np.linalg.norm(Kp - Kc) / np.linalg.norm(Kc))


def head_OV(model):
    """Per layer, per head: (O_h (d × k), V_h (k × d)) with K = O V the head's residual map."""
    from core.pythia_weights import split_qkv_from_layer
    from trackC_writeup.c9_u2 import _np, layers_of
    layers, arch = layers_of(model)
    if arch != "neox":
        raise RuntimeError("GPT-NeoX only")
    H = model.config.num_attention_heads
    out = []
    for layer in layers:
        q = split_qkv_from_layer(layer)
        V = np.asarray(q["V"], np.float64)
        O = _np(layer.attention.dense.weight)
        k = q["_geometry"]["head_size"]
        out.append([(O[:, h * k:(h + 1) * k], V[h * k:(h + 1) * k]) for h in range(H)])
    return out


def fro_OAV(O, A, V) -> float:
    """‖O A V‖_F from k × k Grams (no d × d product)."""
    return float(np.sqrt(max(np.trace(A.T @ (O.T @ O) @ A @ (V @ V.T)), 0.0)))


def fro_diff(O1, V1, O2, V2) -> float:
    """‖O1 V1 − O2 V2‖_F via the stacked form [O1, −O2] [V1; V2]."""
    O = np.concatenate([O1, -O2], 1)
    V = np.concatenate([V1, V2], 0)
    return fro_OAV(O, np.eye(O.shape[1]), V)


def arm_t(f: Dict[str, np.ndarray], sort=None):
    """The arm t in S2's frame (`s2.head_frame`: centred W_O, γ-scaled W_V), parallel to `s2.arm_b_schur`:
    T = K's restriction to col(B) = V S Vᵀ (real Schur); every block with Re λ < 0 has its real part
    flipped (S′); K′ = K + U V (S′ − S) Vᵀ Uᵀ, of size ‖S′ − S‖. Returns (K′, S's eigenvalues, S′'s)."""
    import scipy.linalg as sla
    from trackS_subspace.s2 import schur_blocks
    U, R = np.linalg.qr(f["Bq"])
    T = R @ f["Cq"].T @ U
    if sort is None:
        S, V = sla.schur(T, output="real")
    else:
        S, V, _ = sla.schur(T, output="real", sort=sort)
    S2 = S.copy()
    for i, m in schur_blocks(S):
        if S[i, i] < 0:
            for j in range(i, i + m):
                S2[j, j] = -S[j, j]
    Kp = f["K"] + U @ V @ (S2 - S) @ V.T @ U.T
    return Kp, U, np.linalg.eigvals(S), np.linalg.eigvals(S2)


def _e2(ev: np.ndarray) -> float:
    tot = float(np.sum(np.abs(ev) ** 2))
    return float(np.sum(np.abs(ev[ev.real > 0]) ** 2) / tot) if tot > 0 else 0.0


def harness(a) -> dict:
    """Weights-only known answers for D1 (a) in S2's frame, on 410m seed 0 (CPU, no forward pass):
    per head, E2 of K′'s nonzero part read back (want 1), |Im λ| kept (want equal), one doubly matched
    control's two norms against the arm's (want equal to 1e-6), and the sizes in S2's frame."""
    from core.records import write_record
    from trackS_subspace import s2
    res = {"code": code_sha(), "design": "trackC_writeup/design-C10.md 'U3 (proposed)'", "steps": {}}
    worst = {"e2_readback_min": 1.0, "imag_err_max": 0.0, "ctl_err_max": 0.0}
    for s in FLIP_STEPS:
        heads = s2.Heads(s2.load_cpu(s))
        e2_frame, e2_raw_like, rel, back, imerr, cerr = [], [], [], [], [], []
        for l, h, f in heads.each():
            Kp, U, ev, ev2 = arm_t(f)
            e2_frame.append(_e2(ev))
            back.append(_e2(np.linalg.eigvals(U.T @ Kp @ U)))
            imerr.append(float(np.max(np.abs(np.sort(np.abs(ev.imag)) - np.sort(np.abs(ev2.imag))))))
            d, n = s2.sizes(f["K"], Kp)
            rel.append(d)
            rng = np.random.default_rng([20261210, 3, s, l, h])
            C = s2.control_core(f, Kp, s2.arm_span(f, "b"), rng)
            dc, nc = s2.sizes(f["K"], C)
            cerr.append(max(abs(dc - d), abs(nc - n)))
        x = {"n_heads": len(rel), "median_e2_in_frame": float(np.median(e2_frame)),
             "e2_readback_min": float(min(back)), "imag_err_max": float(max(imerr)), "ctl_err_max": float(max(cerr)),
             "rel_median": float(np.median(rel)), "rel_q90": float(np.quantile(rel, 0.9)), "rel_max": float(max(rel))}
        res["steps"][str(s)] = x
        worst = {"e2_readback_min": min(worst["e2_readback_min"], x["e2_readback_min"]),
                 "imag_err_max": max(worst["imag_err_max"], x["imag_err_max"]),
                 "ctl_err_max": max(worst["ctl_err_max"], x["ctl_err_max"])}
        print(s, x, flush=True)
    res["worst"] = worst
    res["pass"] = bool(worst["e2_readback_min"] > 1 - 1e-9 and worst["imag_err_max"] < 1e-8 and worst["ctl_err_max"] < 1e-6)
    res["rel_medians"] = [res["steps"][str(s)]["rel_median"] for s in FLIP_STEPS]
    write_record(OUT / "harness.json", res, require=["rel_medians"])
    print("pass", res["pass"], worst)
    if not res["pass"]:
        raise SystemExit(f"refusing: a weights-only known answer failed ({worst}); record kept for inspection")
    return res


def arm_t_eig(f: Dict[str, np.ndarray]):
    """The basis-free alternative: T = Q Λ Q⁻¹ on col(B); every λ with Re λ < 0 becomes −Re λ + i Im λ;
    T′ = Q Λ′ Q⁻¹ (the spectral-projector flip, T − 2 Σ Re λ P_λ). Returns (K′, cond(Q), real-part residue)."""
    U, R = np.linalg.qr(f["Bq"])
    T = R @ f["Cq"].T @ U
    lam, Q = np.linalg.eig(T)
    lam2 = np.where(lam.real < 0, -lam.real + 1j * lam.imag, lam)
    T2 = Q @ np.diag(lam2) @ np.linalg.inv(Q)
    resid = float(np.abs(T2.imag).max() / max(np.abs(T2.real).max(), 1e-300))
    return f["K"] + U @ (T2.real - T) @ U.T, float(np.linalg.cond(Q)), resid


def order_spread(a) -> dict:
    """`/challenge-pr` round 2 on #479, finding 2: arm t's edit depends on the real Schur form's block
    order when T is non-normal. Per head, the edit under LAPACK's default order, under 'lhp' (Re λ < 0
    first: the edited span is then the negative invariant subspace) and under 'rhp'; the spread is
    ‖K′_x − K′_y‖ / ‖K′_x − K‖ (x the default). Weights only, 410m seed 0, S2's frame."""
    from core.records import write_record
    from trackS_subspace import s2
    res = {"code": code_sha(), "design": "trackC_writeup/design-C10.md 'U3 (proposed)', D1 (a)", "steps": {}}
    for s in FLIP_STEPS:
        heads = s2.Heads(s2.load_cpu(s))
        lhp, rhp, l_vs_r, e2, eig_rel, eig_vs_lhp, conds = [], [], [], [], [], [], []
        for l, h, f in heads.each():
            K = f["K"]
            Kd = arm_t(f)[0]
            Kl, U, _, _ = arm_t(f, "lhp")
            Kr = arm_t(f, "rhp")[0]
            n = np.linalg.norm(Kd - K)
            if n == 0:
                continue
            lhp.append(float(np.linalg.norm(Kl - Kd) / n))
            rhp.append(float(np.linalg.norm(Kr - Kd) / n))
            l_vs_r.append(float(np.linalg.norm(Kl - Kr) / n))
            e2.append(_e2(np.linalg.eigvals(U.T @ Kl @ U)))
            Ke, cq, _ = arm_t_eig(f)
            eig_rel.append(float(np.linalg.norm(Ke - K) / np.linalg.norm(K)))
            eig_vs_lhp.append(float(np.linalg.norm(Ke - Kl) / n))
            conds.append(cq)
        q = lambda x: {"median": float(np.median(x)), "q90": float(np.quantile(x, 0.9)), "max": float(np.max(x))}
        res["steps"][str(s)] = {"n_heads_edited": len(lhp), "default_vs_lhp": q(lhp), "default_vs_rhp": q(rhp),
                                "lhp_vs_rhp": q(l_vs_r), "e2_readback_min_lhp": float(min(e2)),
                                "schur_rel_median": float(np.median([np.linalg.norm(arm_t(f)[0] - f["K"]) / np.linalg.norm(f["K"]) for _, _, f in heads.each()])),
                                "eig_rel": q(eig_rel), "eig_vs_lhp": q(eig_vs_lhp), "eig_cond": q(conds)}
        print(s, json.dumps(res["steps"][str(s)]), flush=True)
    res["median_lhp_vs_rhp"] = [res["steps"][str(s)]["lhp_vs_rhp"]["median"] for s in FLIP_STEPS]
    write_record(OUT / "order.json", res, require=["median_lhp_vs_rhp"])
    return res


def _load(run, step):
    from trackC_writeup.c4_read import load_local
    return load_local(u1.path_of(run, step), "cpu")


def sizes(a) -> dict:
    from core.records import write_record
    from trackC_writeup.c9_u2 import attractive_fraction
    res = {"code": code_sha(), "design": "trackC_writeup/design-C10.md 'U3 (proposed)'", "flip": {}, "swap": {}}
    for s in FLIP_STEPS:
        heads = head_OV(_load("pythia-410m", s))
        rows = []
        for l, hs in enumerate(heads):
            for h, (O, V) in enumerate(hs):
                E = V @ O
                Ep = flip_core(E)
                M = Ep @ np.linalg.inv(E)
                back = V @ (O @ M)                          # the edited head's core, read back
                e2r, relr = flip_residual(O, V)
                rows.append({"l": l, "h": h, "e2": attractive_fraction(E), "e2_after": attractive_fraction(back),
                             "e2_after_res": e2r, "rel_res": relr,
                             "cond": float(np.linalg.cond(E)),
                             "rel": fro_OAV(O, M - np.eye(len(M)), V) / fro_OAV(O, np.eye(len(M)), V)})
        e2a = np.array([r["e2_after"] for r in rows])
        rel = np.array([r["rel"] for r in rows])
        flipped = np.array([r["e2"] < 1.0 for r in rows])
        relr = np.array([r["rel_res"] for r in rows])
        res["flip"][str(s)] = {"n_heads": len(rows), "median_e2": float(np.median([r["e2"] for r in rows])),
                               "readback_min_e2_after": float(e2a[flipped].min()) if flipped.any() else None,
                               "rel_median": float(np.median(rel)), "rel_q90": float(np.quantile(rel, 0.9)),
                               "rel_max": float(rel.max()),
                               "res_readback_min_e2": float(min(r["e2_after_res"] for r in rows)),
                               "res_rel_median": float(np.median(relr)), "res_rel_q90": float(np.quantile(relr, 0.9)),
                               "res_rel_max": float(relr.max()), "log10_cond_median": float(np.median(np.log10([r["cond"] for r in rows]))),
                               "log10_cond_max": float(np.log10(max(r["cond"] for r in rows))), "heads": rows}
        print(s, {k: v for k, v in res["flip"][str(s)].items() if k != "heads"}, flush=True)
    for s in (SWAP_STEPS if not a.flip_only else ()):
        A0, F, A0p = (head_OV(_load(r, s)) for r in ("A0", "F", "A0p"))
        r_f, r_o = [], []
        for l in range(len(A0)):
            for h in range(len(A0[l])):
                (Oa, Va), (Of, Vf), (Op, Vp) = A0[l][h], F[l][h], A0p[l][h]
                base = fro_OAV(Oa, np.eye(Oa.shape[1]), Va)
                r_f.append(fro_diff(Of, Vf, Oa, Va) / base)
                r_o.append(fro_diff(Op, Vp, Oa, Va) / base)
        res["swap"][str(s)] = {"F_into_A0": {"median": float(np.median(r_f)), "max": float(np.max(r_f))},
                               "A0p_into_A0": {"median": float(np.median(r_o)), "max": float(np.max(r_o))},
                               "per_head_F": r_f, "per_head_A0p": r_o}
        print(s, {k: v for k, v in res["swap"][str(s)].items() if not k.startswith("per_head")}, flush=True)
    res["flip_rel_medians"] = [res["flip"][str(s)]["rel_median"] for s in FLIP_STEPS]
    res["flip_res_rel_medians"] = [res["flip"][str(s)]["res_rel_median"] for s in FLIP_STEPS]
    write_record(OUT / "sizes.json", res, require=["flip_rel_medians"])
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("cmd", choices=("sizes", "harness", "order"))
    ap.add_argument("--flip-only", action="store_true")
    a = ap.parse_args(argv)
    {"sizes": sizes, "harness": harness, "order": order_spread}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
