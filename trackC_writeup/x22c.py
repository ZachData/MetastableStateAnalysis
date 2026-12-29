"""
X22 stage B's leftovers (design-X22c.md): X4 again with a control that projects, and the output directions of the
writers' rank-one changes. pythia-410m seeds 3, 8, 9. CPU.

    python -m trackC_writeup.x22c dirs     # weights only
    python -m trackC_writeup.x22c proj     # forward passes
"""
import argparse

import numpy as np

from core.record_load import fingerprint
from core.records import write_record
from trackC_writeup import x22_step0 as s0
from trackC_writeup import x22_swap as sw

OUT = sw.OUT.parent / "c"
DRAWS = 20
ONE, SIGN = 0.9, 0.95


class Refused(RuntimeError):
    pass


def numbers(V: np.ndarray, u: np.ndarray) -> dict:
    """A, B, C of design-X22c.md for unit output directions V (n x d) and the bias direction u."""
    e = np.linalg.svd(V, full_matrices=False)[2][0]
    return {"A": float(np.median(np.abs(V @ e))), "B": float(np.median(np.abs(V @ u))),
            "C": float(np.median(np.abs((V * np.sign(V)).sum(1)) / np.sqrt(V.shape[1])))}


def word(n: dict) -> str:
    w = "not one direction"
    if n["A"] >= ONE:
        w = "one direction, the bias one" if n["B"] >= ONE else "one direction"
    return w + (" and a sign vector" if n["C"] >= SIGN else "")


def known(d: int = 1024, n: int = 48) -> None:
    rng = np.random.default_rng(0)
    s = rng.choice([-1.0, 1.0], d) / np.sqrt(d)
    got = numbers(np.tile(s, (n, 1)), s)
    if min(got.values()) < 1 - 1e-9:
        raise Refused(f"copies of one sign vector read {got}")
    R = rng.standard_normal((n, d))
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    r = rng.standard_normal(d)
    got = numbers(R, r / np.linalg.norm(r))
    if not (got["A"] < 0.5 and got["B"] < 0.2 and abs(got["C"] - np.sqrt(2 / np.pi)) < 0.02):
        raise Refused(f"random vectors read {got}")


def bias_direction(w: dict, w0: dict | None = None) -> np.ndarray:
    """X4's u: the unit sum of the writers' biases at step 8 (design-X22b.md), or of their change from w0."""
    u = sum(w[f"{l}.{n}.b"].astype(np.float64) - (0 if w0 is None else w0[f"{l}.{n}.b"])
            for l in range(s0.L) for n in ("att_out", "mlp_out"))
    return u / np.linalg.norm(u)


def writer_dirs(w0: dict, w8: dict) -> np.ndarray:
    """One unit output direction per writer matrix, (input x output) layout; attention-out then MLP-out by layer."""
    out = []
    for n in ("att_out", "mlp_out"):
        for l in range(s0.L):
            _, _, v = sw.top_one(w8[f"{l}.{n}.w"] - w0[f"{l}.{n}.w"])
            out.append(v / np.linalg.norm(v))
    return np.array(out)


def code_sha() -> str:
    return fingerprint(__file__, sw.__file__, s0.__file__)


def dirs() -> int:
    known()
    res = {}
    for seed in sw.SEEDS:
        w0, w8 = sw.load(seed, 0), sw.load(seed, 8)
        V, u = writer_dirs(w0, w8), bias_direction(w8, w0)
        n = numbers(V, u)
        e = np.linalg.svd(V, full_matrices=False)[2][0]
        res[str(seed)] = {**n, "word": word(n),
                          "by_type": {t: numbers(V[i:i + s0.L], u) for t, i in (("att_out", 0), ("mlp_out", s0.L))},
                          "cos_common_by_matrix": np.abs(V @ e).tolist(), "cos_bias_by_matrix": np.abs(V @ u).tolist(),
                          "u_sign_C": float(np.abs(u).sum() / np.sqrt(len(u)))}
        print(seed, {k: round(v, 3) for k, v in n.items()}, res[str(seed)]["word"], flush=True)
    words = {res[str(s)]["word"] for s in sw.COUNTED}
    write_record(OUT / "dirs.json", {"seeds": res, "overall": words.pop() if len(words) == 1 else "mixed",
                                     "code": code_sha()}, require=("seeds",))
    return 0


def remove(states: dict, r: np.ndarray) -> dict:
    return sw.project(states, r)


def remove_top(states: dict, u: np.ndarray):
    """Each state's largest principal direction orthogonal to u removed, and the median share it held."""
    out, share = {}, []
    for p, xs in states.items():
        out[p] = []
        for X in xs:
            Y = X.astype(np.float64)
            Y = Y - np.outer(Y @ u, u)
            Y -= Y.mean(0)
            r = np.linalg.svd(Y, full_matrices=False)[2][0]
            share.append(float(np.median(np.abs(X @ r) / np.linalg.norm(X, axis=1))))
            out[p].append(X - np.outer(X @ r, r).astype(np.float32))
    return out, float(np.median(share))


def word_x4(base4: int, proj: int, ctrl: float) -> str:
    half = int(np.ceil(base4 / 2))
    if ctrl >= half:
        return "no reading: the control returns them"
    if proj >= half:
        return "hidden by the shared vector"
    return "not hidden" if proj <= 1 else "partly"


def proj() -> int:
    rows, vocab = s0.prompt_rows(s0.real_records())
    res = {}
    for seed in sw.SEEDS:
        rng = np.random.default_rng([22, 3, seed])
        w8 = sw.load(seed, 8)
        st = {k: sw.run_states(w8 if k == 8 else sw.load(seed, k), rows, vocab) for k in (4, 8)}
        u = bias_direction(w8)
        v = lambda s: sw.count(sw.e1s(s))["v"]                                  # noqa: E731
        v4, projected = v(st[4]), v(sw.project(st[8], u))
        planted = sw.plant(st[4], u)
        plant_ok = v(planted) < v4 and v(sw.project(planted, u)) >= v4 - 1
        draws = []
        for _ in range(DRAWS):
            r = rng.standard_normal(len(u))
            r -= (r @ u) * u
            draws.append(v(remove(st[8], r / np.linalg.norm(r))))
        top, share = remove_top(st[8], u)
        res[str(seed)] = {"v4": v4, "v8": v(st[8]), "projected": projected, "control_R": draws,
                          "control_R_median": float(np.median(draws)), "control_P": v(top), "control_P_share": share,
                          "planted_ok": bool(plant_ok),
                          "word": word_x4(v4, projected, float(np.median(draws))) if plant_ok
                          else "refused: the planted effect failed"}
        print(seed, {k: x for k, x in res[str(seed)].items() if k != "control_R"}, "R max", max(draws), flush=True)
    words = {res[str(s)]["word"] for s in sw.COUNTED}
    write_record(OUT / "proj.json", {"seeds": res, "overall": words.pop() if len(words) == 1 else "mixed",
                                     "code": code_sha()}, require=("seeds",),
                 allow_constant={"seeds": "counts may coincide"})
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dirs", "proj"])
    return {"dirs": dirs, "proj": proj}[ap.parse_args().cmd]()


if __name__ == "__main__":
    raise SystemExit(main())
