"""
X22 unit B2 (design-X22b.md, X8): G2's invariant spectra of pythia-410m seeds 0-9 at steps 0 and 143000. CPU, weights
only.

    python -m trackC_writeup.x22_x8 run     # one record per (seed, step); resumes
    python -m trackC_writeup.x22_x8 read
"""
import argparse
import json
from pathlib import Path

import numpy as np

from core.record_load import fingerprint
from core.records import write_record
from trackC_writeup import x22_step0 as s0

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data/trackC/x22/x8"
HUBS = (REPO / "data/hf/hub", Path("/run/media/system/HDD_1TB/mets_data/hf/hub"))
SEEDS, STEPS = tuple(range(10)), (0, 143000)
L, H, D = s0.L, s0.H, s0.D
DH = D // H
MOVED, SHARED, APART = 5.0, 5.0, 2.0


def load(seed: int, step: int) -> dict:
    """{name: float64 array}, linear maps as (input x output)."""
    from transformers import AutoModelForCausalLM

    from trackA_force.a5_seeds import repo_for
    repo = repo_for(seed)
    cache = next(h for h in HUBS if (h / f"models--{repo.replace('/', '--')}" / "refs" / f"step{step}").exists())
    sd = AutoModelForCausalLM.from_pretrained(repo, revision=f"step{step}", cache_dir=cache,
                                              local_files_only=True).state_dict()
    a = lambda k: sd[k].detach().double().numpy().copy()                     # noqa: E731
    w = {"embed": a("gpt_neox.embed_in.weight"), "unembed": a("embed_out.weight")}
    for l in range(L):
        k = f"gpt_neox.layers.{l}."
        w[f"{l}.qkv"] = a(k + "attention.query_key_value.weight").T            # (d, 3d)
        w[f"{l}.o"] = a(k + "attention.dense.weight").T                        # (H*dh, d)
        w[f"{l}.up"] = a(k + "mlp.dense_h_to_4h.weight").T                     # (d, 4d)
        w[f"{l}.down"] = a(k + "mlp.dense_4h_to_h.weight").T                   # (4d, d)
    return w


def qkv_blocks(qkv: np.ndarray, h: int):
    """Head h's Q, K, V as (d x dh); NeoX packs [h][q,k,v][dh]."""
    base = h * 3 * DH
    return tuple(qkv[:, base + j * DH: base + (j + 1) * DH] for j in range(3))


def norm_srank(sq: np.ndarray):
    """(Frobenius norm, stable rank) from the eigenvalues of M^T M (or of a product with the same non-zero ones)."""
    sq = np.clip(sq.real, 0, None)
    return float(np.sqrt(sq.sum())), float(sq.sum() / sq.max())


def invariants(w: dict) -> dict:
    out = {k: [] for k in ("ov_e2", "ov_norm", "ov_srank", "qk_norm", "qk_srank", "mlp_norm", "mlp_srank")}
    for l in range(L):
        per = {k: [] for k in ("ov_e2", "ov_norm", "ov_srank", "qk_norm", "qk_srank")}
        for h in range(H):
            Q, K, V = qkv_blocks(w[f"{l}.qkv"], h)                            # row convention: x @ V @ O
            O = w[f"{l}.o"][h * DH:(h + 1) * DH]                              # (dh, d)
            core = O @ V                                                      # dh x dh, the non-zero eigenvalues of V O
            lam = np.linalg.eigvals(core)
            p = np.abs(lam) ** 2
            per["ov_e2"].append(float(p[lam.real > 0].sum() / p.sum()))
            n, r = norm_srank(np.linalg.eigvals((V.T @ V) @ (O @ O.T)))
            per["ov_norm"].append(n)
            per["ov_srank"].append(r)
            n, r = norm_srank(np.linalg.eigvals((Q.T @ Q) @ (K.T @ K)))
            per["qk_norm"].append(n)
            per["qk_srank"].append(r)
        for k, v in per.items():
            out[k].append(float(np.median(v)))
        M = w[f"{l}.up"] @ w[f"{l}.down"]                                     # d x d
        n, r = norm_srank(np.linalg.eigvalsh(M.T @ M))
        out["mlp_norm"].append(n)
        out["mlp_srank"].append(r)
    for name in ("embed", "unembed"):
        n, r = norm_srank(np.linalg.eigvalsh(w[name].T @ w[name]))
        out[f"{name}_norm"], out[f"{name}_srank"] = [n], [r]
    return out


def transform(w: dict, rng, scale_v: float = 1.0, rotate: bool = True, permute: bool = True) -> dict:
    """A copy under head, neuron and residual permutations, V/O basis rotations, and V scaled by ``scale_v``."""
    d = D
    res = rng.permutation(d) if permute else np.arange(d)
    out = {"embed": w["embed"][:, res], "unembed": w["unembed"][:, res]}
    for l in range(L):
        heads = rng.permutation(H) if permute else np.arange(H)
        neu = rng.permutation(4 * d) if permute else np.arange(4 * d)
        qkv, o = w[f"{l}.qkv"][res], w[f"{l}.o"][:, res]
        q2, o2 = np.empty_like(qkv), np.empty_like(o)
        for new, old in enumerate(heads):
            Q, K, V = qkv_blocks(qkv, old)
            O = o[old * DH:(old + 1) * DH]
            R = np.linalg.qr(rng.standard_normal((DH, DH)))[0] if rotate else np.eye(DH)
            base = new * 3 * DH
            q2[:, base:base + DH], q2[:, base + DH:base + 2 * DH] = Q, K
            q2[:, base + 2 * DH:base + 3 * DH] = scale_v * V @ R
            o2[new * DH:(new + 1) * DH] = R.T @ O
        out[f"{l}.qkv"], out[f"{l}.o"] = q2, o2
        out[f"{l}.up"] = w[f"{l}.up"][res][:, neu]
        out[f"{l}.down"] = w[f"{l}.down"][neu][:, res]
    return out


def code_sha() -> str:
    return fingerprint(__file__, REPO / "trackC_writeup/x22_step0.py")


def flat(rec: dict) -> dict:
    return {f"{k}.{i}": x for k, v in rec.items() for i, x in enumerate(v)}


def run() -> int:
    def save(name: str, inv: dict, **extra):
        write_record(OUT / f"{name}.json", {"inv": inv, **extra, "code": code_sha()}, require=("inv",),
                     allow_constant={"inv": "a global is a list of one number"})
        print(name, flush=True)

    def have(name: str) -> bool:
        p = OUT / f"{name}.json"
        return p.exists() and json.loads(p.read_text())["code"] == code_sha()

    for step in STEPS:
        for seed in SEEDS:
            name = f"seed{seed}_step{step}"
            if step == 0 and not (have(f"plant_shift_{seed}") and have(f"plant_spread_{seed}") and have(name)):
                w = load(seed, step)
                save(name, invariants(w))
                rng = np.random.default_rng([22, 8, seed])
                save(f"plant_shift_{seed}", invariants(transform(w, rng, 2.0, False, False)))
                f = float(np.exp(rng.normal(0.0, 0.5)))
                save(f"plant_spread_{seed}", invariants(transform(w, rng, f, False, False)), factor=f)
            elif not have(name):
                w = load(seed, step)
                save(name, invariants(w))
                if seed == 1:
                    save("known_1", invariants(transform(w, np.random.default_rng(81))))
    return 0


def words(at0: list, at1: list) -> dict:
    """Per number: the word, from ten records at step 0 and ten after."""
    out = {}
    for key in at0[0]:
        a, b = np.array([r[key] for r in at0]), np.array([r[key] for r in at1])
        delta, s0_, sT = float(b.mean() - a.mean()), float(a.std(ddof=1)), float(b.std(ddof=1))
        if abs(delta) <= MOVED * s0_:
            word = "not moved"
        elif abs(delta) >= SHARED * sT:
            word = "shared"
        elif abs(delta) < APART * sT:
            word = "not shared"
        else:
            word = "partly"
        out[key] = {"word": word, "delta": delta, "s0": s0_, "sT": sT}
    return out


def overall(w: dict) -> tuple:
    moved = [v for v in w.values() if v["word"] != "not moved"]
    share = sum(v["word"] == "shared" for v in moved) / len(moved) if moved else 0.0
    word = "one destination" if share >= 0.75 else "not shared" if share <= 0.25 else "mixed"
    return word, float(share), len(moved)


def read() -> int:
    def get(name: str) -> dict:
        r = json.loads((OUT / f"{name}.json").read_text())
        if r["code"] != code_sha():
            raise RuntimeError(f"{name} is of another code: re-run")
        return flat(r["inv"])

    at0 = [get(f"seed{s}_step0") for s in SEEDS]
    at1 = [get(f"seed{s}_step143000") for s in SEEDS]
    known, ref = get("known_1"), get("seed1_step143000")
    k_gap = max(abs(known[k] - ref[k]) / max(abs(ref[k]), 1e-12) for k in ref)
    if k_gap > 1e-5:
        raise RuntimeError(f"the known answer failed: {k_gap:.2e}")
    shift = words(at0, [get(f"plant_shift_{s}") for s in SEEDS])
    spread = words(at0, [get(f"plant_spread_{s}") for s in SEEDS])
    n_shift = sum(shift[f"ov_norm.{l}"]["word"] == "shared" for l in range(L))
    n_spread = sum(v["word"] == "shared" for v in spread.values())
    w = words(at0, at1)
    word, share, moved = overall(w)
    if n_shift != L or n_spread:
        word = f"refused: planted effect {n_shift}/{L}, planted null {n_spread} shared"
    by_kind = {}
    for key, v in w.items():
        by_kind.setdefault(key.rsplit(".", 1)[0], []).append(v["word"])
    kinds = ("shared", "partly", "not shared", "not moved")
    out = {"word": word, "share_shared_of_moved": share, "moved": moved, "n": len(w),
           "by_invariant": {k: {x: v.count(x) for x in kinds} for k, v in by_kind.items()},
           "n_sT_le_s0": sum(v["sT"] <= v["s0"] for v in w.values()),
           "known_gap": float(k_gap), "planted_effect_shared": n_shift, "planted_null_shared": n_spread,
           "numbers": w, "code": code_sha()}
    write_record(OUT / "reading.json", out, require=("numbers",),
                 allow_constant={"numbers": "words repeat"})
    print(json.dumps({k: v for k, v in out.items() if k != "numbers"}, indent=1))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "read"))
    raise SystemExit({"run": run, "read": read}[ap.parse_args().cmd]())
