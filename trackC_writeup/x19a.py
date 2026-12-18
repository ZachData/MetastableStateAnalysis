"""X19a: H1's three weights-and-records checks (`design-X19.md` "X19a", frozen before any output).

    METS_DATA=<main>/data HF_HOME=… python -m trackC_writeup.x19a pass [--run pythia-410m] [--steps …]   # GPU, resumable
    METS_DATA=<main>/data python -m trackC_writeup.x19a gate      # CPU; refuses the read until it passes
    METS_DATA=<main>/data python -m trackC_writeup.x19a read

Per head: rho (the projector cosine of the raw OV map), bunching B, the imaginary share, E2 of the raw and the
effective map M~ = O V Gamma Pi; per head and prompt a(u_hat), a(pc) and p (their rank among 200 random directions);
per head the normalised attention entropy H (mean over prompts and query positions t >= 16).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from core.records import write_record

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("METS_DATA", REPO / "data"))
OUT = DATA / "trackC" / "x19" / "2026-12-16-a"
U1 = DATA / "trackC" / "c10" / "2026-12-10-u1" / "e2"
C5U2 = DATA / "trackC" / "c5" / "2026-10-24-u2" / "seed0"

RUNS = ("pythia-410m", "pythia-160m")
POLY = (0, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000, 2000, 4000, 8000, 16000, 32000, 54000, 143000)
SEED = 20261216
N_DIR = 200
N_BOOT = 5000
N_PERM = 5000
T_MIN = 16                                     # placed: query positions with at least 16 keys
E2_TOL = 1e-9                                  # placed: the same float64 eigvals on the same weights
MEAN_TOL = 1e-4                                # placed: float32 passes on one device, relative


class Refused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256((REPO / "trackC_writeup/x19a.py").read_bytes()).hexdigest()[:12]


# ---------------------------------------------------------------- statistics (pure numpy; tested)


def e2_of(core: np.ndarray) -> float:
    from trackC_writeup.c9_u2 import attractive_fraction
    return attractive_fraction(core)


def rho(M: np.ndarray, Q: np.ndarray) -> float:
    """<M, P> / (||P||_F ||M||_F) with P = Q Q^T, Q (d, k) orthonormal: -1 iff M = -c P."""
    k = Q.shape[1]
    num = float(np.trace(Q.T @ M @ Q))
    return num / (np.sqrt(k) * max(float(np.linalg.norm(M)), 1e-300))


def bunching(eigs: np.ndarray) -> float:
    return float(abs(eigs.sum()) ** 2 / (len(eigs) * max(float((np.abs(eigs) ** 2).sum()), 1e-300)))


def im_share(eigs: np.ndarray) -> float:
    return float((eigs.imag ** 2).sum() / max(float((np.abs(eigs) ** 2).sum()), 1e-300))


def cosine_write(A: np.ndarray, B: np.ndarray, U: np.ndarray) -> np.ndarray:
    """a(u) = <u, A B u> / ||A B u|| for each unit column u of U (d, n)."""
    W = A @ (B @ U)
    return (U * W).sum(0) / np.maximum(np.linalg.norm(W, axis=0), 1e-300)


def directions(d: int, n: int = N_DIR, seed: int = SEED) -> np.ndarray:
    """n random unit directions, Gaussian then centred (Pi), as columns."""
    V = np.random.default_rng(seed).standard_normal((d, n))
    V -= V.mean(0, keepdims=True)
    return V / np.linalg.norm(V, axis=0, keepdims=True)


def p_of(a_u: np.ndarray, a_v: np.ndarray) -> np.ndarray:
    """Share of the random directions' a(v) at or below each a(u)."""
    return (a_v[None, :] <= np.asarray(a_u)[:, None]).mean(1)


def norm_entropy(att: np.ndarray, t_min: int = T_MIN) -> np.ndarray:
    """att (H, T, T) causal rows; per head the mean over t >= t_min of entropy / log(t + 1)."""
    H, T, _ = att.shape
    out = np.zeros(H)
    ts = np.arange(t_min, T)
    for t in ts:
        a = np.clip(att[:, t, : t + 1].astype(np.float64), 1e-300, None)
        out += -(a * np.log(a)).sum(1) / np.log(t + 1)
    return out / len(ts)


def boot_median_ci(x: np.ndarray, rng, n: int = N_BOOT) -> Tuple[float, float]:
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    m = np.median(x[idx], axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def boot_median_ci_rows(X: np.ndarray, rng, n: int = N_BOOT) -> Tuple[float, float]:
    """Rows (heads) resampled, each row's columns (prompts) kept; the median over all cells."""
    X = np.asarray(X, float)
    idx = rng.integers(0, X.shape[0], size=(n, X.shape[0]))
    m = np.array([np.median(X[i]) for i in idx])
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def _ranks(x: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata
    return rankdata(x)


def within_layer_spearman(S: np.ndarray, R: np.ndarray) -> float:
    """S, R (layers, heads): ranks inside each layer, centred, pooled Pearson."""
    rs = np.concatenate([_ranks(s) - _ranks(s).mean() for s in S])
    rr = np.concatenate([_ranks(r) - _ranks(r).mean() for r in R])
    return float((rs * rr).sum() / max(np.sqrt((rs ** 2).sum() * (rr ** 2).sum()), 1e-300))


def perm_p(S: np.ndarray, R: np.ndarray, rng, n: int = N_PERM) -> Tuple[float, float]:
    obs = within_layer_spearman(S, R)
    ge = 0
    for _ in range(n):
        Rp = np.array([rng.permutation(r) for r in R])
        ge += within_layer_spearman(S, Rp) >= obs
    return obs, (1 + ge) / (1 + n)


def label_rho(lo: float, hi: float) -> str:
    if hi <= -0.5:
        return "projector-shaped"
    if lo > -0.25:
        return "spread"
    if lo > -0.5 and hi <= -0.25:
        return "partial"
    return "not separated"


def label_p(lo: float, hi: float) -> str:
    if hi <= 0.10:
        return "targets the shared component"
    if hi >= 0.5 and lo <= 0.5 or lo > 0.5:
        return "no more than a random direction"
    return "partial"


def label_track(r: float, p: float) -> str:
    return "recovery tracks sharpening" if (r > 0 and p < 0.05) else "not tracked"


# ---------------------------------------------------------------- weights


def head_factors(layer, n_heads: int):
    """Per head: O_h (d, dh), V_h (dh, d) raw, gamma (d,), as float64."""
    from core.pythia_weights import split_qkv_from_layer
    q = split_qkv_from_layer(layer)
    V = np.asarray(q["V"], np.float64)
    O = layer.attention.dense.weight.detach().cpu().double().numpy()
    g = layer.input_layernorm.weight.detach().cpu().double().numpy()
    dh = q["_geometry"]["head_size"]
    if q["_geometry"]["num_heads"] != n_heads:
        raise Refused("head count")
    return [(O[:, h * dh:(h + 1) * dh], V[h * dh:(h + 1) * dh]) for h in range(n_heads)], g


def eff_B(Vh: np.ndarray, g: np.ndarray) -> np.ndarray:
    """V_h Gamma Pi (dh, d)."""
    B = Vh * g[None, :]
    return B - B.mean(1, keepdims=True)


def weight_stats(model) -> dict:
    """Per layer, per head: e2 raw, e2 eff, rho raw, rho eff, B, Im share (raw core)."""
    cfg = model.config
    out = {k: [] for k in ("e2", "e2_eff", "rho", "rho_eff", "bunch", "im")}
    for layer in model.gpt_neox.layers:
        heads, g = head_factors(layer, cfg.num_attention_heads)
        row = {k: [] for k in out}
        for O, V in heads:
            core = V @ O
            eg = np.linalg.eigvals(core)
            Q, _ = np.linalg.qr(O)
            Be = eff_B(V, g)
            row["e2"].append(e2_of(core))
            row["e2_eff"].append(e2_of(Be @ O))
            row["rho"].append(rho(O @ V, Q))
            row["rho_eff"].append(rho(O @ Be, Q))
            row["bunch"].append(bunching(eg))
            row["im"].append(im_share(eg))
        for k in out:
            out[k].append(row[k])
    return out


# ---------------------------------------------------------------- the pass (GPU)


def rec_path(out: Path, run: str, step: int) -> Path:
    return out / run / f"step{step}.json"


def npz_path(out: Path, run: str, step: int) -> Path:
    return out / run / f"step{step}_dirs.npz"


def one_prompt(model, tok, prompt: str, device):
    import torch
    from core.config import PROMPTS
    from trackA_force.a5_seeds import MAX_TOKENS
    enc = tok(PROMPTS[prompt], return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
    with torch.no_grad():
        o = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True, output_attentions=True)
    if o.attentions is None or any(a is None for a in o.attentions):
        raise Refused("no attentions (not eager)")
    L = len(o.attentions)
    means, pcs, ent = [], [], []
    for li in range(L + 1):
        H = o.hidden_states[li][0].double()
        U = H / H.norm(dim=1, keepdim=True)
        m = U.mean(0)
        means.append(m.cpu().numpy())
        if li < L:
            C = (U - m).cpu().numpy()
            pcs.append(np.linalg.svd(C, full_matrices=False)[2][0])
    for li in range(L):
        ent.append(norm_entropy(o.attentions[li][0].float().cpu().numpy()))
    return np.array(means), np.array(pcs), np.array(ent), len(enc["input_ids"][0])


def head_dirs(model, means: np.ndarray, pcs: np.ndarray, Vrand: np.ndarray) -> dict:
    """Per layer, head, prompt: a(u_hat), a(pc), p(u_hat), p(pc). means (P, L+1, d), pcs (P, L, d)."""
    cfg = model.config
    out = {k: [] for k in ("a_u", "a_pc", "p_u", "p_pc")}
    for li, layer in enumerate(model.gpt_neox.layers):
        heads, g = head_factors(layer, cfg.num_attention_heads)
        U = means[:, li, :].T
        U = U / np.linalg.norm(U, axis=0, keepdims=True)
        Pc = pcs[:, li, :].T
        row = {k: [] for k in out}
        for O, V in heads:
            Be = eff_B(V, g)
            av = cosine_write(O, Be, Vrand)
            au = cosine_write(O, Be, U)
            ap = cosine_write(O, Be, Pc)
            row["a_u"].append(au.tolist())
            row["a_pc"].append(ap.tolist())
            row["p_u"].append(p_of(au, av).tolist())
            row["p_pc"].append(p_of(ap, av).tolist())
        for k in out:
            out[k].append(row[k])
    return out


def _snapshot(run: str, step: int) -> Path:
    from trackC_writeup.c10_u1 import path_of
    return path_of(run, step)


def known_e2(run: str, step: int, e2) -> float:
    f = U1 / run / f"step{step}.json"
    ref = np.asarray(json.loads(f.read_text())["e2"], float)
    err = float(np.abs(np.asarray(e2, float) - ref).max())
    if err > E2_TOL:
        raise Refused(f"{run} {step}: E2 differs from C10 U1 by {err:.2e}")
    return err


def known_means(step: int, means: np.ndarray) -> float:
    f = C5U2 / f"step{step}.npz"
    ref = np.load(f)["m"]
    err = float((np.abs(means - ref).max(-1) / np.linalg.norm(ref, axis=-1)).max())
    if err > MEAN_TOL:
        raise Refused(f"410m {step}: unit mean differs from c5 u2 by {err:.2e}")
    return err


def check_populated(rec: dict) -> None:
    for k in ("e2", "rho", "H", "p_u"):
        x = np.asarray(rec[k], float)
        if x.size == 0 or not np.all(np.isfinite(x)):
            raise Refused(f"{rec['run']} {rec['step']}: {k} empty or not finite")
    H = np.asarray(rec["H"], float)
    if H.min() < 0 or H.max() > 1 + 1e-9:
        raise Refused(f"{rec['run']} {rec['step']}: entropy outside [0, 1]")


def run_pass(a) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from transformers import AutoTokenizer
    from trackA_force.a1a import V1
    from trackA_force.a5_seeds import TOKENIZER
    from trackC_writeup.c4_read import load_local
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise SystemExit("refusing: no CUDA device")
    device = torch.device("cuda")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_record(out / "plan.json", {"design": "trackC_writeup/design-X19.md \"X19a\"", "code": code_sha(),
                 "runs": list(a.runs), "steps": list(a.steps), "prompts": list(V1), "dtype": "float32 forward, float64 statistics",
                 "tf32": False, "n_dir": N_DIR, "seed": SEED, "t_min": T_MIN,
                 "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
                 "hf_home": os.environ.get("HF_HOME", "")}, require=["steps"])
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    for run in a.runs:
        (out / run).mkdir(exist_ok=True)
        for step in a.steps:
            f = rec_path(out, run, step)
            if f.exists() and npz_path(out, run, step).exists():   # a resume hit needs both files (CodeRabbit on #486)
                if json.loads(f.read_text()).get("code") != code_sha():
                    raise Refused(f"{f} was written by other code")
                continue
            t0 = time.time()
            src = _snapshot(run, step)
            wsha = weights_sha(src)                          # before the load: the bytes the model is built from
            model = load_local(src, device)
            ws = weight_stats(model)
            ke2 = known_e2(run, step, ws["e2"])
            means, pcs, ents, ns = [], [], [], []
            for p in V1:
                m, pc, e, n = one_prompt(model, tok, p, device)
                means.append(m); pcs.append(pc); ents.append(e); ns.append(n)
            means, pcs = np.array(means), np.array(pcs)
            km = known_means(step, means) if (run == "pythia-410m" and step in (0, 1000, 143000)) else None
            Vr = directions(means.shape[-1])
            hd = head_dirs(model, means, pcs, Vr)
            del model
            torch.cuda.empty_cache()
            np.savez_compressed(npz_path(out, run, step), means=means, pcs=pcs)
            rec = {"run": run, "step": step, "code": code_sha(), "src": str(src), "weights_sha256": wsha,
                   "n_tokens": ns,
                   "known": {"e2_max_abs": ke2, "mean_max_rel": km}, **ws,
                   "H": np.mean(ents, 0).tolist(), "H_prompt": np.array(ents).tolist(), **hd}
            check_populated(rec)
            write_record(f, rec, require=(("e2",), ("H",)), indent=None)
            print(json.dumps({"run": run, "step": step, "known_e2": ke2, "known_mean": km,
                              "s": round(time.time() - t0, 1)}), flush=True)
    return 0


# ---------------------------------------------------------------- reading


def load(out: Path, run: str) -> Dict[int, dict]:
    recs = {}
    for s in POLY:
        f = rec_path(out, run, s)
        if not f.exists():
            raise Refused(f"{run}: no record at {s}")
        r = json.loads(f.read_text())
        recs[s] = r
    if len({r["code"] for r in recs.values()}) != 1:
        raise Refused(f"{run}: records from more than one code")
    return recs


def SR(recs: Dict[int, dict]) -> Tuple[np.ndarray, np.ndarray]:
    """S, R as (layers, heads)."""
    H1000, H143 = np.asarray(recs[1000]["H"]), np.asarray(recs[143000]["H"])
    E = np.stack([np.asarray(recs[s]["e2"]) for s in POLY])          # (steps, L, H)
    win = [i for i, s in enumerate(POLY) if 512 <= s <= 4000]
    R = E[-1] - E[win].min(0)
    return H1000 - H143, R


def weights_sha(src) -> str:
    """The checkpoint's contents: sha256 over its config and weight files, in name order (CodeRabbit on #486, round 2:
    equal E2 does not show equal weights, e.g. a LayerNorm change). As `x19p_nn.weights_sha`."""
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


def gate_inputs(out: Path) -> Dict[str, str]:
    """The identities of what the gate calibrates on: the 410m step-1000 directions and the 410m records whose
    entropies give (3)'s ranks (CodeRabbit on #485: the read accepts a gate only on these same inputs)."""
    files = [npz_path(out, "pythia-410m", 1000)] + [rec_path(out, "pythia-410m", s) for s in POLY]
    return {Path(f).name: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12] for f in files}


def gate(a) -> int:
    """Planted effect and null for (1)-(3) on the real step-1000 weights and pass; writes gate.json."""
    from trackC_writeup.c4_read import load_local
    out = Path(a.out)
    rng = np.random.default_rng(SEED + 1)
    model = load_local(_snapshot("pythia-410m", 1000), "cpu")
    L = model.config.num_hidden_layers
    dirs = np.load(npz_path(out, "pythia-410m", 1000))
    means = dirs["means"]
    d = means.shape[-1]
    res = {"code": code_sha(), "inputs": gate_inputs(out)}
    # the gate's checkpoint is the pass's: its per-head E2 equals the step-1000 record's (CodeRabbit on #486)
    e2_now = np.asarray(weight_stats(model)["e2"], float)
    r1000 = json.loads(rec_path(out, "pythia-410m", 1000).read_text())
    e2_rec = np.asarray(r1000["e2"], float)
    if weights_sha(_snapshot("pythia-410m", 1000)) != r1000.get("weights_sha256"):    # the bytes (round 2)
        raise Refused("the step-1000 checkpoint's bytes are not the pass's (or the record predates the digest)")
    res["same_weights_sha"] = True
    res["same_weights_e2_max"] = float(np.abs(e2_now - e2_rec).max())                # a numerical cross-check
    if res["same_weights_e2_max"] > 1e-9:
        raise Refused(f"the step-1000 checkpoint is not the pass's (E2 differs by {res['same_weights_e2_max']:.2e})")
    # (1)
    rp, rg = [], []
    for li, layer in enumerate(model.gpt_neox.layers):
        heads, g = head_factors(layer, model.config.num_attention_heads)
        O, V = heads[0]
        Q, _ = np.linalg.qr(O)
        dh = Q.shape[1]
        c = 1.0
        N = rng.standard_normal((d, d))
        N *= c * np.sqrt(dh) / np.linalg.norm(N)
        rp.append(rho(-c * (Q @ Q.T) + N, Q))
        rg.append(rho(rng.standard_normal((d, d)), Q))
    res["g1_planted"] = [float(min(rp)), float(max(rp))]
    res["g1_gauss_absmax"] = float(np.max(np.abs(rg)))
    ok1 = max(abs(r + np.sqrt(0.5)) for r in rp) <= 0.02 and res["g1_gauss_absmax"] < 0.2
    # (2)
    Vr = directions(d)
    pe, pn = [], []
    for li, layer in enumerate(model.gpt_neox.layers):
        heads, g = head_factors(layer, model.config.num_attention_heads)
        U = means[:, li, :].T
        U = U / np.linalg.norm(U, axis=0, keepdims=True)
        dh = heads[0][0].shape[1]
        Ga, Gb = rng.standard_normal((d, dh)), rng.standard_normal((dh, d))
        Gb -= Gb.mean(1, keepdims=True)
        s = np.linalg.norm(Ga @ Gb)
        for j in range(U.shape[1]):
            u = U[:, j:j + 1]
            A = np.hstack([-u, Ga / s])
            B = np.vstack([u.T, Gb])
            pe.append(float(p_of(cosine_write(A, B, u), cosine_write(A, B, Vr))[0]))
        R = rng.standard_normal((d, U.shape[1]))
        R -= R.mean(0, keepdims=True)
        R /= np.linalg.norm(R, axis=0, keepdims=True)
        for O, V in heads:
            Be = eff_B(V, g)
            pn.append(float(np.median(p_of(cosine_write(O, Be, R), cosine_write(O, Be, Vr)))))
    res["g2_planted_max"] = float(max(pe))
    res["g2_null_median"] = float(np.median(pn))
    ok2 = res["g2_planted_max"] <= 0.05 and 0.35 <= res["g2_null_median"] <= 0.65
    # (3) on the real S, R's shape
    recs = load(out, "pythia-410m")
    S, _ = SR(recs)
    z = np.array([_ranks(s) for s in S], float)
    Rpl = z + rng.standard_normal(z.shape) * z.std() * 0.9
    r_pl, p_pl = perm_p(S, Rpl, rng, 1000)
    nulls = []
    for _ in range(20):
        Rn = np.array([rng.permutation(r) for r in Rpl])
        nulls.append(label_track(*perm_p(S, Rn, rng, 1000)))
    res["g3_planted"] = {"r": r_pl, "p": p_pl, "label": label_track(r_pl, p_pl)}
    res["g3_null_not_tracked"] = int(sum(l == "not tracked" for l in nulls))
    ok3 = res["g3_planted"]["label"] == "recovery tracks sharpening" and res["g3_null_not_tracked"] >= 17
    res["pass"] = bool(ok1 and ok2 and ok3)
    res["parts"] = {"1": bool(ok1), "2": bool(ok2), "3": bool(ok3)}
    write_record(out / "gate.json", res, require=(("g1_planted",),))
    print(json.dumps(res, indent=1))
    return 0 if res["pass"] else 2


def timing(recs: Dict[int, dict]) -> dict:
    """The design's last beside, per head (added 2026-12-17 after CodeRabbit on #486: the first read gave only per-step
    medians, which cannot date single heads): the POLY interval of the steepest E2 rise and of the steepest entropy
    fall, as interval indices (i: POLY[i] → POLY[i + 1]); the E2 fall (the turn) beside. Description, no rule."""
    E = np.stack([np.asarray(recs[s]["e2"], float) for s in POLY]).reshape(len(POLY), -1)
    Hs = np.stack([np.asarray(recs[s]["H"], float) for s in POLY]).reshape(len(POLY), -1)
    dE, dH = np.diff(E, axis=0), np.diff(Hs, axis=0)
    rise, fall, hfall = dE.argmax(0), dE.argmin(0), dH.argmin(0)
    iv = [f"{POLY[i]}→{POLY[i + 1]}" for i in range(len(POLY) - 1)]
    def summ(x):
        d = x - hfall
        return {"same_interval": float((d == 0).mean()), "within_one": float((np.abs(d) <= 1).mean()),
                "median_offset": float(np.median(d)), "modal": iv[int(np.bincount(x).argmax())]}
    return {"n_heads": int(E.shape[1]), "intervals": iv, "H_fall_modal": iv[int(np.bincount(hfall).argmax())],
            "e2_rise_vs_H_fall": summ(rise), "e2_fall_vs_H_fall": summ(fall)}


def read_run(recs: Dict[int, dict], rng, run: str) -> dict:
    E1000 = np.asarray(recs[1000]["e2"]).ravel()
    out = {"run": run}
    # (1)
    for s in (0, 1000, 143000):
        r = np.asarray(recs[s]["rho"]).ravel()
        lo, hi = boot_median_ci(r, rng)
        out[f"rho_{s}"] = {"median": float(np.median(r)), "ci": [lo, hi], "label": label_rho(lo, hi),
                           "median_eff": float(np.median(np.asarray(recs[s]["rho_eff"]).ravel())),
                           "bunch": float(np.median(np.asarray(recs[s]["bunch"]).ravel())),
                           "im": float(np.median(np.asarray(recs[s]["im"]).ravel()))}
    out["e2_1000"] = {"raw_median": float(np.median(E1000)),
                      "eff_median": float(np.median(np.asarray(recs[1000]["e2_eff"]).ravel()))}
    # (2)
    rep = E1000 < 0.5
    out["n_repulsive_1000"] = int(rep.sum())
    for s in (512, 1000, 2000):
        for key in ("p_u", "p_pc"):
            P = np.asarray(recs[s][key]).reshape(-1, 7)
            Ps = P[np.asarray(recs[s]["e2"]).ravel() < 0.5] if s != 1000 else P[rep]
            if len(Ps) == 0:
                out[f"{key}_{s}"] = {"n": 0}
                continue
            lo, hi = boot_median_ci_rows(Ps, rng)
            A = np.asarray(recs[s]["a_u" if key == "p_u" else "a_pc"]).reshape(-1, 7)
            A = A[np.asarray(recs[s]["e2"]).ravel() < 0.5]
            out[f"{key}_{s}"] = {"n": int(len(Ps)), "median": float(np.median(Ps)), "ci": [lo, hi],
                                 "label": label_p(lo, hi), "a_median": float(np.median(A))}
    # (3)
    S, R = SR(recs)
    r_obs, p_obs = perm_p(S, R, rng)
    from scipy.stats import spearmanr
    out["track"] = {"r_within": r_obs, "p": p_obs, "label": label_track(r_obs, p_obs),
                    "r_pooled": float(spearmanr(S.ravel(), R.ravel())[0])}
    H143 = np.asarray(recs[143000]["H"])
    Hl = H143.mean(1)
    order = np.argsort(-Hl)
    out["H143_by_layer"] = [round(float(x), 4) for x in Hl]
    out["layers_1_2_rank_most_diffuse"] = [int(np.where(order == l)[0][0]) + 1 for l in (1, 2)]
    out["H_median_by_step"] = {s: float(np.median(np.asarray(recs[s]["H"]))) for s in POLY}
    out["e2_median_by_step"] = {s: float(np.median(np.asarray(recs[s]["e2"]))) for s in POLY}
    out["timing_beside"] = timing(recs)
    return out


def read(a) -> int:
    out = Path(a.out)
    g = json.loads((out / "gate.json").read_text()) if (out / "gate.json").exists() else None
    if not g or not g.get("pass") or g.get("code") != code_sha():
        raise Refused("no passed gate from this code: run `gate` first")
    if g.get("inputs") != gate_inputs(out):
        raise Refused("the gate was calibrated on other inputs than the pass in --out: run `gate` again")
    rng = np.random.default_rng(SEED + 2)
    res = {"code": code_sha(), "gate": "pass"}
    res["410m"] = read_run(load(out, "pythia-410m"), rng, "pythia-410m")
    res["160m"] = read_run(load(out, "pythia-160m"), rng, "pythia-160m")
    r = res["410m"]
    votes = [r["rho_1000"]["label"] in ("projector-shaped", "partial"),
             r["p_u_1000"].get("label") == "targets the shared component",
             r["track"]["label"] == "recovery tracks sharpening"]
    res["h1_votes"] = sum(votes)
    res["worth_causal_test"] = bool(sum(votes) >= 2)
    write_record(out / "reading.json", res, require=(("410m",),))
    print(json.dumps(res, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("pass", "gate", "read"))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--runs", nargs="+", default=list(RUNS))
    ap.add_argument("--steps", nargs="+", type=int, default=list(POLY))
    a = ap.parse_args(argv)
    return {"pass": run_pass, "gate": gate, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
