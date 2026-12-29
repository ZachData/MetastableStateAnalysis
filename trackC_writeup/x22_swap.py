"""
X22 unit B1 (design-X22b.md): X4, the shared vector removed from step 8's states; X5, parts of the first updates
added to step 0's weights. pythia-410m seeds 3, 8, 9. CPU, the forward of x22_step0.

    python -m trackC_writeup.x22_swap run     # one record a seed; resumes
    python -m trackC_writeup.x22_swap read
"""
import argparse
import json
from pathlib import Path

import numpy as np

from core.record_load import fingerprint
from core.records import write_record
from trackC_writeup import x22_step0 as s0

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data/trackC/x22/swap"
SEEDS, COUNTED = (3, 8, 9), (3, 8)
HUBS = (REPO / "data/hf/hub", REPO.parent / "Mets_hdd_storage/x22_hub")
TOL, REL_K1, REL_K2 = 1e-3, 1e-4, 1e-5
LINS = {"qkv": "attention.query_key_value", "att_out": "attention.dense",
        "mlp_in": "mlp.dense_h_to_4h", "mlp_out": "mlp.dense_4h_to_h"}
NORMS = {"ln1": "input_layernorm", "ln2": "post_attention_layernorm"}


def load(seed: int, step: int) -> dict:
    """{name: float32 array} of one checkpoint, matrices as (input x output)."""
    from transformers import AutoModelForCausalLM

    repo = f"EleutherAI/pythia-410m-seed{seed}"
    cache = next(h for h in HUBS if (h / f"models--{repo.replace('/', '--')}" / "refs" / f"step{step}").exists())
    sd = AutoModelForCausalLM.from_pretrained(repo, revision=f"step{step}", cache_dir=cache,
                                              local_files_only=True).state_dict()
    a = lambda k: sd[k].detach().float().numpy().copy()                      # noqa: E731
    w = {"embed": a("gpt_neox.embed_in.weight"),
         "final.g": a("gpt_neox.final_layer_norm.weight"), "final.b": a("gpt_neox.final_layer_norm.bias")}
    for l in range(s0.L):
        k = f"gpt_neox.layers.{l}."
        for n, m in LINS.items():
            w[f"{l}.{n}.w"], w[f"{l}.{n}.b"] = a(k + m + ".weight").T, a(k + m + ".bias")
        for n, m in NORMS.items():
            w[f"{l}.{n}.g"], w[f"{l}.{n}.b"] = a(k + m + ".weight"), a(k + m + ".bias")
    return w


def layout(w: dict, vocab: list) -> dict:
    """x22_step0.states' layout, the embedding cut to the prompts' tokens."""
    layers = [{**{n: (w[f"{l}.{n}.w"], w[f"{l}.{n}.b"]) for n in LINS},
               **{n: (w[f"{l}.{n}.g"], w[f"{l}.{n}.b"]) for n in NORMS}} for l in range(s0.L)]
    return {"embed": w["embed"][vocab], "layers": layers, "final": (w["final.g"], w["final.b"])}


def is_matrix(name: str) -> bool:
    return name == "embed" or name.endswith(".w")


def top_one(M: np.ndarray):
    """(sigma, u, v): the largest singular triple, by the Gram matrix of the smaller side."""
    if M.shape[0] < M.shape[1]:
        s, v, u = top_one(M.T)
        return s, u, v
    X = M.astype(np.float64)
    w, V = np.linalg.eigh(X.T @ X)
    v = V[:, -1]
    s = float(np.sqrt(max(w[-1], 0.0)))
    u = X @ v / s if s > 0 else np.zeros(len(X))
    return s, u, v


def parts(w0: dict, w8: dict, rng) -> dict:
    """The weight sets of X5: A (rank one of each matrix change, and every bias change), B (the rest),
    R (random rank one and random vectors of the same sizes), AB (both, K2)."""
    out = {k: {} for k in ("A", "B", "R", "AB")}
    for name, a in w0.items():
        d = w8[name] - a
        if is_matrix(name):
            s, u, v = top_one(d)
            one = (s * np.outer(u, v)).astype(np.float32)
            ru, rv = rng.standard_normal(d.shape[0]), rng.standard_normal(d.shape[1])
            rand = (s * np.outer(ru / np.linalg.norm(ru), rv / np.linalg.norm(rv))).astype(np.float32)
            add = {"A": one, "B": d - one, "R": rand, "AB": d}
        elif name.endswith(".b"):
            r = rng.standard_normal(d.shape)
            rand = (np.linalg.norm(d) * r / np.linalg.norm(r)).astype(np.float32)
            add = {"A": d, "B": None, "R": rand, "AB": d}
        else:                                                    # a LayerNorm weight
            add = {"A": None, "B": d, "R": None, "AB": d}
        for k, x in add.items():
            out[k][name] = a if x is None else a + x
    return out


def run_states(w: dict, rows: dict, vocab: list) -> dict:
    W = layout(w, vocab)
    return {p: s0.states(r, W) for p, r in rows.items()}


def e1s(states: dict) -> dict:
    return {p: [s0.e1_of(X) for X in xs] for p, xs in states.items()}


def count(e1: dict) -> dict:
    """V at 1e-3 and 1e-5, S (summed relative falls), and where, over the prompts."""
    rel = {p: (np.array(e[:-1]) - np.array(e[1:])) / np.array(e[:-1]) for p, e in e1.items()}
    return {"v": int(sum((r > TOL).sum() for r in rel.values())),
            "v5": int(sum((r > 1e-5).sum() for r in rel.values())),
            "s": float(sum(r[r > 0].sum() for r in rel.values())),
            "layers": [int(i + 1) for r in rel.values() for i in np.flatnonzero(r > TOL)],
            "e1": e1}


def project(states: dict, u: np.ndarray) -> dict:
    return {p: [X - np.outer(X @ u, u).astype(np.float32) for X in xs] for p, xs in states.items()}


def control(states: dict, u: np.ndarray, rng) -> dict:
    """From token i, its own component's length along its own fixed random unit vector (orthogonal to u)."""
    out = {}
    for p, xs in states.items():
        r = rng.standard_normal(xs[0].shape)
        r -= np.outer(r @ u, u)
        r /= np.linalg.norm(r, axis=1, keepdims=True)
        out[p] = [X - ((X @ u)[:, None] * r).astype(np.float32) for X in xs]
    return out


def plant(states: dict, u: np.ndarray) -> dict:
    """Every token gets a shared a*u, a its own norm."""
    return {p: [X + (np.linalg.norm(X, axis=1, keepdims=True) * u[None, :]).astype(np.float32) for X in xs]
            for p, xs in states.items()}


def code_sha() -> str:
    return fingerprint(__file__, REPO / "trackC_writeup/x22_step0.py", REPO / "tools/init_energy.py",
                       REPO / "core/metrics.py")


def a5(seed: int, step: int) -> dict:
    from trackA_force.a1a import V1
    d = REPO / f"data/trackA/a5/2026-10-20-u2/seed{seed}/records"
    return {p: json.loads((d / f"step{step}_{p}.json").read_text()) for p in V1}


def gap(e1: dict, ref: dict) -> float:
    return float(max(np.max(np.abs(np.array(e1[p]) - np.array(ref[p])) / np.abs(np.array(ref[p]))) for p in e1))


def one_seed(seed: int, rows: dict, vocab: list) -> dict:
    rng = np.random.default_rng([22, seed])
    w = {st: load(seed, st) for st in (0, 4, 8)}
    states = {st: run_states(w[st], rows, vocab) for st in (0, 4, 8)}
    got = {f"step{st}": count(e1s(states[st])) for st in (0, 4, 8)}
    k1 = {}
    for st in (0, 4, 8):
        rec = a5(seed, st)
        ref = {p: r["e1"] for p, r in rec.items()}
        k1[f"step{st}"] = {"gap": gap(got[f"step{st}"]["e1"], ref), "v_record": count(ref)["v"],
                           "v": got[f"step{st}"]["v"]}
    k1_pass = all(v["gap"] <= REL_K1 and v["v"] == v["v_record"] for v in k1.values())

    u = sum(w[8][f"{l}.att_out.b"].astype(np.float64) + w[8][f"{l}.mlp_out.b"] for l in range(s0.L))
    u_norm = float(np.linalg.norm(u))
    u = u / u_norm
    x4 = {"proj8": count(e1s(project(states[8], u))), "ctrl8": count(e1s(control(states[8], u, rng))),
          "proj4": count(e1s(project(states[4], u)))}
    planted = plant(states[4], u)
    x4["plant4"] = count(e1s(planted))
    x4["plant4_proj"] = count(e1s(project(planted, u)))
    share = {p: [float(np.median(np.abs(X @ u) / np.linalg.norm(X, axis=1))) for X in xs]
             for p, xs in states[8].items()}

    sets = parts(w[0], w[8], rng)
    x5 = {k: count(e1s(run_states(v, rows, vocab))) for k, v in sets.items()}
    k2 = gap(x5["AB"]["e1"], got["step8"]["e1"])
    sv = {n: top_one(w[8][n] - w[0][n])[0] / max(float(np.linalg.norm(w[8][n] - w[0][n])), 1e-30)
          for n in w[0] if is_matrix(n)}
    return {"seed": seed, "base": got, "k1": k1, "k1_pass": bool(k1_pass), "k2_gap": k2, "k2_pass": bool(k2 <= REL_K2),
            "u_bias_norm": u_norm, "median_share_along_u": share, "x4": x4, "x5": x5,
            "rank_one_share_of_change": sv, "code": code_sha()}


def run() -> int:
    recs = s0.real_records()
    rows, vocab = s0.prompt_rows(recs)
    for seed in SEEDS:
        path = OUT / f"seed{seed}.json"
        if path.exists() and json.loads(path.read_text())["code"] == code_sha():
            continue
        r = one_seed(seed, rows, vocab)
        write_record(path, r, require=("base", "x4", "x5"),
                     allow_constant={"base": "counts may coincide", "x4": "counts may coincide",
                                     "x5": "counts may coincide"})
        print(seed, "K1", r["k1_pass"], "K2", r["k2_pass"], {k: v["v"] for k, v in r["base"].items()},
              {k: v["v"] for k, v in r["x4"].items()}, {k: v["v"] for k, v in r["x5"].items()}, flush=True)
    return 0


def word_x4(base4: int, x4: dict) -> str:
    half = int(np.ceil(base4 / 2))
    if x4["ctrl8"]["v"] >= half:
        return "no reading: the control returns them"
    if x4["proj8"]["v"] >= half:
        return "hidden by the shared vector"
    return "not hidden" if x4["proj8"]["v"] <= 1 else "partly"


def word_x5(v0: int, x5: dict) -> str:
    bar = v0 // 4
    a, b, r = (x5[k]["v"] <= bar for k in ("A", "B", "R"))
    if r:
        return "no attribution"
    if a and b:
        return "either alone"
    if a:
        return "the rank-one and bias part"
    return "the rest" if b else "only both"


def overall(words: dict) -> str:
    w = {words[s] for s in COUNTED}
    return w.pop() if len(w) == 1 else "mixed"


def read() -> int:
    recs = {s: json.loads((OUT / f"seed{s}.json").read_text()) for s in SEEDS}
    if any(r["code"] != code_sha() for r in recs.values()):
        raise RuntimeError("a record is of another code: re-run")
    if not all(r["k1_pass"] and r["k2_pass"] for r in recs.values()):
        raise RuntimeError("K1 or K2 failed: no reading")
    w4, w5, planted = {}, {}, {}
    for s, r in recs.items():
        v4 = r["base"]["step4"]["v"]
        planted[s] = bool(r["x4"]["plant4"]["v"] < v4 and r["x4"]["plant4_proj"]["v"] >= v4 - 1)
        w4[s] = word_x4(v4, r["x4"]) if planted[s] else "refused: the planted effect failed"
        w5[s] = word_x5(r["base"]["step0"]["v"], r["x5"])
    out = {"x4_words": {str(s): w4[s] for s in w4}, "x5_words": {str(s): w5[s] for s in w5},
           "x4_overall": overall(w4), "x5_overall": overall(w5), "planted": {str(s): planted[s] for s in planted},
           "v": {str(s): {**{k: v["v"] for k, v in r["base"].items()}, **{k: v["v"] for k, v in r["x4"].items()},
                          **{k: v["v"] for k, v in r["x5"].items()}} for s, r in recs.items()},
           "s": {str(s): {**{k: v["s"] for k, v in r["base"].items()}, **{k: v["s"] for k, v in r["x4"].items()},
                          **{k: v["s"] for k, v in r["x5"].items()}} for s, r in recs.items()},
           "code": code_sha()}
    write_record(OUT / "reading.json", out, require=("x4_words", "x5_words"),
                 allow_constant={"x4_words": "seeds may agree", "x5_words": "seeds may agree"})
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "read"))
    raise SystemExit({"run": run, "read": read}[ap.parse_args().cmd]())
