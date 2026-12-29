"""
X22 step 0 (design-X22.md): do the released pythia-410m step-0 checkpoints' energy falls look like those of
weights drawn from the init law? CPU, NumPy forward (tools.init_energy's pieces) on the 7 v1 prompts.

    python -m trackC_writeup.x22_step0 gate     # K1 (the forward on real weights), K2 (the law's scales)
    python -m trackC_writeup.x22_step0 draws    # 200 drawn weight sets + 10 planted ones; resumes
    python -m trackC_writeup.x22_step0 read
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from core.record_load import fingerprint
from core.records import write_record
from tools.init_energy import LN_EPS, causal_softmax, gelu, rotary

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data/trackC/x22/step0"
D, L, H = 1024, 24, 16
N_DRAWS, N_PLANT, N_NULL = 200, 10, 10_000
REL_TOLS = {"v": 1e-3, "v5": 1e-5}


def law_sigmas(out_scale=1.0):
    small, wang = np.sqrt(2 / (5 * D)), 2 / (L * np.sqrt(D)) * out_scale
    return {"embed": small, "qkv": small, "mlp_in": small, "att_out": wang, "mlp_out": wang}


def draw_weights(rng, vocab: int, out_scale=1.0) -> dict:
    """One weight set from the law, float32; ``embed`` has one row per distinct token of the prompts."""
    s = law_sigmas(out_scale)

    def g(shape, sigma):
        return rng.standard_normal(shape, dtype=np.float32) * np.float32(sigma)

    layers = [{"ln1": (np.ones(D, np.float32), np.zeros(D, np.float32)),
               "ln2": (np.ones(D, np.float32), np.zeros(D, np.float32)),
               "qkv": (g((D, 3 * D), s["qkv"]), None), "att_out": (g((D, D), s["att_out"]), None),
               "mlp_in": (g((D, 4 * D), s["mlp_in"]), None), "mlp_out": (g((4 * D, D), s["mlp_out"]), None)}
              for _ in range(L)]
    return {"embed": g((vocab, D), s["embed"]), "layers": layers,
            "final": (np.ones(D, np.float32), np.zeros(D, np.float32))}


def layer_norm(x, gb):
    z = x - x.mean(1, keepdims=True)
    return z / np.sqrt((z * z).mean(1, keepdims=True) + LN_EPS) * gb[0] + gb[1]


def lin(x, wb):
    w, b = wb
    return x @ w if b is None else x @ w + b


def states(rows, W) -> list:
    """The 25 states A5 reads: embeddings, 23 block outputs, and the last one after the final LayerNorm."""
    dh = D // H
    r = dh // 4
    n = len(rows)
    x = W["embed"][rows]
    out = [x]
    for ly in W["layers"]:
        z = layer_norm(x, ly["ln1"])
        qkv = lin(z, ly["qkv"]).reshape(n, H, 3 * dh).transpose(1, 0, 2)
        q, k, v = qkv[..., :dh], qkv[..., dh:2 * dh], qkv[..., 2 * dh:]
        q = np.concatenate([rotary(q[..., :r]).astype(np.float32), q[..., r:]], -1)
        k = np.concatenate([rotary(k[..., :r]).astype(np.float32), k[..., r:]], -1)
        A = causal_softmax(q @ k.transpose(0, 2, 1) / np.float32(np.sqrt(dh))).astype(np.float32)
        o = lin((A @ v).transpose(1, 0, 2).reshape(n, D), ly["att_out"])
        h = gelu(lin(layer_norm(x, ly["ln2"]), ly["mlp_in"])).astype(np.float32)
        x = x + o + lin(h, ly["mlp_out"])
        out.append(x)
    out[-1] = layer_norm(out[-1], W["final"])
    return out


def e1_of(X) -> float:
    """A5's E₁ (β = 1) on one state: float32 Gram of the unit rows."""
    from core.metrics import interaction_energies_batched
    U = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    return interaction_energies_batched(U @ U.T, [1.0])[1.0]


def falls(e1) -> dict:
    from core.metrics import energy_violation_severity
    r = {k: energy_violation_severity(list(e1), rel_tol=t) for k, t in REL_TOLS.items()}
    return {"v": r["v"]["n_violations"], "v5": r["v5"]["n_violations"],
            "layers": r["v"]["violation_layers"], "max_drop": r["v"]["max_severity"]}


def summed(per_prompt: dict) -> dict:
    fs = {p: falls(e) for p, e in per_prompt.items()}
    return {"v": sum(f["v"] for f in fs.values()), "v5": sum(f["v5"] for f in fs.values()),
            "layers": [l for f in fs.values() for l in f["layers"]],
            "max_drop": max(f["max_drop"] for f in fs.values())}


def real_records() -> dict:
    """{seed: {prompt: record}} at step 0 from A5's two record sets."""
    from trackA_force.a1a import V1
    base = REPO / "data/trackA/a5"
    dirs = {0: base / "2026-10-20-u1/seed0/records",
            **{s: base / f"2026-10-20-u2/seed{s}/records" for s in range(1, 10)}}
    return {s: {p: json.loads((d / f"step0_{p}.json").read_text()) for p in V1} for s, d in dirs.items()}


def prompt_rows(recs: dict):
    """The prompts' token ids (checked against the records) as rows of a compact embedding table."""
    from transformers import AutoTokenizer

    from core.config import PROMPTS
    from trackA_force.a1a import V1
    from trackA_force.a5_seeds import MAX_TOKENS, TOKENIZER
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    ids = {p: tok(PROMPTS[p], truncation=True, max_length=MAX_TOKENS)["input_ids"] for p in V1}
    for p in V1:
        sha = hashlib.sha256(str(ids[p]).encode()).hexdigest()[:12]
        if any(recs[s][p]["ids_sha"] != sha for s in recs):
            raise RuntimeError(f"{p}: token ids differ from the records'")
    vocab = sorted({i for v in ids.values() for i in v})
    at = {t: j for j, t in enumerate(vocab)}
    return {p: np.array([at[i] for i in ids[p]]) for p in V1}, vocab


def real_weights(seed: int, vocab) -> dict:
    """Seed ``seed``'s step-0 checkpoint in :func:`states`' layout (HF stores a Linear as out x in)."""
    from transformers import AutoModelForCausalLM

    from trackA_force.a5_seeds import repo_for
    repo = repo_for(seed)
    hubs = (REPO / "data/hf/hub", Path("/run/media/system/HDD_1TB/mets_data/hf/hub"))     # seed 0 / the PolyPythias seeds
    cache = next((h for h in hubs if (h / f"models--{repo.replace('/', '--')}" / "refs" / "step0").exists()), None)
    sd = AutoModelForCausalLM.from_pretrained(repo, revision="step0", cache_dir=cache).state_dict()
    a = lambda k: sd[k].detach().float().numpy()                              # noqa: E731
    lins = {"qkv": "attention.query_key_value", "att_out": "attention.dense",
            "mlp_in": "mlp.dense_h_to_4h", "mlp_out": "mlp.dense_4h_to_h"}
    layers = []
    for l in range(L):
        k = f"gpt_neox.layers.{l}."
        ly = {name: (a(k + m + ".weight").T, a(k + m + ".bias")) for name, m in lins.items()}
        for name, m in (("ln1", "input_layernorm"), ("ln2", "post_attention_layernorm")):
            ly[name] = (a(k + m + ".weight"), a(k + m + ".bias"))
        layers.append(ly)
    return {"embed": a("gpt_neox.embed_in.weight")[vocab], "layers": layers,
            "final": (a("gpt_neox.final_layer_norm.weight"), a("gpt_neox.final_layer_norm.bias"))}


def code_sha() -> str:
    """This file and the two it computes with: the forward's pieces and the energy and violation functions."""
    return fingerprint(__file__, REPO / "tools/init_energy.py", REPO / "core/metrics.py")


def gate_one(seed: int, recs: dict, rows: dict, vocab: list) -> dict:
    """K1 and K2 on one seed's real step-0 weights."""
    W = real_weights(seed, vocab)
    gaps = {}
    for p, r in rows.items():
        e = np.array([e1_of(X) for X in states(r, W)])
        ref = np.array(recs[seed][p]["e1"])
        gaps[p] = float(np.max(np.abs(e - ref) / np.abs(ref)))
    law = law_sigmas()
    scales = {name: float(np.std(np.concatenate([ly[name][0].ravel() for ly in W["layers"]])) / law[name])
              for name in ("qkv", "att_out", "mlp_in", "mlp_out")}
    scales["embed"] = float(np.std(W["embed"]) / law["embed"])
    bias = max(float(np.abs(ly[n][1]).max()) for ly in W["layers"]
               for n in ("qkv", "att_out", "mlp_in", "mlp_out", "ln1", "ln2"))
    return {"k1_rel_gap": gaps, "k2_sd_over_law": scales, "k2_largest_bias": bias}


def gate() -> int:
    recs = real_records()
    rows, vocab = prompt_rows(recs)
    per = {}
    for seed in sorted(recs):                    # all ten (PR #496's review; the design asked for seed 1 only)
        per[str(seed)] = gate_one(seed, recs, rows, vocab)
        print(seed, "K1 largest gap", max(per[str(seed)]["k1_rel_gap"].values()), flush=True)
    gap = max(max(g["k1_rel_gap"].values()) for g in per.values())
    off = max(abs(v - 1) for g in per.values() for v in g["k2_sd_over_law"].values())
    bias = max(g["k2_largest_bias"] for g in per.values())
    out = {"seeds": per, "k1_largest_gap": gap, "k1_pass": gap <= 1e-5, "k2_largest_scale_error": off,
           "k2_largest_bias": bias, "k2_pass": off <= 0.02 and bias == 0.0, "code": code_sha()}
    write_record(OUT / "gate.json", out, require=("seeds",),
                 allow_constant={"seeds": "gaps may all be 0 and scales all 1"})
    print(json.dumps({k: v for k, v in out.items() if k != "seeds"}, indent=1))
    return 0 if out["k1_pass"] and out["k2_pass"] else 1


def hf_null(vocab, ids_by_prompt, i: int) -> dict:
    """{prompt: e1} of one torch-drawn weight set of the law in the HF model, read as A5 reads a checkpoint."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    from trackA_force.a5_seeds import repo_for
    torch.manual_seed(9000 + i)
    model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(repo_for(1), revision="step0")).eval()
    s = law_sigmas()
    by_name = {"query_key_value": s["qkv"], "attention.dense": s["att_out"], "dense_h_to_4h": s["mlp_in"],
               "dense_4h_to_h": s["mlp_out"], "embed_in": s["embed"]}
    with torch.no_grad():
        for name, q in model.named_parameters():
            sigma = next((v for k, v in by_name.items() if k in name), None)
            if "layer_norm" in name or "layernorm" in name:
                q.fill_(1.0 if name.endswith("weight") else 0.0)
            elif name.endswith("bias"):
                q.zero_()
            elif sigma is not None:
                q.normal_(0.0, float(sigma))
        out = {}
        for p, ids in ids_by_prompt.items():
            o = model(input_ids=torch.tensor([[vocab[j] for j in ids]]), output_hidden_states=True)
            out[p] = [e1_of(h[0].float().numpy()) for h in o.hidden_states]
    return out


def draws() -> int:
    recs = real_records()
    rows, vocab = prompt_rows(recs)
    sets = [(f"draw{i:03d}", 1000 + i, 1.0) for i in range(N_DRAWS)]
    sets += [(f"plant{i:02d}", 5000 + i, 2.0) for i in range(N_PLANT)]
    for name, seed, scale in sets:
        path = OUT / "draws" / f"{name}.json"
        if path.exists() and json.loads(path.read_text())["code"] == code_sha():
            continue
        W = draw_weights(np.random.default_rng(seed), len(vocab), scale)
        e1 = {p: [e1_of(X) for X in states(r, W)] for p, r in rows.items()}
        write_record(path, {"name": name, "rng": seed, "out_scale": scale, "e1": e1, **summed(e1), "code": code_sha()},
                     require=("e1",))
        print(name, summed(e1)["v"], flush=True)
    for i in range(N_PLANT):
        path = OUT / "draws" / f"hfnull{i:02d}.json"
        if path.exists() and json.loads(path.read_text())["code"] == code_sha():
            continue
        e1 = hf_null(vocab, rows, i)
        write_record(path, {"name": path.stem, "rng": 9000 + i, "out_scale": 1.0, "e1": e1, **summed(e1),
                            "code": code_sha()}, require=("e1",))
        print(path.stem, summed(e1)["v"], flush=True)
    return 0


def rank_in(v: float, ref: np.ndarray) -> float:
    return float(((ref < v).sum() + 0.5 * (ref == v).sum()) / len(ref))


def word(vs, ref: np.ndarray) -> str:
    u = float(np.mean([rank_in(v, ref) for v in vs]))
    if u > 0.7 or max(vs) > ref.max():
        return "more falls than drawn"
    return "as drawn" if u >= 0.3 else "fewer falls than drawn"


def planted_null(ref: np.ndarray, n: int = N_NULL, seed: int = 0) -> float:
    """Share of sets of 10 draws that read "as drawn" against the other draws."""
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n):
        i = rng.permutation(len(ref))
        hits += word(ref[i[:10]], ref[i[10:]]) == "as drawn"
    return hits / n


def read() -> int:
    g = json.loads((OUT / "gate.json").read_text())
    if not (g["k1_pass"] and g["k2_pass"] and g["code"] == code_sha()):
        raise RuntimeError("the gate did not pass at this code: no reading")
    got = {p.stem: json.loads(p.read_text()) for p in sorted((OUT / "draws").glob("*.json"))}
    bad = [k for k, r in got.items() if r["code"] != code_sha()]
    drawn = [r for k, r in got.items() if k.startswith("draw")]
    plant = [r for k, r in got.items() if k.startswith("plant")]
    nulls = [r for k, r in got.items() if k.startswith("hfnull")]
    if bad or len(drawn) != N_DRAWS or len(plant) != N_PLANT or len(nulls) != N_PLANT:
        raise RuntimeError(f"draws incomplete or of another code: {len(drawn)}, {len(plant)}, {bad[:3]}")
    recs = real_records()
    real = {s: summed({p: r["e1"] for p, r in recs[s].items()}) for s in recs}
    ref = np.array([r["v"] for r in drawn])
    vs = [real[s]["v"] for s in sorted(real)]
    null_word = word([r["v"] for r in nulls], ref)
    hist = lambda rows: {str(l): sum(r["layers"].count(l) for r in rows) / len(rows) for l in range(1, 25)}  # noqa: E731
    out = {"seeds_v": {str(s): real[s]["v"] for s in real}, "seeds_v5": {str(s): real[s]["v5"] for s in real},
           "seeds_rank": {str(s): rank_in(real[s]["v"], ref) for s in real},
           "mean_rank": float(np.mean([rank_in(v, ref) for v in vs])),
           "draws": {"n": len(ref), "mean_v": float(ref.mean()), "median_v": float(np.median(ref)),
                     "max_v": int(ref.max()), "share_zero": float((ref == 0).mean())},
           "planted_null_word": null_word, "planted_null_v": [r["v"] for r in nulls],
           "rule_as_drawn_rate": planted_null(ref), "planted_effect_word": word([r["v"] for r in plant], ref),
           "planted_effect_v": [r["v"] for r in plant],
           "word": word(vs, ref) if null_word == "as drawn" else f"refused: the planted null reads {null_word}",
           "falls_per_set_by_layer": {"real": hist(list(real.values())), "draws": hist(drawn)},
           "largest_drop": {"real": max(r["max_drop"] for r in real.values()),
                            "draws": max(r["max_drop"] for r in drawn)},
           "code": code_sha()}
    write_record(OUT / "reading.json", out, require=("seeds_v", "seeds_rank", "falls_per_set_by_layer"),
                 allow_constant={"seeds_v": "counts may coincide", "seeds_rank": "ties coincide",
                                 "falls_per_set_by_layer": "may be no fall anywhere"})
    print(json.dumps(out, indent=1))
    return 1 if out["word"].startswith("refused") else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("gate", "draws", "read"))
    raise SystemExit({"gate": gate, "draws": draws, "read": read}[ap.parse_args().cmd]())
