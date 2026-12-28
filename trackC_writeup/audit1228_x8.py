"""
Audit of the 12-28 results: X22's B2/X8 ("ten trained seeds end no closer to each other than they started")
rebuilt by separate code. It imports none of x22's: its own head slicing, singular values of each map (the
producer takes eigenvalues of Gram products) and its own statement of design-X22b.md's four words. Shared inputs:
the released checkpoints, loaded by the same library. Tier 1; scores nothing.

    python -m trackC_writeup.audit1228_x8
"""
import json
from pathlib import Path

import numpy as np

from core.record_load import fingerprint, load_record
from core.records import write_record

REPO = Path(__file__).resolve().parent.parent
HUBS = (REPO / "data/hf/hub", Path("/run/media/system/HDD_1TB/mets_data/hf/hub"))
X8 = REPO / "data" / "trackC" / "x22" / "x8"
OUT = REPO / "data" / "trackC" / "audit1228"
SEEDS, STEPS = range(10), (0, 143000)


def state(seed: int, step: int):
    import torch
    from transformers import GPTNeoXForCausalLM
    repo = "EleutherAI/pythia-410m" + (f"-seed{seed}" if seed else "")
    hub = next(h for h in HUBS if (h / f"models--{repo.replace('/', '--')}" / "refs" / f"step{step}").exists())
    return GPTNeoXForCausalLM.from_pretrained(repo, revision=f"step{step}", cache_dir=str(hub),
                                              local_files_only=True, torch_dtype=torch.float32)


def size(s) -> tuple:
    """(Frobenius norm, stable rank) from singular values."""
    s2 = (s * s)
    return float(s2.sum().sqrt()), float(s2.sum() / s2.max())


def invariants(model) -> dict:
    """design-X22b.md's numbers, keyed as the producer's flattened records are."""
    import torch
    cfg = model.config
    d, H = cfg.hidden_size, cfg.num_attention_heads
    k = d // H
    out = {}
    for l, layer in enumerate(model.gpt_neox.layers):
        qkv = layer.attention.query_key_value.weight.detach().double()      # (3d, d): per head q, k, v rows
        dense = layer.attention.dense.weight.detach().double()              # (d, d): head h's write is its columns
        per = {n: [] for n in ("ov_e2", "ov_norm", "ov_srank", "qk_norm", "qk_srank")}
        for h in range(H):
            Q, K, V = (qkv[h * 3 * k + j * k: h * 3 * k + (j + 1) * k] for j in range(3))
            O = dense[:, h * k:(h + 1) * k]
            lam = torch.linalg.eigvals(V @ O)                               # k x k: the non-zero spectrum of O V
            p = lam.abs() ** 2
            per["ov_e2"].append(float(p[lam.real > 0].sum() / p.sum()))
            for name, left, right in (("ov", O, V), ("qk", Q.T, K)):        # left @ right, rank k
                Rl = torch.linalg.qr(left, mode="r").R
                Rr = torch.linalg.qr(right.T, mode="r").R
                n, r = size(torch.linalg.svdvals(Rl @ Rr.T))
                per[f"{name}_norm"].append(n)
                per[f"{name}_srank"].append(r)
        for n, v in per.items():
            out[f"{n}.{l}"] = float(np.median(v))
        M = layer.mlp.dense_4h_to_h.weight.detach().double() @ layer.mlp.dense_h_to_4h.weight.detach().double()
        out[f"mlp_norm.{l}"], out[f"mlp_srank.{l}"] = size(torch.linalg.svdvals(M))
    for name, w in (("embed", model.gpt_neox.embed_in.weight), ("unembed", model.embed_out.weight)):
        R = torch.linalg.qr(w.detach().double(), mode="r").R
        out[f"{name}_norm.0"], out[f"{name}_srank.0"] = size(torch.linalg.svdvals(R))
    return out


def word(a: np.ndarray, b: np.ndarray) -> str:
    delta, s0, sT = abs(b.mean() - a.mean()), a.std(ddof=1), b.std(ddof=1)
    if delta <= 5 * s0:
        return "not moved"
    if delta >= 5 * sT:
        return "shared"
    return "not shared" if delta < 2 * sT else "partly"


def main() -> None:
    import torch
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "x8.json"
    code = fingerprint(__file__)
    old = load_record(path, expect={"code": code})
    rec = {"code": code, "inv": {}} if old is None else old
    rec.pop("_populated", None)
    for step in STEPS:
        for seed in SEEDS:
            name = f"seed{seed}_step{step}"
            if name not in rec["inv"]:
                rec["inv"][name] = invariants(state(seed, step))
                write_record(path, rec, require=("inv",))
                print(name, flush=True)
    A, B = ([rec["inv"][f"seed{s}_step{t}"] for s in SEEDS] for t in STEPS)
    keys = list(A[0])
    w = {n: word(np.array([r[n] for r in A]), np.array([r[n] for r in B])) for n in keys}
    by_kind = {}
    for n, x in w.items():
        by_kind.setdefault(n.rsplit(".", 1)[0], []).append(x)
    moved = [x for x in w.values() if x != "not moved"]
    tighter = sum(np.std([r[n] for r in B], ddof=1) <= np.std([r[n] for r in A], ddof=1) for n in keys)
    theirs = json.loads((X8 / "reading.json").read_text())
    gap = 0.0
    for name, mine in rec["inv"].items():
        inv = json.loads((X8 / f"{name}.json").read_text())["inv"]
        flat = {f"{k}.{i}": x for k, v in inv.items() for i, x in enumerate(v)}
        if set(flat) != set(mine):
            raise RuntimeError(f"{name}: the two sets of numbers differ")
        gap = max(gap, max(abs(mine[n] - flat[n]) / max(abs(flat[n]), 1e-12) for n in flat))
    rec.update(n=len(keys), moved=len(moved), share_shared=moved.count("shared") / len(moved), tighter=int(tighter),
               by_invariant={k: {x: v.count(x) for x in ("shared", "partly", "not shared", "not moved")}
                             for k, v in by_kind.items()},
               max_rel_gap=gap, words_differ=sorted(n for n in keys if w[n] != theirs["numbers"][n]["word"]))
    write_record(path, rec, require=("inv", "by_invariant"))
    print({k: rec[k] for k in ("n", "moved", "share_shared", "tighter", "max_rel_gap", "words_differ")})
    print(rec["by_invariant"])


if __name__ == "__main__":
    main()
