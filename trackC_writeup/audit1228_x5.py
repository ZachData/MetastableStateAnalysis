"""
Audit of the 12-28 results (the user's pick, "Code and claim audit"): X22's B1/X5 rebuilt by separate code. It
imports none of x22's: its own split of each weight change (torch SVD, not the producer's Gram eigenvector), the
HF model's own forward (the producer's is numpy), and this audit's E_1 and fall count. Shared inputs: the released
checkpoints and the prompt texts. The random set is redrawn (another seed), so its counts need not be equal.
Tier 1; scores nothing.

    python -m trackC_writeup.audit1228_x5
"""
import json
from pathlib import Path

import numpy as np

from core.config import PROMPTS
from core.record_load import fingerprint
from core.records import write_record
from trackC_writeup.audit1228_a5 import MAX_TOKENS, NAMES, e1, falls

REPO = Path(__file__).resolve().parent.parent
HUBS = (REPO / "data/hf/hub", REPO.parent / "Mets_hdd_storage/x22_hub")
X22 = REPO / "data" / "trackC" / "x22" / "swap"
OUT = REPO / "data" / "trackC" / "audit1228"
SEEDS = (3, 8, 9)
WRITERS = ("attention.dense.weight", "mlp.dense_4h_to_h.weight")
READERS = ("attention.query_key_value.weight", "mlp.dense_h_to_4h.weight", "embed_in.weight")


def repo_of(seed: int) -> str:
    return f"EleutherAI/pythia-410m-seed{seed}"


def weights(seed: int, step: int) -> dict:
    """The released checkpoint's state dict (the hidden states read none of the unembedding)."""
    import torch
    from transformers import GPTNeoXForCausalLM
    repo = repo_of(seed)
    hub = next(h for h in HUBS if (h / f"models--{repo.replace('/', '--')}" / "refs" / f"step{step}").exists())
    m = GPTNeoXForCausalLM.from_pretrained(repo, revision=f"step{step}", cache_dir=str(hub),
                                           local_files_only=True, torch_dtype=torch.float32)
    return {k: v.clone() for k, v in m.state_dict().items()}


def parts(w0: dict, w8: dict, gen) -> dict:
    """{set name: state dict}, each step 0 plus a part of the change to step 8."""
    import torch
    names = ("A", "B", "R", "writers", "readers", "outmat", "bias")
    out = {k: dict(w0) for k in names}
    for key, a in w0.items():
        if not key.startswith("gpt_neox.") or not a.is_floating_point():
            continue
        d = w8[key] - a
        if key.endswith(".bias"):                                    # linear and LayerNorm biases
            r = torch.randn(d.shape, generator=gen)
            add = {"A": d, "writers": d, "bias": d, "R": r * (d.norm() / r.norm())}
        elif key.endswith(WRITERS + READERS):                        # the matrices
            U, S, Vt = torch.linalg.svd(d.double(), full_matrices=False)
            one = (S[0] * torch.outer(U[:, 0], Vt[0])).float()
            u, v = torch.randn(d.shape[0], generator=gen), torch.randn(d.shape[1], generator=gen)
            add = {"A": one, "B": d - one, "R": float(S[0]) * torch.outer(u / u.norm(), v / v.norm())}
            add.update({"writers": one, "outmat": one} if key.endswith(WRITERS) else {"readers": one})
        elif "layernorm" in key or "layer_norm" in key:              # LayerNorm gains: the rest
            add = {"B": d}
        else:
            raise RuntimeError(f"a weight of no kind: {key}")
        for k, x in add.items():
            out[k][key] = a + x
    return out


def count(model, state: dict, ids: dict) -> dict:
    """V (falls at 1e-3) over the prompts, and each prompt's E_1 by layer."""
    import torch
    model.load_state_dict(state)
    with torch.no_grad():
        e = {n: [e1(h[0].numpy()) for h in
                 model.gpt_neox(torch.tensor([x]), output_hidden_states=True, use_cache=False).hidden_states]
             for n, x in ids.items()}
    return {"v": sum(falls(e[n]) for n in e), "e1": e}


def main() -> None:
    import torch
    from transformers import AutoTokenizer, GPTNeoXForCausalLM
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-410m", revision="step143000")
    ids = {n: tok(PROMPTS[n], truncation=True, max_length=MAX_TOKENS)["input_ids"] for n in NAMES}
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    split = json.loads((X22 / "beside_split.json").read_text())["seeds"]
    for seed in SEEDS:
        w = {s: weights(seed, s) for s in (0, 4, 8)}
        model = GPTNeoXForCausalLM.from_pretrained(repo_of(seed), revision="step0", cache_dir=str(HUBS[0]),
                                                   local_files_only=True, torch_dtype=torch.float32).eval()
        sets = {f"step{s}": w[s] for s in w}
        sets.update(parts(w[0], w[8], torch.Generator().manual_seed(1228 + seed)))
        got = {k: count(model, v, ids) for k, v in sets.items()}
        was = json.loads((X22 / f"seed{seed}.json").read_text())
        theirs = {**{k: v["v"] for k, v in was["base"].items()},
                  **{k: was["x5"][k]["v"] for k in ("A", "B", "R")},
                  **{{"write": "writers", "read": "readers"}.get(k, k): v["v"] for k, v in split[str(seed)].items()}}
        gap = max(float(np.max(np.abs(np.array(got[k]["e1"][n]) - np.array(e)) / np.abs(e)))
                  for k, rec in (("A", was["x5"]["A"]), ("B", was["x5"]["B"])) for n, e in rec["e1"].items())
        res[str(seed)] = {"v": {k: v["v"] for k, v in got.items()}, "their_v": theirs, "max_rel_gap_e1_A_B": gap,
                          "differ": sorted(k for k in theirs if got[k]["v"] != theirs[k])}
        print(seed, res[str(seed)], flush=True)
        write_record(OUT / "x5.json", {"seeds": res, "code": fingerprint(__file__)}, require=("seeds",),
                     allow_constant={"seeds": "counts may be 0"})


if __name__ == "__main__":
    main()
