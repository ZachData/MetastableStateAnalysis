"""
Audit of the 12-28 results: X22 stage A's claim on the released inits ("they look like any random draw of this
shape in how the energy changes with depth; 1.6 falls a model against 1.9 predicted; wider models fall less"),
checked without its theory. It draws weight sets in the HF model itself (torch, its own seeds), and compares the
ten released step-0 checkpoints with the draws' own spread, cell by cell (a cell: one prompt, one layer). Shares
with the producer: the law's two standard deviations (design-X22.md), the prompt texts, the released weights.
Tier 1; scores nothing.

    python -m trackC_writeup.audit1228_init
"""
import json
from pathlib import Path

import numpy as np

from core.config import PROMPTS
from core.record_load import fingerprint, load_record
from core.records import write_record
from trackC_writeup.audit1228_a5 import MAX_TOKENS, NAMES, e1, falls

REPO = Path(__file__).resolve().parent.parent
HUBS = (REPO / "data/hf/hub", Path("/run/media/system/HDD_1TB/mets_data/hf/hub"))
OUT = REPO / "data" / "trackC" / "audit1228"
SEEDS, DRAWS, SETS = range(10), 100, 10000
WIDTHS = {256: 200, 1024: 100, 2048: 30}                        # d: draws
L, BASE = 24, 11228000


def draw(model, seed: int) -> None:
    """Fill ``model`` from the init law: embeddings, QKV and MLP-in sd sqrt(2 / 5d); the two output maps
    sd 2 / (L sqrt d); biases 0; LayerNorm 1, 0."""
    import torch
    gen = torch.Generator().manual_seed(seed)
    d = model.config.hidden_size
    small, out = float(np.sqrt(2 / (5 * d))), float(2 / (model.config.num_hidden_layers * np.sqrt(d)))
    with torch.no_grad():
        for name, p in model.gpt_neox.named_parameters():
            if "layernorm" in name or "layer_norm" in name:
                p.fill_(1.0 if name.endswith("weight") else 0.0)
            elif name.endswith("bias"):
                p.zero_()
            elif name.endswith(("attention.dense.weight", "mlp.dense_4h_to_h.weight")):
                p.normal_(0.0, out, generator=gen)
            else:
                p.normal_(0.0, small, generator=gen)


def series(model, ids: dict) -> list:
    """E_1 by layer for each prompt, in the order of ``ids``."""
    import torch
    with torch.no_grad():
        return [[e1(h[0].numpy()) for h in
                 model.gpt_neox(torch.tensor([x]), output_hidden_states=True, use_cache=False).hidden_states]
                for x in ids.values()]


def empty(d: int, vocab: int):
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    cfg = GPTNeoXConfig(vocab_size=vocab, hidden_size=d, num_hidden_layers=L, num_attention_heads=d // 64,
                        intermediate_size=4 * d, max_position_embeddings=2048, use_parallel_residual=True,
                        rotary_pct=0.25, hidden_act="gelu")
    return GPTNeoXForCausalLM(cfg).eval()


def released(seed: int):
    import torch
    from transformers import GPTNeoXForCausalLM
    repo = "EleutherAI/pythia-410m" + (f"-seed{seed}" if seed else "")
    hub = next(h for h in HUBS if (h / f"models--{repo.replace('/', '--')}" / "refs" / "step0").exists())
    return GPTNeoXForCausalLM.from_pretrained(repo, revision="step0", cache_dir=str(hub), local_files_only=True,
                                              torch_dtype=torch.float32).eval()


def rel(e: np.ndarray) -> np.ndarray:
    """Each layer's relative change of E_1: (sets, prompts, layers)."""
    return (e[..., 1:] - e[..., :-1]) / np.abs(e[..., :-1])


def main() -> None:
    import torch
    from transformers import AutoTokenizer
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-410m", revision="step143000")
    ids = {n: tok(PROMPTS[n], truncation=True, max_length=MAX_TOKENS)["input_ids"] for n in NAMES}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "init.json"
    code = fingerprint(__file__)
    old = load_record(path, expect={"code": code})
    rec = {"code": code, "released": {}, "draws": {}, "widths": {}} if old is None else old
    rec.pop("_populated", None)
    save = lambda: write_record(path, rec, require=("released",),            # noqa: E731
                                allow_constant={"released": "a first record holds one seed"})
    for s in SEEDS:
        if str(s) not in rec["released"]:
            rec["released"][str(s)] = series(released(s), ids)
            save()
            print("released", s, flush=True)
    from transformers import GPTNeoXConfig
    conf = GPTNeoXConfig.from_pretrained("EleutherAI/pythia-410m", revision="step0")
    model = empty(conf.hidden_size, conf.vocab_size)
    for i in range(DRAWS):
        if str(i) not in rec["draws"]:
            draw(model, BASE + i)
            rec["draws"][str(i)] = series(model, ids)
            save()
            print("draw", i, flush=True)
    rng = np.random.default_rng(1228)
    two = {"distinct": rng.permutation(1000)[:64].tolist(), "repeated": rng.permutation(1000)[:16].tolist() * 4}
    for d, n in WIDTHS.items():
        row = rec["widths"].setdefault(str(d), {})
        model = empty(d, 1000)
        for i in range(n):
            if str(i) not in row:
                draw(model, BASE + 100000 * d + i)
                row[str(i)] = series(model, two)
        save()
        print("width", d, flush=True)

    R = rel(np.array([rec["released"][str(s)] for s in SEEDS]))           # (10, 7, L)
    D = rel(np.array([rec["draws"][str(i)] for i in range(DRAWS)]))       # (DRAWS, 7, L)
    mu, sd = D.mean(0), D.std(0, ddof=1)
    z = (R - mu) / sd
    loo = np.stack([(D[i] - np.delete(D, i, 0).mean(0)) / np.delete(D, i, 0).std(0, ddof=1) for i in range(DRAWS)])
    pick = [rng.choice(DRAWS, len(SEEDS), replace=False) for _ in range(SETS)]
    means, sds = np.array([loo[p].mean() for p in pick]), np.array([loo[p].std() for p in pick])
    v = lambda x: (x < -1e-3).sum((1, 2))                                    # noqa: E731
    rec["summary"] = {
        "released_v": v(R).tolist(), "released_mean_v": float(v(R).mean()),
        "draws_mean_v": float(v(D).mean()), "draws_se_v": float(v(D).std(ddof=1) / np.sqrt(DRAWS)),
        "released_mean_z": float(z.mean()), "released_sd_z": float(z.std()),
        "draw_sets_mean_z_95": [float(q) for q in np.percentile(means, [2.5, 97.5])],
        "draw_sets_sd_z_95": [float(q) for q in np.percentile(sds, [2.5, 97.5])],
        "widths_falls_per_draw": {d: {p: float(np.mean([falls(r[j]) for r in rec["widths"][str(d)].values()]))
                                      for j, p in enumerate(two)} for d in map(str, WIDTHS)},
        "x22_seeds_v": json.loads((REPO / "data/trackC/x22/step0/reading.json").read_text())["seeds_v"]}
    save()
    print(json.dumps(rec["summary"], indent=1))


if __name__ == "__main__":
    main()
