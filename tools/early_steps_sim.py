"""
tools/early_steps_sim.py — training steps 0-8 of a Pythia-shaped network drawn from the init law, on
synthetic Zipf tokens, to test ``tools/early_steps_theory.py`` (``docs/EARLY_STEPS.md``). No released
checkpoint, tokenizer or Pile batch is used.

The model is transformers' GPTNeoXForCausalLM with every weight redrawn from small_init / wang_init;
the update is c4_train.py's (AdamW betas 0.9/0.95, eps 1e-8, decay 0.1 on matrices, clip 1.0, rate
peak i / 1430 at iteration i, the peak by size: `early_steps_theory.PEAKS`).

    python -m tools.early_steps_sim run --size 410m --seed 0 --arm full --steps 8 --out DIR [--save]

``--save`` also writes the weights at the released test's steps (0, 2, 4, 8), which ``tools/early_steps_real.py
--sim DIR`` reads as a case whose answer is known.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from tools import early_steps_theory as th

VOCAB, HEADS = 50304, {"70m": 8, "160m": 12, "410m": 16, "w768L18": 12, "w1024L8": 16,
                      "w768L24": 12, "w512L16": 8, "w384L24": 6}
ARMS = ("full", "writers_frozen", "writers_only", "sgd")
BATCH, ROW = 24, 129
LENGTHS = (64, 64, 64, 64, 20, 64, 64)
SAVE_STEPS = (0, 2, 4, 8)


def zipf(s: float):
    p = np.arange(1, VOCAB + 1) ** -float(s)
    return p / p.sum()


def eval_prompts(s: float = 1.0, seed: int = 7):
    rng = np.random.default_rng(seed)
    p = zipf(s)
    return [rng.choice(VOCAB, n, p=p) for n in LENGTHS]


def is_writer(name: str) -> bool:
    """The attention-out and MLP-out matrices and biases."""
    return ".attention.dense." in name or ".mlp.dense_4h_to_h." in name


def at_current_rate(record: Path, size: str) -> dict:
    """The record, refused if it was made at another peak rate or does not say."""
    rec = json.loads(record.read_text())
    want = th.peak(*th.SHAPES[size])
    if rec.get("peak_lr") != want:
        raise SystemExit(f"refusing {record}: peak rate {rec.get('peak_lr')}, {size} runs at {want}")
    return rec


def build(size: str, seed: int):
    import torch
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    d, L = th.SHAPES[size]
    cfg = GPTNeoXConfig(vocab_size=VOCAB, hidden_size=d, num_hidden_layers=L, num_attention_heads=HEADS[size],
                        intermediate_size=4 * d, max_position_embeddings=2048, rotary_pct=0.25,
                        use_parallel_residual=True, tie_word_embeddings=False, attention_dropout=0.0,
                        hidden_dropout=0.0, use_cache=False, attn_implementation="sdpa")
    m = GPTNeoXForCausalLM(cfg)
    g = torch.Generator().manual_seed(seed)
    small, wang = (2 / (5 * d)) ** 0.5, 2 / (L * d ** 0.5)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "layernorm" in n or "layer_norm" in n:
                p.fill_(1.0 if n.endswith("weight") else 0.0)
            elif n.endswith("bias"):
                p.zero_()
            else:
                p.normal_(0.0, wang if is_writer(n) else small, generator=g)
    return m.train()


def states_of(m, ids):
    """The 25 states (L+1) of one prompt: embeddings, block outputs, the last after the final LayerNorm."""
    import torch
    with torch.no_grad():
        out = m.gpt_neox(input_ids=torch.tensor(ids)[None], output_hidden_states=True)
    return [h[0].double().numpy() for h in out.hidden_states]


def e1(X) -> float:
    U = X / np.linalg.norm(X, axis=1, keepdims=True)
    return float(np.exp(U @ U.T).sum() / (2 * len(U) ** 2))


def e1_centred(X) -> float:
    """E1 after removing the tokens' mean: an exactly shared shift cannot act on it."""
    return e1(X - X.mean(0))


def measure(m, prompts, base):
    """E1 per state and prompt; the mean-over-tokens shift of each state from step 0."""
    E, S, Ec = [], [], []
    for j, ids in enumerate(prompts):
        X = states_of(m, ids)
        E.append([e1(x) for x in X])
        Ec.append([e1_centred(x) for x in X])
        if base is not None:
            S.append(np.stack([(x - b).mean(0) for x, b in zip(X, base[j])]))
    shift = None if base is None else np.mean(S, axis=0)
    return E, shift, Ec


def biases(m):
    L = len(m.gpt_neox.layers)
    return {l: m.gpt_neox.layers[l].mlp.dense_4h_to_h.bias.detach().numpy().copy() for l in (0, L - 1)}


def weights_path(out: Path, size: str, seed: int, step: int) -> Path:
    return out / f"{size}_full_s{seed}_step{step}.pt"


def run(size, seed, arm, steps, out: Path, zipf_s=1.0, batch=BATCH, save=False):
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(4)
    m = build(size, seed)
    prompts = eval_prompts(zipf_s)
    base = [states_of(m, ids) for ids in prompts]
    W_U = m.embed_out.weight.detach().double().numpy().copy()
    u = zipf(zipf_s)
    v = (u - 1 / VOCAB) @ W_U
    s_top = np.sign(v - v.mean())
    b0 = biases(m)
    keep = {"full": lambda n: True, "sgd": lambda n: True, "writers_frozen": lambda n: not is_writer(n),
            "writers_only": is_writer}[arm]
    for n, p in m.named_parameters():
        p.requires_grad_(keep(n))
    if size in ("410m", "w768L24"):      # recompute activations on the way back: the same gradient, within 15 GB
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    named = [(n, p) for n, p in m.named_parameters() if p.requires_grad]
    dec = [p for n, p in named if p.ndim > 1]
    nod = [p for n, p in named if p.ndim <= 1]
    groups = [{"params": g, "weight_decay": wd} for g, wd in ((dec, 0.1), (nod, 0.0)) if g]
    if arm == "sgd":
        opt = torch.optim.SGD(groups, lr=0.0)
    else:
        opt = torch.optim.AdamW(groups, lr=0.0, betas=(0.9, 0.95), eps=1e-8, foreach=False)
    rng = np.random.default_rng(1000 + seed)
    rec = {"size": size, "seed": seed, "arm": arm, "zipf": zipf_s, "batch": batch, "row": ROW,
           "peak_lr": th.peak(*th.SHAPES[size]), "checkpoints": {}}
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{size}_{arm}_s{seed}_z{zipf_s}.json"
    if path.exists():                                        # the name carries neither the batch nor the rate
        old = json.loads(path.read_text())
        if old.get("batch") != batch or old.get("peak_lr") != rec["peak_lr"]:
            raise SystemExit(f"{path} holds a run at another --batch or peak rate: give another --out")
    for k in range(steps + 1):
        t0 = time.time()
        E, shift, Ec = measure(m, prompts, base)
        c = {"E": E, "E_centred": Ec}
        if k:
            c["shift_norm"] = np.linalg.norm(shift, axis=1).tolist()
            c["shift_cos_top"] = [float(x @ s_top / (np.linalg.norm(x) * np.linalg.norm(s_top) + 1e-30)) for x in shift]
            b = biases(m)
            c["bias_sign_agree"] = {str(l): float((np.sign(b[l] - b0[l]) == s_top)[b[l] != b0[l]].mean())
                                    for l in b if (b[l] != b0[l]).any()}
        c["stream_norm"] = [float(np.mean([np.linalg.norm(x, axis=1).mean() for x in (bb[l] for bb in base)]))
                            for l in range(len(base[0]))]
        rec["checkpoints"][str(k)] = c
        path.write_text(json.dumps(rec) + "\n")
        if save and k in SAVE_STEPS:
            torch.save(m.state_dict(), weights_path(out, size, seed, k))
        if k == steps:
            break
        lr = th.peak(*th.SHAPES[size]) * k / th.WARMUP
        for g in opt.param_groups:
            g["lr"] = lr
        ids = torch.from_numpy(rng.choice(VOCAB, (batch, ROW), p=u))
        logits = m(input_ids=ids[:, :-1]).logits
        loss = F.cross_entropy(logits.reshape(-1, VOCAB), ids[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for _, p in named], 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        print(f"{size} {arm} seed {seed} update {k}: lr {lr:.2e} loss {float(loss):.3f} {time.time() - t0:.0f}s",
              flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--size", choices=list(th.SHAPES), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arm", choices=ARMS, default="full")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--zipf", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    if a.save and (a.arm != "full" or a.zipf != 1.0):
        ap.error("--save names its weight files for the full arm at Zipf 1.0 only")
    run(a.size, a.seed, a.arm, a.steps, a.out, a.zipf, a.batch, a.save)


if __name__ == "__main__":
    main()
