"""
design-X22a.md G2: is training a Pythia-shaped network equivariant to the permutations of its parts?
Run: python -m tools.math_checks.x22_perm   (torch, CPU, float64, about a minute)

A toy GPT-NeoX, AdamW with weight decay and a global-norm clip, 30 steps on fixed random tokens. Training the
transformed init must give the transformed weights:

* permutations of residual coordinates (one for the whole stream), of heads within a layer, of MLP neurons;
* a rotation of each head's V/O basis (function-preserving): kept by SGD, not by AdamW.

With an exchangeable init law (IID Gaussians, zero biases) equivariance gives invariance of the trained law under
the same group, for a fixed data order. It does not prove the argument for another optimiser, for bf16 sums, or
for a data order that depends on the weights.
"""
import copy

import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

D, H, DH, L, INTER, V, STEPS = 16, 4, 4, 2, 32, 50, 30


def model(seed: int):
    torch.manual_seed(seed)
    cfg = GPTNeoXConfig(vocab_size=V, hidden_size=D, num_hidden_layers=L, num_attention_heads=H,
                        intermediate_size=INTER, max_position_embeddings=64, hidden_dropout=0.0,
                        attention_dropout=0.0, attn_implementation="eager", use_cache=False)
    return GPTNeoXForCausalLM(cfg).double()


def transforms(seed: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {"res": torch.randperm(D, generator=g),
            "heads": [torch.randperm(H, generator=g) for _ in range(L)],
            "neurons": [torch.randperm(INTER, generator=g) for _ in range(L)],
            "rot": [[torch.linalg.qr(torch.randn(DH, DH, generator=g, dtype=torch.float64))[0] for _ in range(H)]
                    for _ in range(L)]}


@torch.no_grad()
def apply(m, t: dict, kind: str):
    """A copy of ``m`` with the permutations (kind 'perm') or the V/O rotations (kind 'rot') applied."""
    m = copy.deepcopy(m)
    p = dict(m.named_parameters())

    def put(name, value):
        p[name].copy_(value.clone())

    if kind == "perm":
        r = t["res"]
        put("gpt_neox.embed_in.weight", p["gpt_neox.embed_in.weight"][:, r])
        put("embed_out.weight", p["embed_out.weight"][:, r])
        for n in ("weight", "bias"):
            put(f"gpt_neox.final_layer_norm.{n}", p[f"gpt_neox.final_layer_norm.{n}"][r])
    for l in range(L):
        k = f"gpt_neox.layers.{l}."
        qkv, qb = k + "attention.query_key_value.weight", k + "attention.query_key_value.bias"
        o, ob = k + "attention.dense.weight", k + "attention.dense.bias"
        up, ub = k + "mlp.dense_h_to_4h.weight", k + "mlp.dense_h_to_4h.bias"
        down, db = k + "mlp.dense_4h_to_h.weight", k + "mlp.dense_4h_to_h.bias"
        if kind == "perm":
            for n in ("input_layernorm", "post_attention_layernorm"):
                for w in ("weight", "bias"):
                    put(f"{k}{n}.{w}", p[f"{k}{n}.{w}"][r])
            h = t["heads"][l]
            rows = torch.cat([torch.arange(i * 3 * DH, (i + 1) * 3 * DH) for i in h.tolist()])
            cols = torch.cat([torch.arange(i * DH, (i + 1) * DH) for i in h.tolist()])
            put(qkv, p[qkv][rows][:, r])
            put(qb, p[qb][rows])
            put(o, p[o][r][:, cols])
            put(ob, p[ob][r])
            s = t["neurons"][l]
            put(up, p[up][s][:, r])
            put(ub, p[ub][s])
            put(down, p[down][r][:, s])
            put(db, p[db][r])
        else:
            for i, R in enumerate(t["rot"][l]):
                v = slice(i * 3 * DH + 2 * DH, (i + 1) * 3 * DH)
                c = slice(i * DH, (i + 1) * DH)
                p[qkv][v] = R @ p[qkv][v].clone()
                p[qb][v] = R @ p[qb][v].clone()
                p[o][:, c] = p[o][:, c].clone() @ R.T
    return m


def train(m, opt: str):
    m = copy.deepcopy(m)
    g = torch.Generator().manual_seed(5)
    o = (torch.optim.AdamW(m.parameters(), lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
         if opt == "adamw" else torch.optim.SGD(m.parameters(), lr=0.5, momentum=0.9, weight_decay=0.01))
    for _ in range(STEPS):
        x = torch.randint(V, (4, 12), generator=g)
        o.zero_grad()
        m(input_ids=x, labels=x).loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        o.step()
    return m


def gap(a, b) -> float:
    return max(float((x - y).abs().max()) for x, y in zip(a.parameters(), b.parameters()))


def main() -> None:
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)      # the causal mask is built at the default dtype
    init, t = model(0), transforms(1)
    x = torch.randint(V, (2, 12), generator=torch.Generator().manual_seed(7))
    for kind in ("perm", "rot"):
        with torch.no_grad():
            same = float((init(input_ids=x).logits - apply(init, t, kind)(input_ids=x).logits).abs().max())
        assert same < 1e-10, (kind, same)
        print(f"{kind}: the function is unchanged at init (largest logit gap {same:.1e})")
    for opt in ("adamw", "sgd"):
        trained = train(init, opt)
        print(f"{opt}: the weights moved by at most {gap(trained, init):.3f}")
        for kind in ("perm", "rot"):
            d = gap(train(apply(init, t, kind), opt), apply(trained, t, kind))
            print(f"{opt} {kind}: |train(T init) - T train(init)| <= {d:.2e}")
            if kind == "rot" and opt == "adamw":
                assert d > 1e-3, "AdamW should not be equivariant to V/O rotations"
            else:
                assert d <= 1e-8, (opt, kind, d)


if __name__ == "__main__":
    main()
