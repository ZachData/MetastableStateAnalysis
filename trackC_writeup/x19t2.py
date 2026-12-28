"""
X19t' (design-X19t2.md): what the toy's late repulsive heads are for (mean ablation, direct effect), and a dial
between windows with no bag of words (IID) and with one (near SHUF). CPU; model, data and schedule are x19t's.

    python -m trackC_writeup.x19t2 train      # H8, BIG, MIX25/50/75 x seeds 1-4, weights saved at 768; resumes
    python -m trackC_writeup.x19t2 ablate     # unit 1 on H8 and BIG
    python -m trackC_writeup.x19t2 read
"""
import argparse
import json
import math
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

from core.record_load import fingerprint
from core.records import write_record
from trackC_writeup import x19t
from trackC_writeup.x19t_bulk import layer_medians

OUT = x19t.OUT / "t2"
MIXES = {"MIX25": 0.25, "MIX50": 0.5, "MIX75": 0.75}
ABLATED, SEEDS, STEPS = ("H8", "BIG"), x19t.SEEDS, x19t.STEPS
ARM_NAMES = ABLATED + tuple(MIXES)
HELD_N, RANDOM_SETS, REPULSIVE = 16, 16, 0.25


def cfg(arm: str) -> dict:
    return {**x19t.cfg("H8"), "data": "mix", "p": MIXES[arm]} if arm in MIXES else x19t.cfg(arm)


class Mixed(x19t.Source):
    """Each token: with probability p one of that natural window's own tokens (with replacement), else the
    unigram law."""

    def __init__(self, p: float, seed: int, root: Path = x19t.OUT):
        super().__init__("natural", seed, root)
        self.p = p

    def __call__(self) -> np.ndarray:
        bag = self.windows()
        n, t = bag.shape
        own = bag[np.arange(n)[:, None], self.rng.integers(0, t, (n, t))]
        uni = self.stream[self.rng.integers(0, len(self.stream), (n, t))].astype(np.int64)
        return np.where(self.rng.random((n, t)) < self.p, own, uni)


def source(arm: str, seed: int):
    return Mixed(MIXES[arm], seed) if arm in MIXES else x19t.Source(cfg(arm)["data"], seed)


def code_sha() -> str:
    here = Path(__file__)
    return fingerprint(__file__, here.with_name("x19t.py"), here.with_name("c9_u2.py"), here.with_name("x19t_bulk.py"))


def done(path: Path) -> bool:
    return path.exists() and json.loads(path.read_text())["code"] == code_sha()


# ── training ────────────────────────────────────────────────────────────────

def train_one(job) -> str:
    import torch
    arm, seed = job
    run = OUT / f"{arm}_s{seed}"
    if done(run / "record.json"):
        return f"{run.name} (kept)"
    run.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("X19T2_THREADS", "4")))
    c = cfg(arm)
    model = x19t.build(c, seed)
    model.train()
    src = source(arm, seed)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], betas=(c["beta1"], c["beta2"]), eps=1e-8,
                            weight_decay=c["wd"])
    loss = math.nan
    for step in range(STEPS):
        for g in opt.param_groups:
            g["lr"] = x19t.lr_at(c, step)
        x = torch.from_numpy(src())
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=x, labels=x).loss
        out.backward()
        opt.step()
        loss = float(out.item())
        if not math.isfinite(loss):
            raise x19t.Refused(f"{run.name}: loss {loss} at step {step}")
    C = x19t.cores(model)
    torch.save(model.state_dict(), run / "model.pt")
    rec = {"arm": arm, "seed": seed, "cfg": c, "code": code_sha(), "steps": STEPS, "train_loss": loss,
           "e2": x19t.e2_heads(C).tolist(), "bulk": layer_medians(C)}
    stored = x19t.OUT / "arms" / f"{arm}_s{seed}" / "cores.npz"
    if stored.exists() and f"s{STEPS}" in np.load(stored).files:
        old = np.load(stored)[f"s{STEPS}"]
        rec["core_gap_to_x19t"] = float(np.linalg.norm(C - old) / np.linalg.norm(old))
    write_record(run / "record.json", rec, require=("e2",))
    return f"{run.name} last-layer E2 {np.median(rec['e2'][-1]):.3f}"


def run_train(workers: int) -> int:
    jobs = [(arm, seed) for seed in SEEDS for arm in ARM_NAMES]
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for msg in pool.imap_unordered(train_one, jobs):
            print(msg, flush=True)
    return 0


# ── unit 1: ablation and direct effect ──────────────────────────────────────

def load_eager(arm: str, seed: int):
    import torch
    from transformers import GPTNeoXForCausalLM
    hc = x19t.build(cfg(arm), seed).config
    hc._attn_implementation = "eager"
    model = GPTNeoXForCausalLM(hc)
    model.load_state_dict(torch.load(OUT / f"{arm}_s{seed}" / "model.pt", weights_only=True))
    return model.eval()


class Heads:
    """Hooks on each layer's attention output projection: its input is the heads' outputs side by side."""

    def __init__(self, model):
        self.layers = list(model.gpt_neox.layers)
        self.H = self.layers[0].attention.config.num_attention_heads
        self.dh = self.layers[0].attention.dense.weight.shape[1] // self.H
        self.ablate, self.means, self.seen = set(), {}, {}
        self.hooks = [l.attention.dense.register_forward_pre_hook(self._hook(i)) for i, l in enumerate(self.layers)]

    def _hook(self, layer: int):
        def pre(module, args):
            x = args[0]
            self.seen[layer] = x.detach()
            gone = [h for (l, h) in self.ablate if l == layer]
            if not gone:
                return None
            x = x.clone()
            for h in gone:
                s = slice(h * self.dh, (h + 1) * self.dh)
                x[..., s] = self.means[layer][s]
            return (x,)
        return pre


def token_losses(model, batches) -> list:
    import torch
    out = []
    with torch.no_grad():
        for x in batches:
            logits = model(input_ids=x).logits[:, :-1]
            out.append(torch.nn.functional.cross_entropy(logits.transpose(1, 2), x[:, 1:], reduction="none"))
    return out


def mean_loss(losses, masks=None) -> float:
    if masks is None:
        return float(sum(l.sum() for l in losses) / sum(l.numel() for l in losses))
    return float(sum(l[m].sum() for l, m in zip(losses, masks)) / sum(m.sum() for m in masks))


def seen_masks(batches) -> list:
    """True where the next token already appeared in the window up to here."""
    import torch
    out = []
    for x in batches:
        eq = x[:, 1:, None] == x[:, None, :]
        upto = torch.tril(torch.ones(x.shape[1] - 1, x.shape[1], dtype=torch.bool), 0)
        out.append((eq & upto[None]).any(-1))
    return out


def attended_score(z, A, x, U) -> np.ndarray:
    """(tokens,) the head's direct logit at the tokens it attends to, weighted by attention, minus its mean over
    the vocabulary. ``z``: the head's write after the final LayerNorm (B, T, d); ``A``: (B, T, T)."""
    import torch
    at = torch.bmm(A, U[x]) - U.mean(0)
    return (at * z).sum(-1)


def run_ablate_one(job) -> str:
    import torch
    arm, seed = job
    path = OUT / f"{arm}_s{seed}" / "ablate.json"
    if done(path):
        return f"{arm}_s{seed} (kept)"
    torch.set_num_threads(int(os.environ.get("X19T2_THREADS", "4")))
    rec = json.loads((OUT / f"{arm}_s{seed}" / "record.json").read_text())
    last = len(rec["e2"]) - 1
    R = [(last, h) for h, e in enumerate(rec["e2"][last]) if e <= REPULSIVE]
    model = load_eager(arm, seed)
    heads = Heads(model)
    src = source(arm, 10_000)
    batches = [torch.from_numpy(src()) for _ in range(HELD_N)]
    final_in = {}
    model.gpt_neox.final_layer_norm.register_forward_pre_hook(lambda m, a: final_in.__setitem__("x", a[0].detach()))

    sums = {l: 0 for l in range(last + 1)}
    scores = {(l, h): [] for l in sums for h in range(heads.H)}
    plant = {"minus": [], "plus": []}
    U = model.embed_out.weight.detach()
    gain = model.gpt_neox.final_layer_norm.weight.detach()
    with torch.no_grad():
        for x in batches:
            out = model(input_ids=x, output_attentions=True)
            sd = final_in["x"].std(-1, keepdim=True, unbiased=False)
            after = lambda c: gain * (c - c.mean(-1, keepdim=True)) / sd          # noqa: E731
            for l in sums:
                sums[l] = sums[l] + heads.seen[l].sum((0, 1))
                W = heads.layers[l].attention.dense.weight
                for h in range(heads.H):
                    s = slice(h * heads.dh, (h + 1) * heads.dh)
                    A = out.attentions[l][:, h]
                    z = after(heads.seen[l][..., s] @ W[:, s].T)
                    scores[(l, h)].append(float(attended_score(z, A, x, U).mean()))
                    if (l, h) == (last, 0):
                        attended = x.gather(1, A.argmax(-1))
                        plant["minus"].append(float(attended_score(after(-U[attended]), A, x, U).mean()))
                        plant["plus"].append(float(attended_score(after(U[attended]), A, x, U).mean()))
    n = sum(x.numel() for x in batches)
    heads.means = {l: s / n for l, s in sums.items()}

    def loss_with(gone) -> list:
        heads.ablate = set(gone)
        losses = token_losses(model, batches)
        heads.ablate = set()
        return losses

    intact = loss_with([])
    masks = seen_masks(batches)
    base = mean_loss(intact)

    def delta(gone) -> dict:
        ls = loss_with(gone)
        return {"all": mean_loss(ls) - base, "seen": mean_loss(ls, masks) - mean_loss(intact, masks),
                "new": mean_loss(ls, [~m for m in masks]) - mean_loss(intact, [~m for m in masks])}

    pool = [(l, h) for l in range(last) for h in range(heads.H)]
    rng = np.random.default_rng([19, seed, ARM_NAMES.index(arm)])
    rand = [delta([pool[i] for i in rng.choice(len(pool), len(R), replace=False)]) for _ in range(RANDOM_SETS)]
    every = delta([(l, h) for l in range(last + 1) for h in range(heads.H)])
    planted = {"minus": float(np.mean(plant["minus"])), "plus": float(np.mean(plant["plus"])),
               "none": delta([])["all"], "every": every["all"]}
    planted["pass"] = bool(planted["minus"] < 0 < planted["plus"] and abs(planted["none"]) < 1e-9
                           and planted["every"] > 0)
    write_record(path, {"arm": arm, "seed": seed, "R": [list(r) for r in R], "intact_loss": base,
                        "share_seen": float(sum(m.sum() for m in masks) / sum(m.numel() for m in masks)),
                        "R_delta": delta(R), "random_deltas": rand, "each_R": [delta([r]) for r in R],
                        "scores": {f"{l}.{h}": float(np.mean(v)) for (l, h), v in scores.items()},
                        "planted": planted, "code": code_sha()}, require=("R_delta", "scores"),
                 allow_constant={"R_delta": "seen and new may coincide"})
    return f"{arm}_s{seed} R={len(R)}"


def run_ablate(workers: int) -> int:
    jobs = [(arm, seed) for seed in SEEDS for arm in ABLATED]
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for msg in pool.imap_unordered(run_ablate_one, jobs):
            print(msg, flush=True)
    return 0


# ── the read ────────────────────────────────────────────────────────────────

def t1_word(recs: list) -> str:
    carry = sum(r["R_delta"]["all"] > max(max(d["all"] for d in r["random_deltas"]), 0.01) for r in recs)
    none = sum(r["R_delta"]["all"] <= float(np.median([d["all"] for d in r["random_deltas"]])) for r in recs)
    if carry >= 3:
        return "carry loss"
    return "no more than other heads" if none >= 3 else "mixed"


def median_r_score(rec: dict) -> float:
    return float(np.median([rec["scores"][f"{l}.{h}"] for l, h in rec["R"]]))


def t2_word(recs: list) -> str:
    s = [median_r_score(r) for r in recs]
    if sum(x < 0 for x in s) >= 3:
        return "suppresses what it attends to"
    return "copies it" if sum(x > 0 for x in s) >= 3 else "mixed"


def bag_word(vals: list) -> str:
    """vals: the statistic at p = 0, 0.25, 0.5, 0.75, 1."""
    if vals[3] <= 0.25:
        return "no"
    if all(b > a for a, b in zip(vals, vals[1:])):
        return "the bag prevents the repulsive bulk"
    return "not monotone: no word"


def read() -> int:
    def get(arm: str, seed: int, name: str) -> dict:
        r = json.loads((OUT / f"{arm}_s{seed}" / f"{name}.json").read_text())
        if r["code"] != code_sha():
            raise x19t.Refused(f"{arm}_s{seed}/{name} is of another code")
        return r

    unit1 = {}
    for arm in ABLATED:
        runs = [get(arm, s, "record") for s in SEEDS]
        gate = [float(np.median(r["e2"][-1])) <= REPULSIVE for r in runs]
        recs = [get(arm, s, "ablate") for s, ok in zip(SEEDS, gate) if ok]
        if not all(r["planted"]["pass"] for r in recs):
            raise x19t.Refused(f"{arm}: a planted check failed")
        unit1[arm] = {"gate": gate, "core_gap_to_x19t": [r.get("core_gap_to_x19t") for r in runs],
                      "T1": t1_word(recs), "T2": t2_word(recs),
                      "per_seed": [{"seed": r["seed"], "n_R": len(r["R"]), "R": r["R_delta"],
                                    "random_median": float(np.median([d["all"] for d in r["random_deltas"]])),
                                    "random_max": max(d["all"] for d in r["random_deltas"]),
                                    "r_score": median_r_score(r), "intact": r["intact_loss"],
                                    "share_seen": r["share_seen"],
                                    "scores_by_layer": [float(np.median([v for k, v in r["scores"].items()
                                                                         if k.startswith(f"{l}.")]))
                                                        for l in range(4)]} for r in recs]}
    old = json.loads((x19t.OUT / "arms" / "bulk.json").read_text())["arms"]
    ladder = {"IID": [old["IID"][f"s{s}"]["e2_rest"][-1] for s in SEEDS]}
    for arm in MIXES:
        ladder[arm] = [get(arm, s, "record")["bulk"]["e2_rest"][-1] for s in SEEDS]
    ladder["SHUF"] = [old["SHUF"][f"s{s}"]["e2_rest"][-1] for s in SEEDS]
    vals = [float(np.median(v)) for v in ladder.values()]
    extra = {arm: {"e2": [float(np.median(get(arm, s, "record")["e2"][-1])) for s in SEEDS],
                   "top_share": [get(arm, s, "record")["bulk"]["top_share"][-1] for s in SEEDS]} for arm in MIXES}
    out = {"unit1": unit1, "unit2": {"e2_rest": ladder, "medians": vals, "word": bag_word(vals), "mix": extra},
           "code": code_sha()}
    write_record(OUT / "reading.json", out, require=("unit1", "unit2"),
                 allow_constant={"unit1": "words and counts may repeat"})
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("train", "ablate", "read"))
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.cmd == "read":
        raise SystemExit(read())
    raise SystemExit({"train": run_train, "ablate": run_ablate}[a.cmd](a.workers))
