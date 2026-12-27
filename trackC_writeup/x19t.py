"""trackC_writeup/x19t.py — X19t: the OV turn in a toy. Small GPT-NeoX language models (Pythia's block: parallel
attention + MLP, LayerNorm, rotary) on Pile tokens, CPU, with the data and the optimiser changed one at a time.

    python -m trackC_writeup.x19t prep                      # the token stream (top-8192 ids; rarer tokens dropped)
    python -m trackC_writeup.x19t train --arm A --seed 0    # one run; writes its cores at every checkpoint
    python -m trackC_writeup.x19t show                      # the pilot's table

E2 is C10's producer (``c9_u2.attractive_fraction``) on each head's core V O: the attractive share of the
eigenvalue energy. 0.5 at init; near 0 is a repulsive head.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from core.records import write_record

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("METS_DATA", REPO / "data"))
OUT = DATA / "trackC" / "x19t"
SHARD = Path("/run/media/system/HDD_1TB/mets_data/c4/pile/document-00000-of-00020.bin")
ROW = 2049
N_ROWS = 16000
V = 8192
CTX = 128
BATCH = 64
CHECKPOINTS = (0, 16, 32, 64, 128, 192, 256, 384, 512, 768, 1000, 1500, 2000)


class Refused(RuntimeError):
    pass


# ---------------------------------------------------------------- the token stream


def remap(rows: np.ndarray, v: int = V):
    """(stream, row_end, kept ids): the v most frequent ids mapped to 0..v-1 by frequency, the rest dropped;
    ``row_end[r]`` is where row r's tokens end in the stream."""
    counts = np.bincount(rows.ravel(), minlength=65536)
    top = np.argsort(-counts, kind="stable")[:v]
    lut = np.full(65536, -1, np.int32)
    lut[top] = np.arange(v)
    mapped = lut[rows]
    keep = mapped >= 0
    return mapped[keep].astype(np.uint16), np.cumsum(keep.sum(1)), top


def bigram_stream(stream: np.ndarray, n: int, chains: int, seed: int, v: int = V) -> np.ndarray:
    """(chains, ceil(n / chains)) tokens from the stream's own bigram table: each next token is drawn from the
    observed successors of the current one."""
    cur, nxt = stream[:-1], stream[1:]
    order = np.argsort(cur, kind="stable")
    succ = nxt[order]
    cnt = np.bincount(cur, minlength=v)
    off = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    rng = np.random.default_rng(seed)
    length = int(math.ceil(n / chains))
    out = np.zeros((chains, length), np.uint16)
    state = stream[rng.integers(0, len(stream), chains)].astype(np.int64)
    for t in range(length):
        dead = cnt[state] == 0
        if dead.any():
            state[dead] = stream[rng.integers(0, len(stream), int(dead.sum()))]
        out[:, t] = state
        state = succ[off[state] + (rng.random(chains) * cnt[state]).astype(np.int64)].astype(np.int64)
    return out


def prep() -> None:
    n = SHARD.stat().st_size // (2 * ROW)
    rows = np.array(np.memmap(SHARD, dtype="<u2", mode="r", shape=(n, ROW))[:N_ROWS])
    stream, row_end, top = remap(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "stream.npy", stream)
    np.save(OUT / "row_end.npy", row_end)
    big = bigram_stream(stream, len(stream), 8192, seed=0)
    np.save(OUT / "bigram.npy", big)
    meta = {"rows": N_ROWS, "v": V, "tokens": int(len(stream)), "kept_share": float(len(stream) / rows.size),
            "stream_sha256": hashlib.sha256(stream.tobytes()).hexdigest()[:12],
            "bigram_sha256": hashlib.sha256(big.tobytes()).hexdigest()[:12]}
    write_record(OUT / "prep.json", meta, require=["tokens"])
    print(meta)


# ---------------------------------------------------------------- batches


class Source:
    """Batches of (BATCH, CTX) ids for one data arm. ``natural`` cuts a window inside one row; ``shuffled``
    permutes each window's tokens; ``iid`` draws every token from the unigram law; ``bigram`` cuts a window of
    the bigram chain."""

    def __init__(self, kind: str, seed: int, root: Path = OUT):
        self.kind = kind
        self.rng = np.random.default_rng([seed, 1])
        self.stream = np.load(root / "stream.npy")
        row_end = np.load(root / "row_end.npy")
        start = np.concatenate([[0], row_end[:-1]])
        ok = (row_end - start) >= CTX
        self.start, self.room = start[ok], (row_end - start)[ok] - CTX + 1
        self.big = np.load(root / "bigram.npy") if kind == "bigram" else None

    def windows(self) -> np.ndarray:
        r = self.rng.integers(0, len(self.start), BATCH)
        s = self.start[r] + (self.rng.random(BATCH) * self.room[r]).astype(np.int64)
        return self.stream[s[:, None] + np.arange(CTX)].astype(np.int64)

    def __call__(self) -> np.ndarray:
        if self.kind == "natural":
            return self.windows()
        if self.kind == "shuffled":
            return self.rng.permuted(self.windows(), axis=1)
        if self.kind == "iid":
            return self.stream[self.rng.integers(0, len(self.stream), (BATCH, CTX))].astype(np.int64)
        if self.kind == "bigram":
            c = self.rng.integers(0, self.big.shape[0], BATCH)
            s = self.rng.integers(0, self.big.shape[1] - CTX + 1, BATCH)
            return self.big[c[:, None], s[:, None] + np.arange(CTX)].astype(np.int64)
        raise Refused(f"unknown data kind {self.kind!r}")


# ---------------------------------------------------------------- arms and the model

BASE = {"data": "natural", "d": 128, "layers": 4, "heads": 4, "lr": 1e-3, "warmup": 100, "beta1": 0.9,
        "beta2": 0.95, "wd": 0.01, "mlp": 4}
ARMS: Dict[str, Dict] = {
    "A": {},
    "H8": {"heads": 8},
}


def cfg(arm: str) -> Dict:
    if arm not in ARMS:
        raise Refused(f"unknown arm {arm!r}")
    return {**BASE, **ARMS[arm]}


def build(c: Dict, seed: int):
    import torch
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    torch.manual_seed(seed)
    hc = GPTNeoXConfig(vocab_size=V, hidden_size=c["d"], num_hidden_layers=c["layers"],
                       num_attention_heads=c["heads"], intermediate_size=max(c["mlp"], 1) * c["d"],
                       max_position_embeddings=CTX, use_cache=False, attn_implementation="sdpa",
                       hidden_dropout=0.0, attention_dropout=0.0)
    return GPTNeoXForCausalLM(hc)


def cores(model) -> np.ndarray:
    """Every head's OV core V O as (layers, heads, dh, dh), float64; NeoX packs query_key_value per head as
    [q, k, v]."""
    out = []
    for layer in model.gpt_neox.layers:
        a = layer.attention
        q, o = a.query_key_value.weight.detach(), a.dense.weight.detach()
        d, H = o.shape[0], a.num_attention_heads
        dh = o.shape[1] // H
        Vw = q.reshape(H, 3, dh, d)[:, 2].double()
        Ow = o.reshape(d, H, dh).permute(1, 0, 2).double()
        out.append((Vw @ Ow).numpy())
    return np.stack(out)


def e2_heads(C: np.ndarray) -> np.ndarray:
    """(layers, heads) attractive fractions."""
    from trackC_writeup.c9_u2 import attractive_fraction
    return np.array([[attractive_fraction(c) for c in layer] for layer in C])


def lr_at(c: Dict, step: int) -> float:
    return c["lr"] * min(1.0, (step + 1) / max(c["warmup"], 1))


def held_out_loss(model, src_batches: List[np.ndarray]) -> float:
    import torch
    with torch.no_grad():
        return float(np.mean([model(input_ids=torch.from_numpy(x), labels=torch.from_numpy(x)).loss.item()
                              for x in src_batches]))


def train(arm: str, seed: int, out: Path, steps: int, threads: int) -> Path:
    import torch
    torch.set_num_threads(threads)
    c = cfg(arm)
    run = out / f"{arm}_s{seed}"
    run.mkdir(parents=True, exist_ok=True)
    rec_p = run / "record.json"
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    if rec_p.exists() and json.loads(rec_p.read_text()).get("done"):
        print(f"{run.name}: already done")
        return rec_p
    model = build(c, seed)
    model.train()
    src = Source(c["data"], seed)
    fixed = Source(c["data"], 10_000)
    held = [fixed() for _ in range(2)]
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], betas=(c["beta1"], c["beta2"]), eps=1e-8,
                            weight_decay=c["wd"])
    rec = {"arm": arm, "seed": seed, "cfg": c, "code": sha, "prep": json.loads((OUT / "prep.json").read_text()),
           "steps": steps, "points": [], "done": False}
    marks = [s for s in CHECKPOINTS if s <= steps]
    kept = {}
    t0 = time.time()
    last = None
    for step in range(steps + 1):
        if step in marks:
            C = cores(model)
            e2 = e2_heads(C)
            kept[f"s{step}"] = C.astype(np.float32)
            point = {"step": step, "e2": e2.tolist(), "median_e2": float(np.median(e2)),
                     "train_loss": last, "held_loss": held_out_loss(model, held), "seconds": time.time() - t0}
            rec["points"].append(point)
            write_record(rec_p, rec, require=["points"])
            print(f"{run.name} step {step}: median E2 {point['median_e2']:.3f} "
                  f"held {point['held_loss']:.3f} ({point['seconds']:.0f} s)", flush=True)
        if step == steps:
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(c, step)
        x = torch.from_numpy(src())
        opt.zero_grad(set_to_none=True)
        loss = model(input_ids=x, labels=x).loss
        loss.backward()
        opt.step()
        last = float(loss.item())
        if not math.isfinite(last):
            raise Refused(f"{run.name}: loss {last} at step {step}")
    np.savez_compressed(run / "cores.npz", **kept)
    rec["done"] = True
    write_record(rec_p, rec, require=["points"])
    return rec_p


def show(out: Path) -> None:
    for p in sorted(out.glob("*/record.json")):
        r = json.loads(p.read_text())
        pts = r["points"]
        print(f"{p.parent.name:14s}" + " ".join(f"{q['step']}:{q['median_e2']:.2f}/{q['held_loss']:.2f}" for q in pts))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "train", "show"])
    ap.add_argument("--arm", default="A")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=OUT / "pilot")
    a = ap.parse_args(argv)
    if a.cmd == "prep":
        prep()
    elif a.cmd == "train":
        train(a.arm, a.seed, a.out, a.steps, a.threads)
    else:
        show(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
