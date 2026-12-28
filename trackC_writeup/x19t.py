"""trackC_writeup/x19t.py — X19t: the OV turn in a toy. Small GPT-NeoX language models (Pythia's block: parallel
attention + MLP, LayerNorm, rotary) on Pile tokens, CPU, with the data and the optimiser changed one at a time.

    python -m trackC_writeup.x19t prep                      # the token stream (top-8192 ids; rarer tokens dropped)
    python -m trackC_writeup.x19t train --arm A --seed 0    # one run; writes its cores at every checkpoint
    python -m trackC_writeup.x19t show                      # the pilot's table
    python -m trackC_writeup.x19t plant                     # the reading's planted checks; refuses
    python -m trackC_writeup.x19t arms                      # design-X19t.md's arms × seeds 1–4, in turn; resumes
    python -m trackC_writeup.x19t read                      # reading.json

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
from typing import Dict, List, Optional, Sequence

import numpy as np

from core.record_load import fingerprint, load_record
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
            # a restart from a token that has a successor (only a token seen once, at the very end, has none)
            state[dead] = cur[rng.integers(0, len(cur), int(dead.sum()))]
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
    "IID": {"heads": 8, "data": "iid"},
    "SHUF": {"heads": 8, "data": "shuffled"},
    "BIG": {"heads": 8, "data": "bigram"},
    "B0": {"heads": 8, "beta1": 0.0},
    "WD0": {"heads": 8, "wd": 0.0},
}
SCORED = ("H8", "IID", "SHUF", "BIG", "B0", "WD0")          # design-X19t.md
SEEDS = (1, 2, 3, 4)
STEPS = 768                                                 # the read step
KEPT_AT, GONE_AT = 0.25, 0.35                               # L ≤ / ≥ these, all four seeds
SLOW_ARMS = ("B0", "WD0")                                   # same data as H8: a "gone" must not be slowness
DATA_ARMS = ("IID", "SHUF", "BIG")
IDLE_SHARE = 0.25
TOP_COPY = 1000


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
        d, H = o.shape[0], a.config.num_attention_heads
        dh = o.shape[1] // H
        Vw = q.reshape(H, 3, dh, d)[:, 2].double()
        Ow = o.reshape(d, H, dh).permute(1, 0, 2).double()
        out.append((Vw @ Ow).numpy())
    return np.stack(out)


def e2_heads(C: np.ndarray) -> np.ndarray:
    """(layers, heads) attractive fractions."""
    from trackC_writeup.c9_u2 import attractive_fraction
    return np.array([[attractive_fraction(c) for c in layer] for layer in C])


def copy_score(model, top: Optional[int] = None) -> List[float]:
    """Each last-layer head's direct path: M[s, t] = the logit id s gets from the head reading id t's embedding
    (W_U · γ_out Π · W_O W_V · γ_in Π · W_E), over the ``top`` most frequent ids; the score is the mean over t of
    (M[t, t] − mean_s M[s, t]) / sd_s M[s, t]. Negative: the head lowers the token it reads."""
    import torch
    top = TOP_COPY if top is None else top
    with torch.no_grad():
        g = model.gpt_neox
        layer = g.layers[-1]
        a = layer.attention
        q, o = a.query_key_value.weight.double(), a.dense.weight.double()
        d, H = o.shape[0], a.config.num_attention_heads
        dh = d // H
        E = g.embed_in.weight[:top].double()
        E = (E - E.mean(1, keepdim=True)) * layer.input_layernorm.weight.double()
        U = model.embed_out.weight[:top].double() * g.final_layer_norm.weight.double()
        U = U - U.mean(1, keepdim=True)
        V = q.reshape(H, 3, dh, d)[:, 2]
        O = o.reshape(d, H, dh).permute(1, 0, 2)
        out = []
        for h in range(H):
            M = (U @ O[h]) @ (V[h] @ E.T)
            z = (M.diagonal() - M.mean(0)) / M.std(0)
            out.append(float(z.mean()))
    return out


def code_token() -> str:
    """What a run record was measured by: this file and the module that computes E2."""
    return fingerprint(__file__, Path(__file__).with_name("c9_u2.py"))


def lr_at(c: Dict, step: int) -> float:
    return c["lr"] * min(1.0, (step + 1) / max(c["warmup"], 1))


def held_out_loss(model, src_batches: List[np.ndarray]) -> float:
    import torch
    with torch.no_grad():
        return float(np.mean([model(input_ids=torch.from_numpy(x), labels=torch.from_numpy(x)).loss.item()
                              for x in src_batches]))


def train(arm: str, seed: int, out: Path, steps: int, threads: int, root: Path = OUT) -> Path:
    import torch
    torch.set_num_threads(threads)
    c = cfg(arm)
    run = out / f"{arm}_s{seed}"
    run.mkdir(parents=True, exist_ok=True)
    rec_p = run / "record.json"
    sha = code_token()
    prep_now = json.loads((root / "prep.json").read_text())
    if rec_p.exists() and json.loads(rec_p.read_text()).get("done"):
        # a finished run is skipped only if this code, config and data made it; else refused (RecordStale)
        load_record(rec_p, expect={"code": sha, "cfg": c, "prep": prep_now, "steps": steps})
        print(f"{run.name}: already done")
        return rec_p
    model = build(c, seed)
    model.train()
    src = Source(c["data"], seed, root)
    fixed = Source(c["data"], 10_000, root)
    held = [fixed() for _ in range(2)]
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], betas=(c["beta1"], c["beta2"]), eps=1e-8,
                            weight_decay=c["wd"])
    rec = {"arm": arm, "seed": seed, "cfg": c, "code": sha, "prep": prep_now,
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
                     "norm": np.linalg.norm(C, axis=(2, 3)).tolist(), "copy_last": copy_score(model),
                     "held_loss": held_out_loss(model, held), "seconds": time.time() - t0}
            if last is not None:                               # step 0 has no training loss yet
                point["train_loss"] = last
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


# ---------------------------------------------------------------- the reading (design-X19t.md)


def L_of(e2_last: Sequence[float]) -> float:
    return float(np.median(e2_last))


def word(Ls: Sequence[float]) -> str:
    if len(Ls) != len(SEEDS):
        return "incomplete"
    if all(x <= KEPT_AT for x in Ls):
        return "kept"
    if all(x >= GONE_AT for x in Ls):
        return "gone"
    return "between"


def plant(seed: int = 99) -> Dict:
    """The reading on cores whose answer is known: the init (not turned), the init shifted to repulsion, a mix."""
    model = build(cfg("H8"), seed)
    C = cores(model)[-1]                                       # (heads, dh, dh), the last layer
    c = float(np.mean([np.abs(np.linalg.eigvals(x)).mean() for x in C]))
    low = C - c * np.eye(C.shape[1])
    L0 = L_of(e2_heads(C[None])[0])
    L1 = L_of(e2_heads(low[None])[0])
    res = {"init": [L0] * len(SEEDS), "shifted": [L1] * len(SEEDS), "mixed": [L0, L0, L1, L1]}
    words = {k: word(v) for k, v in res.items()}
    return {"L": res, "words": words, "pass": words == {"init": "gone", "shifted": "kept", "mixed": "between"}}


def read_arms(recs: Dict[str, List[Dict]], step: int = STEPS) -> Dict:
    """``recs[arm]``: the arm's four run records. The words, the gate and the two guards."""
    at = lambda r, s: next(p for p in r["points"] if p["step"] == s)          # noqa: E731
    growth = lambda r: float(np.median(np.array(at(r, step)["norm"][-1]) / np.array(at(r, 0)["norm"][-1])))  # noqa: E731
    out: Dict = {"arms": {}}
    base = recs["H8"]
    loss_384 = float(np.median([at(r, 384)["held_loss"] for r in base]))
    base_growth = float(np.median([growth(r) for r in base]))
    for arm, rs in recs.items():
        Ls = [L_of(at(r, step)["e2"][-1]) for r in rs]
        a = {"L": Ls, "word": word(Ls), "held_loss": [at(r, step)["held_loss"] for r in rs],
             "growth": [growth(r) for r in rs],
             "heads_le_kept": [int((np.array(at(r, step)["e2"][-1]) <= KEPT_AT).sum()) for r in rs],
             "copy_last_median": [float(np.median(at(r, step)["copy_last"])) for r in rs]}
        if a["word"] == "gone" and arm in SLOW_ARMS and float(np.median(a["held_loss"])) > loss_384:
            a["word"] = "gone-or-slower"
        if a["word"] == "gone" and arm in DATA_ARMS \
                and float(np.median(a["growth"])) - 1 < IDLE_SHARE * (base_growth - 1):
            a["word"] = "gone, heads idle"
        out["arms"][arm] = a
    out["gate"] = {"h8_kept": out["arms"]["H8"]["word"] == "kept", "loss_384": loss_384, "base_growth": base_growth}
    if not out["gate"]["h8_kept"]:                       # design-X19t.md: then no other arm is read as removing it
        for arm, a in out["arms"].items():
            if arm != "H8":
                a["word"] = "unread: H8 did not replicate"
    return out


def read(out: Path) -> Dict:
    checks = plant()
    if not checks["pass"]:
        raise Refused(f"planted checks fail: {checks}")
    recs: Dict[str, List[Dict]] = {}
    codes = set()
    for arm in SCORED:
        recs[arm] = []
        for seed in SEEDS:
            r = json.loads((out / f"{arm}_s{seed}" / "record.json").read_text())
            if not r.get("done") or r["cfg"] != cfg(arm) or r["seed"] != seed:
                raise Refused(f"{arm}_s{seed}: unfinished, or not this design's configuration")
            codes.add((r["code"], r["prep"]["stream_sha256"], r["prep"]["bigram_sha256"]))
            recs[arm].append(r)
    if len(codes) != 1:
        raise Refused(f"records from more than one code or data version: {sorted(codes)}")
    res = {"code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12], "records": sorted(codes)[0][0],
           "plant": checks, **read_arms(recs)}
    write_record(out / "reading.json", res, require=["arms"])
    return res


def show(out: Path) -> None:
    for p in sorted(out.glob("*/record.json")):
        r = json.loads(p.read_text())
        pts = r["points"]
        print(f"{p.parent.name:14s}" + " ".join(f"{q['step']}:{q['median_e2']:.2f}/{q['held_loss']:.2f}" for q in pts))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "train", "show", "plant", "arms", "read"])
    ap.add_argument("--arm", default="A")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    a.out = a.out or OUT / ("arms" if a.cmd in ("arms", "read") else "pilot")
    if a.cmd == "prep":
        prep()
    elif a.cmd == "train":
        train(a.arm, a.seed, a.out, a.steps, a.threads)
    elif a.cmd == "plant":
        res = plant()
        print(res["words"], res["pass"])
        return 0 if res["pass"] else 1
    elif a.cmd == "arms":
        for seed in SEEDS:                                     # seed by seed: every arm gets one before any gets two
            for arm in SCORED:
                train(arm, seed, a.out, STEPS, a.threads)
    elif a.cmd == "read":
        res = read(a.out)
        for arm, v in res["arms"].items():
            print(f"{arm:5s} {v['word']:18s} L {[round(x, 2) for x in v['L']]}")
    else:
        show(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
