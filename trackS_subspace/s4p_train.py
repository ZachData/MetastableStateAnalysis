"""
trackS_subspace/s4p_train.py — S4′'s trainer (`design-S4p.md` "The arms", as recommended for
D2 (a), D3 (a); U1). Built before the freeze (Blocked 224, the user's): no arm is trained until it
is decided; only the harness's known answers (i)–(iii) and θ run before it.

Arms: **Tu2** (L2's config: 2 attention-only layers, d 256, 8 × 32, Shortformer, vocab 5000, ctx
1024), **Tu4** (the same at depth 4), **Tt4** (one block, its LN1 included, applied 4 times;
embedding, unembedding, final LN untied). Init: `s4.toy_init` (TransformerLens's 'gpt2' law) from
the model seed; Tt4 draws one block (`toy_init("R1", seed)`) and applies it at every layer.

Recipe (L2's `training.yaml` and stored optimizer, read): AdamW over **all** parameters (one group,
weight decay 0.05, as R2's checkpoints store it), lr 1e-3 constant, β (0.9, 0.999), eps 1e-8, clip
1.0, batch 32 × 1024, fp32 (TF32 off). Data: `s4p_data`'s pool, chunk order from the data seed.

Losses: **plain** (mean next-token cross-entropy over the batch's 32 × 1023 targets); **hapax**
(2511.05743 Eq. 3: the target at j is dropped if some earlier i ≥ 1 in the sequence has
(x_{i−1}, x_i) = (x_{j−1}, x_j)); **random** (each target dropped independently with probability
``--drop`` = Hapax's measured share on the seed's stream, `share` below). The mean is over the
targets kept in the batch.

The training forward uses `scaled_dot_product_attention` (memory); it equals `s4.toy_forward` to
float32 rounding (tested), which every reader uses. Checkpoints (weights only) on the L-series grid
(step 0, every step 1–26, `s4.LOG_GRID`, every 300); at each, the held-out loss (S4's 16 Pile-CC
documents) and the induction probe (`s4.induction_scores`) go to `log.jsonl`. The stability rule
(design "Stability rule") is read from that log by `stability`. Runs go through
`core/train_guard.py`: a refused run stays refused.

    python -m trackS_subspace.s4p_train train --arm Tu2 --loss plain --seed 0 --steps 75000 --run <dir>
    python -m trackS_subspace.s4p_train share --seed 0             # Hapax's masked share on the stream
    python -m trackS_subspace.s4p_train theta --arm Tu4            # 50 timed steps after 10 discarded
    python -m trackS_subspace.s4p_train known --arm Tu2 --seed 0 --out <dir>   # known answers (i)–(iii)
    HF_HOME=… python -m trackS_subspace.s4p_train fwdcheck --out <dir>         # (v): R2 through the training path
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from trackS_subspace import s4
from trackS_subspace import s4p_data as sd

ARMS = {"Tu2": (2, False), "Tu4": (4, False), "Tt4": (4, True)}
LOSSES = ("plain", "hapax", "random")
LR, WD, BETAS, EPS, CLIP = 1e-3, 0.05, (0.9, 0.999), 1e-8, 1.0
BATCH, CTX, VOCAB = 32, 1024, 5000
POOL = Path("/run/media/system/WDS_500/Mets_hdd_storage/s4p/data/pool.u16")
STABLE_UNTIL, STABLE_RISE = 20_000, 0.05     # unstable: held-out > 1.05 × running min before 20,000
RESUME_EVERY = 300


class TrainArgsRefused(RuntimeError):
    pass


def ckpt_grid(steps: int) -> List[int]:
    g = {0, steps} | set(range(1, 27)) | set(s4.LOG_GRID) | set(range(300, steps + 1, 300))   # the last step too (#466 finding 4)
    return sorted(x for x in g if x <= steps)


# ---------------------------------------------------------------- model

def init_params(arm: str, seed: int, device) -> Dict[str, "object"]:
    """The arm's parameters (leaf tensors). Tt4 holds one block, under `blocks.0.`."""
    L, tied = ARMS[arm]
    w = s4.toy_init("R1" if tied else f"R{L}", seed, device)
    return {k: v.clone().requires_grad_(True) for k, v in w.items()}


def expand(params: Dict[str, "object"], arm: str) -> Dict[str, "object"]:
    """The weights `s4.toy_forward` reads: Tt4's one block aliased at every layer."""
    L, tied = ARMS[arm]
    if not tied:
        return dict(params)
    w = {k: v for k, v in params.items() if not k.startswith("blocks.")}
    for l in range(L):
        w.update({f"blocks.{l}.{k[len('blocks.0.'):]}": v for k, v in params.items() if k.startswith("blocks.0.")})
    return w


def fwd_train(w: Dict[str, "object"], ids):
    """`s4.toy_forward`'s logits, with SDPA's causal attention (scale 1/√d_head, as there)."""
    import torch
    import torch.nn.functional as F
    L = sum(1 for k in w if k.endswith(".attn.W_Q"))
    n = ids.shape[1]
    x = w["embed.W_E"][ids]
    pos = w["pos_embed.W_pos"][:n][None]
    for l in range(L):
        p = f"blocks.{l}."
        h = s4._ln(x, w[p + "ln1.w"], w[p + "ln1.b"])
        qk = h + pos
        q = torch.einsum("bnd,hde->bhne", qk, w[p + "attn.W_Q"]) + w[p + "attn.b_Q"][None, :, None]
        k = torch.einsum("bnd,hde->bhne", qk, w[p + "attn.W_K"]) + w[p + "attn.b_K"][None, :, None]
        v = torch.einsum("bnd,hde->bhne", h, w[p + "attn.W_V"]) + w[p + "attn.b_V"][None, :, None]
        z = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + torch.einsum("bhne,hed->bnd", z, w[p + "attn.W_O"]) + w[p + "attn.b_O"]
    return s4._ln(x, w["ln_final.w"], w["ln_final.b"]) @ w["unembed.W_U"] + w["unembed.b_U"]


# ---------------------------------------------------------------- losses

def hapax_mask(x):
    """(B, n) tokens → (B, n − 1) bool, True where target j (= x[:, j + 1]) is dropped: the bigram
    (x_j, x_{j+1}) occurred at an earlier position of the same sequence."""
    import torch
    B, n = x.shape
    big = x[:, :-1].long() * VOCAB + x[:, 1:].long() + torch.arange(B, device=x.device)[:, None] * VOCAB * VOCAB
    flat = big.reshape(-1)
    uniq, inv = torch.unique(flat, return_inverse=True)
    pos = torch.arange(n - 1, device=x.device).repeat(B)
    first = torch.full((uniq.numel(),), n, device=x.device, dtype=torch.long)
    first = first.scatter_reduce(0, inv, pos, reduce="amin")
    return (first[inv] < pos).reshape(B, n - 1)


def random_mask(shape, drop: float, seed: int, step: int, device):
    import torch
    g = torch.Generator(device=device).manual_seed(seed * 1_000_003 + step)
    return torch.rand(shape, generator=g, device=device) < drop


def loss_of(logits, x, keep):
    import torch.nn.functional as F
    ce = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), x[:, 1:].reshape(-1).long(), reduction="none")
    k = keep.reshape(-1).float()
    if k.sum() == 0:
        raise TrainArgsRefused("a batch with every target dropped")
    return (ce * k).sum() / k.sum(), ce.detach()


# ---------------------------------------------------------------- data

class Stream:
    def __init__(self, data_seed: int, pool: Path = POOL):
        meta = json.loads((pool.parent / "pool.json").read_text())
        self.chunks = sd.chunks(pool)
        self.order = sd.order(len(self.chunks), data_seed)
        self.meta = {"pool_sha256": meta["pool_sha256"], "tokens": meta["tokens"], "chunks": len(self.chunks)}

    def batch(self, step: int, device):
        """Batch for update ``step`` (1-based): chunks order[(step − 1)·B : step·B]."""
        import torch
        i = (step - 1) * BATCH
        if i + BATCH > len(self.order):
            raise TrainArgsRefused(f"step {step} needs chunk {i + BATCH}; the pool holds {len(self.order)}")
        idx = np.sort(self.order[i:i + BATCH])
        return torch.from_numpy(self.chunks[idx].astype(np.int64)).to(device)


# ---------------------------------------------------------------- probes at a checkpoint

def heldout_ids(tok) -> tuple:
    from trackA_force.a1a import DATA
    docs, h = s4.heldout_docs(DATA)
    return [tok.encode(t, add_special_tokens=False).ids[:CTX] for t in docs], h


def heldout_loss(w, ids_list, device) -> float:
    import torch
    ls = []
    with torch.no_grad():
        for x in ids_list:
            xt = torch.tensor([x], device=device)
            lg = fwd_train(w, xt)
            ls.append(float(torch.nn.functional.cross_entropy(lg[0, :-1], xt[0, 1:])))
    return float(np.mean(ls))


def probe(w, device) -> dict:
    import torch
    with torch.no_grad():
        ind = s4.induction_scores({k: v.detach() for k, v in w.items()}, device)
    return {k: ind[k] for k in ("prefix_max", "prev_max", "prefix_argmax", "prev_argmax")}


# ---------------------------------------------------------------- train

def _setup():
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise TrainArgsRefused("no GPU visible: S4′ trains on the 3080 (unset CUDA_VISIBLE_DEVICES)")
    return torch, torch.device("cuda")


def train(a) -> int:
    from core.train_guard import TrainRefused, mark_done, mark_refused, refuse_if_marked
    torch, device = _setup()
    if a.loss == "random" and not (0 < a.drop < 1):
        raise TrainArgsRefused("--loss random needs --drop, Hapax's measured share on this seed")
    run = Path(a.run)
    (run / "ckpt").mkdir(parents=True, exist_ok=True)
    refuse_if_marked(run)
    cfg = {"arm": a.arm, "loss": a.loss, "seed": a.seed, "data_seed": a.seed, "steps": a.steps, "lr": a.lr,
           "wd": WD, "betas": BETAS, "eps": EPS, "clip": CLIP, "batch": BATCH, "ctx": CTX, "drop": a.drop,
           "code": s4.code_sha(), "trainer_sha": _sha(), "dtype": "float32", "tf32": False}
    stream = Stream(a.seed)
    cfg["data"] = stream.meta
    params = init_params(a.arm, a.seed, device)
    opt = torch.optim.AdamW(list(params.values()), lr=a.lr, betas=BETAS, eps=EPS, weight_decay=WD)
    start = 0
    res = run / "resume.pt"
    if res.exists():
        st = torch.load(res, weights_only=True, map_location=device)
        if st["cfg_key"] != _cfg_key(cfg):
            raise TrainArgsRefused(f"{res} was written by another config: {st['cfg_key']}")
        with torch.no_grad():
            for k in params:
                params[k].copy_(st["params"][k])
        opt.load_state_dict(st["opt"])
        start = int(st["step"])
    else:
        (run / "config.json").write_text(json.dumps(cfg, indent=1) + "\n")  # json-writer: the run's config, not a record
    tok, _ = s4.toy_tokenizer("R2")
    hids, hsha = heldout_ids(tok)
    grid = set(ckpt_grid(a.steps))
    logf = open(run / "log.jsonl", "a")
    upto = min(a.steps, a.stop_at or a.steps)

    def checkpoint(s: int, train_loss: Optional[float], masked: Optional[float]):
        w = expand(params, a.arm)
        sdict = {k: v.detach().cpu().clone() for k, v in params.items()}
        torch.save({"params": sdict, "arm": a.arm, "step": s}, run / "ckpt" / f"step{s}.pt")
        row = {"step": s, "train_loss": train_loss, "masked": masked, "heldout": heldout_loss(w, hids, device),
               "heldout_sha": hsha, **probe(w, device), "t": time.time()}
        logf.write(json.dumps(row) + "\n")       # json-writer: one training-log line, read by stability()
        logf.flush()

    if start == 0 and 0 in grid:
        checkpoint(0, None, None)
    t0 = time.time()
    for s in range(start + 1, upto + 1):
        x = stream.batch(s, device)
        if a.loss == "plain":
            keep = torch.ones(BATCH, CTX - 1, dtype=torch.bool, device=device)
        elif a.loss == "hapax":
            keep = ~hapax_mask(x)
        else:
            keep = ~random_mask((BATCH, CTX - 1), a.drop, a.seed, s, device)
        logits = fwd_train(expand(params, a.arm), x)
        loss, _ = loss_of(logits, x, keep)
        lv = float(loss.detach())
        if not math.isfinite(lv):
            mark_refused(run, first_bad=s, reason="non-finite loss")
            raise TrainRefused(f"{run}: non-finite loss at step {s}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(params.values()), CLIP)
        opt.step()
        if s in grid:
            checkpoint(s, lv, float(1 - keep.float().mean()))
        if s % RESUME_EVERY == 0 or s == upto:
            torch.save({"params": {k: v.detach() for k, v in params.items()}, "opt": opt.state_dict(),
                        "step": s, "cfg_key": _cfg_key(cfg)}, res)
        if s % 1000 == 0:
            print(f"step {s} loss {lv:.4f} {(time.time() - t0) / (s - start):.3f} s/step", flush=True)
    logf.close()
    mark_done(run, upto)
    return 0


def _cfg_key(cfg: dict) -> str:
    return json.dumps({k: cfg[k] for k in ("arm", "loss", "seed", "data_seed", "lr", "drop")}, sort_keys=True)


def _sha() -> str:
    import hashlib
    return hashlib.sha256((Path(s4.REPO) / "trackS_subspace/s4p_train.py").read_bytes()).hexdigest()[:12]


def share(a) -> int:
    """Hapax's masked share on seed ``--seed``'s stream, over its first ``--batches`` batches."""
    torch, device = _setup()
    st = Stream(a.seed)
    m = [float(hapax_mask(st.batch(s, device)).float().mean()) for s in range(1, a.batches + 1)]
    print(json.dumps({"seed": a.seed, "batches": a.batches, "share": float(np.mean(m)),
                      "min": min(m), "max": max(m), "paper": 0.317}))
    return 0


def theta(a) -> int:
    """θ: seconds per update on ``--arm`` (plain loss), 50 timed after 10 discarded."""
    torch, device = _setup()
    st = Stream(0)
    params = init_params(a.arm, 0, device)
    opt = torch.optim.AdamW(list(params.values()), lr=LR, betas=BETAS, eps=EPS, weight_decay=WD)
    keep = torch.ones(BATCH, CTX - 1, dtype=torch.bool, device=device)
    for i in range(60):
        if i == 10:
            torch.cuda.synchronize()
            t0 = time.time()
        x = st.batch(i + 1, device)
        loss, _ = loss_of(fwd_train(expand(params, a.arm), x), x, keep)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(params.values()), CLIP)
        opt.step()
    torch.cuda.synchronize()
    th = (time.time() - t0) / 50
    print(json.dumps({"arm": a.arm, "theta_s": th, "h_per_75k": th * 75000 / 3600, "h_per_40k": th * 40000 / 3600,
                      "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
                      "device": torch.cuda.get_device_name(0)}))
    return 0


INIT_LOSS = math.log(VOCAB) + 0.8 ** 2 / 2     # 8.837 (tools/math_checks/s4p_init_loss.py)
KNOWN_STEPS, REPRO_TOL = 100, 1e-5


def known(a) -> int:
    """U1's known answers (i)–(iii) on ``--arm``, seed ``--seed``: (i) step-0 held-out loss within
    2 % of INIT_LOSS; (ii) each weight tensor's std within 5 % of 0.8/√256 (LN, biases: (1, 0));
    (iii) two runs of 100 steps from the same seed give train losses equal to REPRO_TOL."""
    from core.records import write_record
    torch, device = _setup()
    out = Path(a.out)
    p = init_params(a.arm, a.seed, device)
    sd0 = 0.8 / math.sqrt(256)
    law = {}
    for k, v in p.items():
        v = v.detach()
        if k.endswith(("W_E", "W_pos", "W_U", "W_Q", "W_K", "W_V", "W_O")):
            law[k] = {"std": float(v.std()), "want": sd0, "ok": abs(float(v.std()) / sd0 - 1) <= 0.05}
        else:
            want = 1.0 if k.endswith((".w", "ln_final.w")) else 0.0
            law[k] = {"value": want, "ok": bool((v == want).all())}
    tok, _ = s4.toy_tokenizer("R2")
    hids, hsha = heldout_ids(tok)
    l0 = heldout_loss(expand(p, a.arm), hids, device)
    runs = []
    for r in ("a", "b"):
        d = out / f"repro_{r}"
        if d.exists():
            raise TrainArgsRefused(f"{d} exists: known answers run on fresh directories")
        train(argparse.Namespace(arm=a.arm, loss="plain", seed=a.seed, steps=KNOWN_STEPS, stop_at=0,
                                 lr=LR, drop=0.0, run=str(d)))
        runs.append({json.loads(x)["step"]: json.loads(x)["train_loss"]
                     for x in (d / "log.jsonl").read_text().splitlines() if json.loads(x)["step"] > 0})
    steps = sorted(runs[0])
    diff = max(abs(runs[0][s] - runs[1][s]) for s in steps)
    rec = {"arm": a.arm, "seed": a.seed, "code": s4.code_sha(), "trainer_sha": _sha(),
           "i": {"heldout_step0": l0, "want": INIT_LOSS, "rel": l0 / INIT_LOSS - 1, "ok": abs(l0 / INIT_LOSS - 1) <= 0.02,
                 "uniform_ln_v": math.log(VOCAB), "heldout_sha": hsha},
           "ii": {"tensors": law, "ok": all(x["ok"] for x in law.values())},
           "iii": {"steps_compared": steps, "max_abs_diff": diff, "tol": REPRO_TOL, "ok": diff <= REPRO_TOL,
                   "loss_at_last": runs[0][steps[-1]], "last_step": steps[-1]},
           "device": torch.cuda.get_device_name(0)}
    rec["ok"] = rec["i"]["ok"] and rec["ii"]["ok"] and rec["iii"]["ok"]
    write_record(out / "known.json", rec, require=["i", "iii"])
    print(json.dumps({k: (v["ok"] if isinstance(v, dict) and "ok" in v else v) for k, v in rec.items()
                      if k in ("i", "ii", "iii", "ok")}), json.dumps({"i": rec["i"]["heldout_step0"],
                      "iii": diff, "loss_last": runs[0][steps[-1]]}))
    return 0


FWD_STEPS = (946, 14146, 75000)     # R2: transition 1's rise, induction's date, the end
FWD_LOSS_TOL, FWD_GRAD_TOL = 1e-5, 1e-4   # placed 2026-12-06 before the first run (#466 finding 1)


def fwdcheck(a) -> int:
    """Known answer (v) (#466 finding 1): the training path on trained weights. At R2's FWD_STEPS,
    on 4 pool sequences of 1024 tokens (seed 0's first batch), `fwd_train` (SDPA) against
    `s4.toy_forward`: the loss (relative difference ≤ FWD_LOSS_TOL) and each parameter's gradient
    (‖g_train − g_ref‖ / ‖g_ref‖ ≤ FWD_GRAD_TOL). R2's loss on our data is recorded beside."""
    from core.records import write_record
    torch, device = _setup()
    x = Stream(0).batch(1, device)[:4]
    keep = torch.ones(4, CTX - 1, dtype=torch.bool, device=device)
    rows = {}
    for st in FWD_STEPS:
        w0, _ = s4.toy_load("R2", st, device)
        out = {}
        for name, f in (("train", fwd_train), ("ref", lambda w, ids: s4.toy_forward(w, ids)[2])):
            w = {k: v.clone().requires_grad_(True) for k, v in w0.items()}
            loss, _ = loss_of(f(w, x), x, keep)
            g = torch.autograd.grad(loss, list(w.values()))
            out[name] = (float(loss.detach()), dict(zip(w, g)))
        lt, gt = out["train"]
        lr_, gr = out["ref"]
        # b_K's exact gradient is 0 (q_i·b_K is constant over keys j; softmax ignores a row shift:
        # s4p_shortformer_split fact 2), so its relative difference divides rounding by rounding.
        # Placed after the first run read 3–17 there: b_K is read as ‖g‖ / ‖g_total‖ ≤ FWD_GRAD_TOL
        # on both paths; every other tensor by its relative difference.
        tot = float(torch.sqrt(sum((g ** 2).sum() for g in gr.values())))
        bk = {k: max(float(gt[k].norm()), float(gr[k].norm())) / tot for k in gr if k.endswith("b_K")}
        rel = {k: float((gt[k] - gr[k]).norm() / gr[k].norm()) for k in gr if not k.endswith("b_K")}
        worst = max(rel, key=rel.get)
        rows[str(st)] = {"loss_train": lt, "loss_ref": lr_, "loss_rel": abs(lt - lr_) / abs(lr_),
                         "grad_rel_max": rel[worst], "grad_rel_worst": worst, "grad_rel": rel,
                         "b_K_over_total": bk,
                         "ok": abs(lt - lr_) / abs(lr_) <= FWD_LOSS_TOL and rel[worst] <= FWD_GRAD_TOL
                         and max(bk.values()) <= FWD_GRAD_TOL}
        print(st, {k: v for k, v in rows[str(st)].items() if k != "grad_rel"}, flush=True)
    rec = {"code": s4.code_sha(), "trainer_sha": _sha(), "steps": list(FWD_STEPS), "tokens": [4, CTX],
           "tol": {"loss": FWD_LOSS_TOL, "grad": FWD_GRAD_TOL}, "rows": rows,
           "ok": all(r["ok"] for r in rows.values()), "device": torch.cuda.get_device_name(0)}
    write_record(Path(a.out) / "fwdcheck.json", rec, require=["rows"])
    print("ok", rec["ok"])
    return 0


def load_ckpt(run: Path, step: int, device) -> Dict[str, "object"]:
    """A reader's weights at ``step`` (refused unless the run's clean segments cover it)."""
    import torch
    from core.train_guard import check_readable
    check_readable(run, step)
    ck = torch.load(run / "ckpt" / f"step{step}.pt", weights_only=True, map_location=device)
    return expand({k: v.to(torch.float32) for k, v in ck["params"].items()}, ck["arm"])


def stability(log_rows: Sequence[dict]) -> dict:
    """The design's stability rule on a run's log: unstable iff the held-out loss rises more than
    5 % above its running minimum at a checkpoint before step 20,000."""
    run_min, first = math.inf, None
    for r in sorted(log_rows, key=lambda r: r["step"]):
        h = r["heldout"]
        if r["step"] < STABLE_UNTIL and run_min < math.inf and h > (1 + STABLE_RISE) * run_min and first is None:
            first = r["step"]
        run_min = min(run_min, h)
    return {"unstable": first is not None, "first_step": first}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("cmd", choices=("train", "share", "theta", "known", "fwdcheck"))
    ap.add_argument("--arm", choices=tuple(ARMS), default="Tu4")
    ap.add_argument("--loss", choices=LOSSES, default="plain")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=75000)
    ap.add_argument("--stop-at", type=int, default=0, help="end this segment early (resumable)")
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--drop", type=float, default=0.0)
    ap.add_argument("--batches", type=int, default=200)
    ap.add_argument("--run")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    return {"train": train, "share": share, "theta": theta, "known": known,
            "fwdcheck": fwdcheck}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
