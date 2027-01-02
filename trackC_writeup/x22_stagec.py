"""
X22 stage C, the toy (design-X22-stageC.md): does a start whose attention pushes tokens apart train slower, or
travel further, than a size-matched start that does not? x19t's H8 model and data; CPU.

    python -m trackC_writeup.x22_stagec dose                     # step 0 only: the edit's size; refuses
    python -m trackC_writeup.x22_stagec train --arms intact,null,halflr [--workers 4]      # the gate's runs
    python -m trackC_writeup.x22_stagec read gate
    python -m trackC_writeup.x22_stagec train --arms sym,anti
    python -m trackC_writeup.x22_stagec read arms
"""
import argparse
import json
import math
import multiprocessing as mp
import os

import numpy as np

from core.record_load import fingerprint
from core.records import write_record
from trackC_writeup import x19t

OUT = x19t.OUT.parent / "x22" / "stagec"
SEEDS = (1, 2, 3, 4)
#        arm: (edit at init, seeds, learning-rate factor)
ARMS = {"intact": (None, SEEDS, 1.0), "null": (None, (5, 6, 7, 8), 1.0), "halflr": (None, SEEDS, 0.5),
        "sym": ("sym", SEEDS, 1.0), "anti": ("anti", SEEDS, 1.0)}
STEPS, EVERY = 1024, 32
CORE_MARKS = (0, 256, 512, 768, 1024)
LOSS_AT, LOSS_BESIDE = 5.25, 5.65
ALPHAS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
FALL_AT, CTL_SLACK = 0.2, 0.05
BAR_FLOOR = {"T": float(EVERY), "D": 0.05}
LOSS0_SLACK = 0.1


def heads_of(model):
    """(layer, head, qkv weight, output weight, head width, model width), in order."""
    H = model.config.num_attention_heads
    for li, layer in enumerate(model.gpt_neox.layers):
        q, o = layer.attention.query_key_value.weight, layer.attention.dense.weight
        d = o.shape[0]
        for h in range(H):
            yield li, h, q, o, o.shape[1] // H, d


def parts(q, o, h: int, dh: int, d: int):
    """Head h's Q, K, V (dh x d) and O (d x dh) as float64 copies; NeoX packs [head][q, k, v][dh]."""
    Q, K, V = (q.detach()[h * 3 * dh + j * dh: h * 3 * dh + (j + 1) * dh].double() for j in range(3))
    return Q, K, V, o.detach()[:, h * dh:(h + 1) * dh].double()


def edit(model, kind: str, alpha: float) -> None:
    """Add to every head's residual-space OV map O V a part of Frobenius size alpha * ||O V||: ``sym`` adds
    -c V'V (symmetric, negative semidefinite), ``anti`` adds c V'JV (antisymmetric)."""
    import torch
    with torch.no_grad():
        for _, h, q, o, dh, d in heads_of(model):
            _, _, V, O = parts(q, o, h, dh, d)
            if kind == "sym":
                D = -V.T
            elif kind == "anti":
                J = torch.zeros(dh, dh, dtype=torch.float64)
                i = torch.arange(0, dh, 2)
                J[i, i + 1], J[i + 1, i] = 1.0, -1.0
                D = V.T @ J
            else:
                raise x19t.Refused(f"unknown edit {kind!r}")
            c = alpha * torch.linalg.norm(O @ V) / torch.linalg.norm(D @ V)
            o[:, h * dh:(h + 1) * dh] += (c * D).to(o.dtype)


def held_batches():
    src = x19t.Source("natural", 10_000)
    return [src() for _ in range(2)]


def states(model, x):
    """The embedding and each layer's output, before the final LayerNorm."""
    got = []
    hook = model.gpt_neox.final_layer_norm.register_forward_pre_hook(lambda m, inp: got.append(inp[0]))
    try:
        out = model.gpt_neox(input_ids=x, output_hidden_states=True)
    finally:
        hook.remove()
    return list(out.hidden_states[:-1]) + [got[0]]


def energy(state):
    """E_1 per window of the unit rows: (1 / 2 n^2) sum_ij exp(cos_ij), ``core.metrics``' energy at beta 1."""
    import torch
    u = state.double()
    u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    n = u.shape[1]
    return torch.exp(u @ u.transpose(1, 2)).sum((1, 2)) / (2.0 * n * n)


def fall_share(model, batches) -> float:
    """The share of (window, layer step) whose energy drops by more than the repo's relative tolerance."""
    import torch

    from core.metrics import ENERGY_VIOLATION_REL_TOL
    falls = n = 0
    with torch.no_grad():
        for x in batches:
            E = torch.stack([energy(s) for s in states(model, torch.from_numpy(x))], 1)
            drop = -(E[:, 1:] - E[:, :-1]) / E[:, :-1].abs()
            falls, n = falls + int((drop > ENERGY_VIOLATION_REL_TOL).sum()), n + drop.numel()
    return falls / n


def size_srank(M):
    """(log Frobenius norm, log stable rank)."""
    import torch
    s = torch.linalg.svdvals(M)
    f2 = float((s * s).sum())
    return 0.5 * math.log(f2), math.log(f2 / float(s[0] ** 2))


def invariants(model) -> dict:
    """Per layer, basis-free numbers: medians over heads of the OV core's attractive share and of the log size and
    log stable rank of O V and Q'K; the same two for the MLP's product."""
    from trackC_writeup.c9_u2 import attractive_fraction
    per: dict = {}
    for li, h, q, o, dh, d in heads_of(model):
        Q, K, V, O = parts(q, o, h, dh, d)
        ov, qk = size_srank(O @ V), size_srank(Q.T @ K)
        row = per.setdefault(li, {k: [] for k in ("ov_e2", "ov_norm", "ov_srank", "qk_norm", "qk_srank")})
        for k, v in zip(row, (attractive_fraction((V @ O).numpy()), *ov, *qk)):
            row[k].append(float(v))
    out: dict = {}
    for li, layer in enumerate(model.gpt_neox.layers):
        for k, v in per[li].items():
            out.setdefault(k, []).append(float(np.median(v)))
        mlp = layer.mlp
        n, r = size_srank(mlp.dense_4h_to_h.weight.detach().double() @ mlp.dense_h_to_4h.weight.detach().double())
        out.setdefault("mlp_norm", []).append(n)
        out.setdefault("mlp_srank", []).append(r)
    return out


def code_sha() -> str:
    here = x19t.Path(__file__)
    return fingerprint(__file__, here.with_name("x19t.py"), here.with_name("c9_u2.py"))


def start(kind, seed: int, alpha):
    model = x19t.build(x19t.cfg("H8"), seed)
    if kind is not None:
        edit(model, kind, alpha)
    return model


def dose() -> int:
    """The smallest ladder alpha at which the symmetric edit's step-0 fall share is >= FALL_AT on every seed; the
    antisymmetric edit of that size must leave the share within CTL_SLACK of the intact start's on every seed."""
    batches = held_batches()
    base = {s: fall_share(start(None, s, None), batches) for s in SEEDS}
    table, chosen = {}, None
    for a in ALPHAS:
        sym = {s: fall_share(start("sym", s, a), batches) for s in SEEDS}
        anti = {s: fall_share(start("anti", s, a), batches) for s in SEEDS}
        table[str(a)] = {"sym": sym, "anti": anti}
        print("alpha", a, "sym", [round(v, 3) for v in sym.values()], "anti", [round(v, 3) for v in anti.values()],
              flush=True)
        if min(sym.values()) >= FALL_AT:
            chosen = a
            break
    ok = chosen is not None and all(abs(table[str(chosen)]["anti"][s] - base[s]) <= CTL_SLACK for s in SEEDS)
    write_record(OUT / "dose.json", {"intact": base, "ladder": table, "alpha": chosen, "control_ok": ok,
                                     "code": code_sha()}, require=("ladder",),
                 allow_constant={"intact": "an init may have no fall at all",
                                 "ladder": "shares may be 0 at small doses"})
    print("intact", [round(v, 3) for v in base.values()], "alpha", chosen, "control ok", ok)
    if not ok:
        raise x19t.Refused("no dose with a control: " + ("no alpha reaches the fall share" if chosen is None
                                                         else "the antisymmetric edit moves the fall share"))
    return 0


def chosen_alpha() -> float:
    r = json.loads((OUT / "dose.json").read_text())
    if r["code"] != code_sha() or not r["control_ok"]:
        raise x19t.Refused("dose.json is of another code, or has no control: run `dose`")
    return float(r["alpha"])


def train_one(job) -> str:
    import torch
    arm, seed, alpha = job
    kind, _, lr_factor = ARMS[arm]
    path = OUT / "runs" / f"{arm}_s{seed}.json"
    if path.exists():
        r = json.loads(path.read_text())
        if r["code"] == code_sha() and r["alpha"] == alpha:
            return f"{path.stem} (kept)"
    torch.set_num_threads(int(os.environ.get("X22C_THREADS", "3")))
    c = x19t.cfg("H8")
    model = start(kind, seed, alpha)
    model.train()
    src, batches = x19t.Source(c["data"], seed), held_batches()
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], betas=(c["beta1"], c["beta2"]), eps=1e-8,
                            weight_decay=c["wd"])
    points, inv = [], {}
    for step in range(STEPS + 1):
        if step % EVERY == 0:
            points.append({"step": step, "held_loss": x19t.held_out_loss(model, batches)})
        if step in CORE_MARKS:
            inv[str(step)] = invariants(model)
            points[-1]["falls"] = fall_share(model, batches)
            print(f"{path.stem} step {step}: held {points[-1]['held_loss']:.3f} falls {points[-1]['falls']:.3f}",
                  flush=True)
        if step == STEPS:
            break
        for g in opt.param_groups:
            g["lr"] = lr_factor * x19t.lr_at(c, step)
        x = torch.from_numpy(src())
        opt.zero_grad(set_to_none=True)
        loss = model(input_ids=x, labels=x).loss
        loss.backward()
        opt.step()
        if not math.isfinite(float(loss.item())):
            raise x19t.Refused(f"{path.stem}: loss {float(loss.item())} at step {step}")
    write_record(path, {"arm": arm, "seed": seed, "alpha": alpha, "code": code_sha(), "points": points, "inv": inv},
                 require=("points", "inv"), allow_constant={"points": "a fall share may stay 0"})
    return f"{path.stem} done"


def train(arms, workers: int) -> int:
    alpha = chosen_alpha()
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    jobs = [(a, s, alpha if ARMS[a][0] else None) for a in arms for s in ARMS[a][1]]
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for msg in pool.imap_unordered(train_one, jobs):
            print(msg, flush=True)
    return 0


def load(arm: str) -> list:
    recs = [json.loads((OUT / "runs" / f"{arm}_s{s}.json").read_text()) for s in ARMS[arm][1]]
    if any(r["code"] != code_sha() for r in recs):
        raise x19t.Refused(f"{arm}: a record is of another code")
    return recs


def steps_to(rec, level: float) -> int:
    """The first evaluated step at or under the level; one grid step past the end if never."""
    return next((p["step"] for p in rec["points"] if p["held_loss"] <= level), STEPS + EVERY)


def travelled(rec) -> dict:
    """{invariant: mean over layers of |end - start|}."""
    a, b = rec["inv"]["0"], rec["inv"][str(STEPS)]
    return {k: float(np.mean(np.abs(np.subtract(b[k], a[k])))) for k in a}


def measures(recs, scale: dict) -> dict:
    return {"T": [float(steps_to(r, LOSS_AT)) for r in recs],
            "D": [float(np.mean([v / scale[k] for k, v in travelled(r).items()])) for r in recs]}


def word(a, b, bar: float) -> str:
    """``a`` against ``b``, paired by seed."""
    diff = np.subtract(a, b)
    if (diff > bar).sum() >= 3:
        return "more"
    if (diff < -bar).sum() >= 3:
        return "less"
    if (np.abs(diff) <= bar).sum() >= 3:
        return "same"
    return "mixed"


def read(what: str) -> int:
    intact = load("intact")
    scale = {k: float(np.mean([travelled(r)[k] for r in intact])) for k in travelled(intact[0])}
    base = measures(intact, scale)
    bar = {k: max(float(np.ptp(v)), BAR_FLOOR[k]) for k, v in base.items()}
    pairs = {"gate": (("null", "intact"), ("halflr", "intact")), "arms": (("sym", "anti"),)}[what]
    res = {}
    for x, y in pairs:
        rx, ry = load(x), load(y)
        mx, my = measures(rx, scale), measures(ry, scale)
        loss0 = [r["points"][0]["held_loss"] - s["points"][0]["held_loss"] for r, s in zip(rx, ry)]
        res[f"{x}_vs_{y}"] = {
            "words": {k: word(mx[k], my[k], bar[k]) for k in mx}, x: mx, y: my,
            "loss0_gap": loss0, "confounded": bool(sum(abs(v) > LOSS0_SLACK for v in loss0) >= 2),
            "beside": {arm: {"T_at_beside": [steps_to(r, LOSS_BESIDE) for r in rs],
                             "mean_held": [float(np.mean([p["held_loss"] for p in r["points"]])) for r in rs],
                             "end_held": [r["points"][-1]["held_loss"] for r in rs],
                             "falls": [[p["falls"] for p in r["points"] if "falls" in p] for r in rs],
                             "travelled": [travelled(r) for r in rs],
                             "e2_end": [r["inv"][str(STEPS)]["ov_e2"] for r in rs]}
                       for arm, rs in ((x, rx), (y, ry))}}
        print(x, "against", y, res[f"{x}_vs_{y}"]["words"], "T", mx["T"], my["T"], "D",
              [round(v, 2) for v in mx["D"]], [round(v, 2) for v in my["D"]], "loss0 gap",
              [round(v, 3) for v in loss0])
    out = {"bar": bar, "scale": scale, "intact": base, "pairs": res, "code": code_sha()}
    if what == "gate":
        out["pass"] = (res["null_vs_intact"]["words"] == {"T": "same", "D": "same"}
                       and res["halflr_vs_intact"]["words"] == {"T": "more", "D": "less"})
        print("gate pass:", out["pass"])
    else:
        r = res["sym_vs_anti"]
        w = r["words"]
        out["verdict"] = ("confounded by the loss at step 0" if r["confounded"] else
                          "against H-T" if {w["T"], w["D"]} <= {"same", "less"} else
                          "for H-T" if w == {"T": "more", "D": "more"} else "split")
        print("verdict:", out["verdict"])
    write_record(OUT / f"reading_{what}.json", out, require=("pairs",),
                 allow_constant={"pairs": "steps to a level are grid values", "intact": "grid values"})
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dose", "train", "read"])
    ap.add_argument("what", nargs="?", choices=["gate", "arms"])
    ap.add_argument("--arms", default="")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "dose":
        return dose()
    if a.cmd == "train":
        return train([x for x in a.arms.split(",") if x], a.workers)
    return read(a.what)


if __name__ == "__main__":
    raise SystemExit(main())
