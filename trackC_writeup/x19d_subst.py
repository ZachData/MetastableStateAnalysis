"""
trackC_writeup/x19d_subst.py — X19d's substitute readouts (`design-X19d.md` "The substitute readouts, frozen"):
five numbers per state that say what a network trained without repulsive heads builds instead. CPU only; it reads
saved states and never touches a run.

    python -m trackC_writeup.x19d_subst gate          # released states, the planted null and effects
    python -m trackC_writeup.x19d_subst arm --arm A0  # every saved state of an arm on the grid; refuses without the gate
    python -m trackC_writeup.x19d_subst pilot         # the 70m pilot's states, description only
    python -m trackC_writeup.x19d_subst read [--without PiR]

Per state, on the V1 prompts (h_l block l's input, a_l and m_l its attention and MLP outputs, μ_i the mean of h_l
over positions 0…i): **attn** and **mlp**, the writes' regression coefficient on μ (**mlp** over blocks 1 up); **brk**, the summed relative
falls of E_1 over the blocks; **part**, the median centred cosine of identical-token pairs at the last state;
**rank**, the median over mid states of the effective rank.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE / "data" / "trackC" / "x19d" / "subst"
QS = ("attn", "mlp", "brk", "part", "rank")
ARMS = ("A0", "Pi", "PiR")
PILOT_ARMS = ("A0", "Pi", "Pen")
STEPS = (128, 512, 1000, 2000)
PILOT_STEPS = (128, 512, 1000)
PRIMARY = 2000
SEEDS = tuple(range(10))
RELEASED_STEPS = (1000, 2000)
PLANT_C = 0.1                                # placed: each MLP also writes −0.1 μ
RECON_TOL, NULL_TOL, KNOWN_TOL = 1e-5, 1e-6, 1e-5   # placed: float32 arithmetic (design G1–G3)
MAX_TOKENS = 512
TOKENIZER = ("EleutherAI/pythia-410m", "step143000")


class SubstRefused(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


CODE = code_sha()                            # once, at import


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------- pure

def context_mean(h: np.ndarray) -> np.ndarray:
    """μ_i = the mean of rows 0…i."""
    return np.cumsum(h, axis=0) / np.arange(1, len(h) + 1)[:, None]


def write_coeff(w: np.ndarray, h: np.ndarray) -> float:
    """The regression coefficient of a write on the context mean, over positions ≥ 1: w_i ≈ c μ_i."""
    mu = context_mean(np.asarray(h, np.float64))[1:]
    return float((np.asarray(w, np.float64)[1:] * mu).sum() / (mu ** 2).sum())


def break_depth(energies: Sequence[float]) -> float:
    """Σ over transitions of the relative fall of E_1 (rises count as 0)."""
    e = np.asarray(energies, np.float64)
    return float(np.maximum(0.0, (e[:-1] - e[1:]) / e[:-1]).sum())


def label(d: float, dr: Optional[float], bar: float) -> str:
    """The frozen two-sided reading of one q: D = Pi − A0, D_R = PiR − A0 (None: PiR lost)."""
    if abs(d) <= bar:
        return "no difference larger than the bar"
    if dr is None:
        return "differs; no sham"
    if abs(d - dr) <= bar:
        return "differs, not separated from the sham" if abs(dr) <= bar else "differs, as the rotated constraint does"
    if abs(d) > abs(dr) or d * dr < 0:
        return "differs, beyond the rotated constraint"
    return "differs, less than the rotated constraint"


def bar_of(seeds: Sequence[float], a0: float, released0: float) -> float:
    return max(max(seeds) - min(seeds), abs(a0 - released0))


def blind(plain: Mapping[str, float], planted: Sequence[Mapping[str, float]],
          seed_rows: Sequence[Mapping[str, float]]) -> List[str]:
    """G4: the q that no planted edit moves by more than the released seeds' range."""
    out = []
    for q in QS:
        rng = max(r[q] for r in seed_rows) - min(r[q] for r in seed_rows)
        if not any(abs(p[q] - plain[q]) > rng for p in planted):
            out.append(q)
    return out


# ---------------------------------------------------------------- the pass

def prompts() -> List[List[int]]:
    from transformers import AutoTokenizer
    from core.config import PROMPTS
    from trackA_force.a1a import V1
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    return [tok(PROMPTS[p], truncation=True, max_length=MAX_TOKENS)["input_ids"] for p in V1]


def inputs_sha(ids: Sequence[Sequence[int]]) -> str:
    return hashlib.sha256(json.dumps([list(map(int, x)) for x in ids]).encode()).hexdigest()[:12]


def _one(model, ids: Sequence[int], plant: Optional[str]) -> Dict:
    """One prompt: per-block coefficients, E_1 and effective rank per state, the last state, the worst reconstruction."""
    import torch
    from core.metrics import effective_rank
    from trackC_writeup import c2_aniso
    layers = model.gpt_neox.layers
    n_l = len(layers)
    hin, A, M, hooks = [None] * n_l, [None] * n_l, [None] * n_l, []
    for l, layer in enumerate(layers):
        def pre(mod, args, kwargs, l=l):
            hin[l] = (args[0] if args else kwargs["hidden_states"])[0]
        hooks.append(layer.register_forward_pre_hook(pre, with_kwargs=True))
        # the planted edits are registered before the recording hooks, so what is recorded is what was written
        if plant == "attn_off":
            hooks.append(layer.attention.register_forward_hook(
                lambda mod, i, o: (torch.zeros_like(o[0]),) + tuple(o[1:])))
        elif plant == "mlp_write":
            def add(mod, i, o, l=l):
                mu = torch.from_numpy(context_mean(hin[l].double().numpy())).to(o.dtype)
                return o - PLANT_C * mu[None]
            hooks.append(layer.mlp.register_forward_hook(add))
        elif plant is not None:
            raise SubstRefused(f"planted edit {plant!r}")

        def ha(mod, i, o, l=l):
            A[l] = (o[0] if isinstance(o, tuple) else o)[0]

        def hm(mod, i, o, l=l):
            M[l] = o[0]
        hooks += [layer.attention.register_forward_hook(ha), layer.mlp.register_forward_hook(hm)]
    try:
        with torch.no_grad():
            x = torch.tensor([list(ids)])
            out = model(input_ids=x, output_hidden_states=True, use_cache=False)
            last = out.hidden_states[-1][0]
            sums = [hin[l] + A[l] + M[l] for l in range(n_l)]
            targets = hin[1:] + [last]
            sums[-1] = model.gpt_neox.final_layer_norm(sums[-1])
            recon = max(float((s - t).abs().max() / t.abs().max()) for s, t in zip(sums, targets))
    finally:
        for h in hooks:
            h.remove()
    states = [h.double().numpy() for h in hin] + [last.double().numpy()]
    unit = [c2_aniso.unit(h) for h in states]
    return {"attn": [write_coeff(A[l].numpy(), states[l]) for l in range(n_l)],
            "mlp": [write_coeff(M[l].numpy(), states[l]) for l in range(n_l)],
            "energy": [c2_aniso.energy(u) for u in unit[:n_l]],
            "er": [effective_rank(h, mode="normed") for h in states],
            "last_centred": c2_aniso.centred(unit[-1]), "recon": recon}


def measure(model, ids: Sequence[Sequence[int]], plant: Optional[str] = None) -> Dict:
    """One state's row: the five q, and what they were pooled from."""
    from trackC_writeup.c5_m1u import same_pairs
    per = [_one(model, x, plant) for x in ids]
    cos = []
    for x, p in zip(ids, per):
        i, j, _ = same_pairs(x)
        cos += (p["last_centred"][i] * p["last_centred"][j]).sum(1).tolist()
    if not cos:
        raise SubstRefused("no identical-token pairs in these prompts")
    attn, mlp = np.asarray([p["attn"] for p in per]), np.asarray([p["mlp"] for p in per])
    er = np.asarray([p["er"] for p in per]).mean(0)
    brk = [break_depth(p["energy"]) for p in per]
    # block 0's MLP sees the token's embedding alone (parallel residual), so it cannot write against a context
    q = {"attn": float(np.median(attn.mean(1))), "mlp": float(np.median(mlp[:, 1:].mean(1))), "brk": float(np.median(brk)),
         "part": float(np.median(cos)), "rank": float(np.median(er[1:-1]))}
    if not np.all(np.isfinite(list(q.values()))):
        raise SubstRefused(f"not finite: {q}")
    return {"q": q, "attn_by_block": np.median(attn, 0).tolist(), "mlp_by_block": np.median(mlp, 0).tolist(),
            "block0_mlp": mlp[:, 0].tolist(), "mlp_all_blocks": float(np.median(mlp.mean(1))), "er_by_state": er.tolist(), "pairs": len(cos),
            "part_worst": float(np.min(cos)), "recon": max(p["recon"] for p in per)}


def skew_share(model) -> float:
    import torch
    from trackC_writeup.x19d_beside import core_shares
    from trackC_writeup.x19d_train import cores
    with torch.no_grad():
        return float(np.median([core_shares(c)["skew"] for layer in model.gpt_neox.layers
                                for c in cores(layer)[2].numpy()]))


# ---------------------------------------------------------------- loading

def released(seed: int, step: int):
    """A released 160m state, eager on the CPU, by `x19d160.build` (its config check)."""
    from trackC_writeup import x19d160 as xd
    name = xd.NAME if seed == 0 else f"{xd.NAME}-seed{seed}"
    return xd.build("cpu", name, step, xd.HUB_HDD if seed == 0 else xd.HUB_STORE, "eager").eval()


def saved(path: Path):
    """An arm's saved state, loaded as `x19d160.held_of` loads it."""
    import torch
    from transformers import GPTNeoXForCausalLM
    from core.models import from_pretrained_eager
    return from_pretrained_eager(GPTNeoXForCausalLM, str(path), torch_dtype=torch.float32).eval()


def _setup() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""          # the card belongs to the training chain
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    torch.set_num_threads(8)


def _open(path: Path, ids_sha: str) -> Dict:
    rec = json.loads(path.read_text()) if path.exists() else {"code": CODE, "inputs": ids_sha, "states": {}}
    if rec["code"] != CODE or rec["inputs"] != ids_sha:
        raise SubstRefused(f"{path} was made by other code or inputs ({rec['code']}, {rec['inputs']}); move it aside")
    rec.pop("_populated", None)
    return rec


def _write(path: Path, rec: Dict) -> None:
    from core.records import write_record
    write_record(path, rec, require=["states"])


def _line(name: str, row: Mapping, t0: float) -> None:
    q = row["q"]
    print(f"{name:20s} attn {q['attn']:+.4f}  mlp {q['mlp']:+.4f}  brk {q['brk']:.4f}  part {q['part']:+.4f}  "
          f"rank {q['rank']:.2f}  recon {row['recon']:.1e}  [{time.time() - t0:.0f}s]", flush=True)


def _do(path: Path, rec: Dict, key: str, load, ids, plant: Optional[str] = None, extra: Optional[Mapping] = None) -> Dict:
    if key not in rec["states"]:
        t0 = time.time()
        m = load()
        rec["states"][key] = {**measure(m, ids, plant), "skew": skew_share(m), **(extra or {})}
        del m
        _write(path, rec)
        _line(key, rec["states"][key], t0)
    return rec["states"][key]


# ---------------------------------------------------------------- the parts

def gate(a) -> int:
    _setup()
    from trackC_writeup import c4_train as ct
    from trackC_writeup import x19d160 as xd
    from trackC_writeup import x19d_train as x19d
    ids = prompts()
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "released.json"
    rec = _open(path, inputs_sha(ids))
    for step in RELEASED_STEPS[::-1]:
        for k in SEEDS:
            _do(path, rec, f"seed{k}.{step}", lambda k=k, step=step: released(k, step), ids)

    def static(arm: str):
        m = released(0, PRIMARY)
        x19d.project(m) if arm == "Pi" else xd.project_rotated(m, xd.rotations(m))
        return m
    for arm in ("Pi", "PiR"):
        _do(path, rec, f"static_{arm}.{PRIMARY}", lambda arm=arm: static(arm), ids)
    null_dir = ct.ckpt_dir(xd.ROOT, "null", PRIMARY)          # `x19d160 controls`: released seed 0 saved as an arm's
    _do(path, rec, "null", lambda: saved(null_dir), ids,
        extra={"ckpt_sha": file_sha(null_dir / "model.safetensors")})
    for plant in ("attn_off", "mlp_write"):
        _do(path, rec, plant, lambda: released(0, PRIMARY), ids, plant=plant)

    st = rec["states"]
    plain = st[f"seed0.{PRIMARY}"]
    seeds = [st[f"seed{k}.{PRIMARY}"]["q"] for k in SEEDS]
    g1 = max(r["recon"] for r in st.values())
    g2 = max(abs(st["null"]["q"][q] - plain["q"][q]) for q in QS)
    off, w = st["attn_off"], st["mlp_write"]
    g3a = {"attn": abs(off["q"]["attn"]), "part": abs(off["q"]["part"] - 1), "part_worst": abs(off["part_worst"] - 1)}
    g3b = float(np.max(np.abs(np.asarray(w["block0_mlp"]) - np.asarray(plain["block0_mlp"]) + PLANT_C)))
    out = {"code": CODE, "inputs": rec["inputs"], "g1_recon": g1, "g2_null": g2, "g3a": g3a, "g3b_block0": g3b,
           "seed_range": {q: max(s[q] for s in seeds) - min(s[q] for s in seeds) for q in QS},
           "planted_moves": {p: {q: st[p]["q"][q] - plain["q"][q] for q in QS} for p in ("attn_off", "mlp_write")},
           "static": {arm: {q: st[f"static_{arm}.{PRIMARY}"]["q"][q] - plain["q"][q] for q in QS}
                      for arm in ("Pi", "PiR")},
           "blind": blind(plain["q"], [off["q"], w["q"]], seeds)}
    out["pass"] = bool(g1 <= RECON_TOL and g2 <= NULL_TOL and max(g3a.values()) <= KNOWN_TOL and g3b <= KNOWN_TOL)
    _gate_write(out)
    print(json.dumps(out, indent=1), flush=True)
    return 0 if out["pass"] else 1


def _gate_write(out: Dict) -> None:
    from core.records import write_record
    write_record(ROOT / "gate.json", out, require=["seed_range"],
                 allow_constant={})


def require_gate() -> Dict:
    p = ROOT / "gate.json"
    if not p.exists():
        raise SubstRefused("no gate.json: run `gate` first")
    g = json.loads(p.read_text())
    if not g["pass"] or g["code"] != CODE:
        raise SubstRefused(f"gate: pass {g['pass']}, code {g['code']} (now {CODE})")
    return g


def arm(a) -> int:
    _setup()
    require_gate()
    from trackC_writeup import c4_train as ct
    from trackC_writeup import x19d160 as xd
    ids = prompts()
    path = ROOT / f"{a.arm}.json"
    rec = _open(path, inputs_sha(ids))
    for step in STEPS:
        ck = ct.ckpt_dir(xd.ROOT, a.arm, step)
        if not (ck / "model.safetensors").exists():
            continue
        sha = file_sha(ck / "model.safetensors")
        if str(step) in rec["states"] and rec["states"][str(step)]["ckpt_sha"] != sha:
            raise SubstRefused(f"{a.arm} step {step}: the checkpoint changed since it was read")
        _do(path, rec, str(step), lambda ck=ck: saved(ck), ids, extra={"ckpt_sha": sha})
    return 0


def pilot(a) -> int:
    _setup()
    from trackC_writeup.x19d_beside import ARMS as DIRS
    ids = prompts()
    for name in PILOT_ARMS:
        path = ROOT / "pilot" / f"{name}.json"
        rec = _open(path, inputs_sha(ids))
        for step in PILOT_STEPS:
            ck = DIRS[name] / "ckpt" / f"step{step}"
            if (ck / "model.safetensors").exists():
                _do(path, rec, str(step), lambda ck=ck: saved(ck), ids,
                    extra={"ckpt_sha": file_sha(ck / "model.safetensors")})
    return 0


def reading(released_states: Mapping, arms: Mapping[str, Optional[Mapping]], blind_q: Sequence[str]) -> Dict:
    """The frozen rule over the five q at the primary step. ``arms[x]`` is that arm's row at 2000, or None (lost)."""
    a0, pi, pir = arms["A0"], arms["Pi"], arms.get("PiR")
    if a0 is None or pi is None:
        return {"label": "nothing is read: A0 or Pi lost"}
    out = {}
    for q in QS:
        seeds = [released_states[f"seed{k}.{PRIMARY}"]["q"][q] for k in SEEDS]
        rel0 = released_states[f"seed0.{PRIMARY}"]["q"][q]
        bar = bar_of(seeds, a0["q"][q], rel0)
        d = pi["q"][q] - a0["q"][q]
        dr = None if pir is None else pir["q"][q] - a0["q"][q]
        static = {x: released_states[f"static_{x}.{PRIMARY}"]["q"][q] - rel0 for x in ("Pi", "PiR")}
        out[q] = {"a0": a0["q"][q], "d_pi": d, "d_pir": dr, "bar": bar, "seed_range": max(seeds) - min(seeds),
                  "gap": abs(a0["q"][q] - rel0), "static_pi": static["Pi"], "static_pir": static["PiR"],
                  "static_over_bar": abs(static["Pi"]) / bar,
                  "label": "not read (bar blind)" if q in blind_q else label(d, dr, bar)}
    return out


def read(a) -> int:
    g = require_gate()
    from trackC_writeup import x19d160 as xd
    ids_sha = g["inputs"]
    lost = xd.lost_arms(a.without or ())
    rel = _open(ROOT / "released.json", ids_sha)["states"]
    rows = {}
    for name in ARMS:
        if name in lost:
            rows[name] = None
            continue
        st = _open(ROOT / f"{name}.json", ids_sha)["states"]
        if str(PRIMARY) not in st:
            raise SubstRefused(f"{name} has no row at {PRIMARY}: run `arm --arm {name}` (or --without {name})")
        rows[name] = st[str(PRIMARY)]
    run = json.loads((xd.ROOT / "reading.json").read_text())      # H4 and R0 are the training read's
    out = {"code": CODE, "lost": lost, "blind": g["blind"], "h4_pass": run["h4"]["pass"],
           "sham_keeps_the_sign": run["r0"]["sham_keeps_the_sign"],
           "q": reading(rel, rows, g["blind"])}
    if not out["h4_pass"]:
        out["note"] = "description only: A0 is not the released run (x19d160's H4)"
    from core.records import write_record
    write_record(ROOT / "reading.json", out, require=["q"])
    print(json.dumps(out, indent=1), flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="x19d_subst")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("gate")
    sub.add_parser("pilot")
    sub.add_parser("arm").add_argument("--arm", required=True, choices=ARMS)
    sub.add_parser("read").add_argument("--without", action="append", choices=("Pi", "PiR"))
    a = p.parse_args(argv)
    return {"gate": gate, "arm": arm, "pilot": pilot, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
