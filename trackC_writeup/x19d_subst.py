"""
trackC_writeup/x19d_subst.py — X19d's substitute readouts (`design-X19d.md` "The substitute readouts, frozen"):
five numbers per state that say what a network trained without repulsive heads builds instead. CPU only; it reads
saved states and never touches a run.

    python -m trackC_writeup.x19d_subst gate          # released states, the planted null and effects
    python -m trackC_writeup.x19d_subst arm --arm A0  # every saved state of an arm on the grid; refuses without the gate
    python -m trackC_writeup.x19d_subst pilot         # the 70m pilot's states, description only
    python -m trackC_writeup.x19d_subst read [--without PiR]

Per state, on the V1 prompts (h_l block l's input, a_l and m_l its attention and MLP outputs, μ_i the mean of h_l
over positions 0…i): **attn** and **mlp**, the writes' regression coefficient on μ, averaged over blocks 1 up; **brk**, the summed relative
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
#: files whose code computes a number here; a record made under other versions is refused
DEPENDS = ("core/metrics.py", "core/models.py", "trackC_writeup/c2_aniso.py", "trackC_writeup/c5_m1u.py",
           "trackC_writeup/x19d160.py", "trackC_writeup/x19d_train.py", "trackC_writeup/x19d_beside.py")
DEPS = {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest()[:12] for f in DEPENDS}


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


def blind(moves: Mapping[str, Mapping[str, float]], bars: Mapping[str, float]) -> List[str]:
    """G4: the q that no planted edit (``moves[edit][q]``, planted minus plain) moves by more than its bar."""
    return [q for q in QS if not any(abs(m[q]) > bars[q] for m in moves.values())]


def beyond_edit(d: float, static: float, bar: float) -> str:
    """For a q the static edit alone moves past the seeds' range: what training did with that direct effect. The two
    windows overlap when |static| < 2 bar, and a D inside both says neither."""
    kept, restored = abs(d - static) <= bar, abs(d) <= bar
    if kept and restored:
        return "not separable: within the bar of the edit alone and of the control"
    if kept:
        return "as the edit alone: training kept the direct effect"
    if restored:
        return "restored: the edit alone moves it and the trained arm does not"
    return "beyond the edit alone"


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
    # both writes over blocks 1 up: block 0's MLP sees the token's embedding alone (parallel residual), and block 0
    # alone sets the released seeds' spread of either write; it is printed beside
    q = {"attn": float(np.median(attn[:, 1:].mean(1))), "mlp": float(np.median(mlp[:, 1:].mean(1))), "brk": float(np.median(brk)),
         "part": float(np.median(cos)), "rank": float(np.median(er[1:-1]))}
    if not np.all(np.isfinite(list(q.values()))):
        raise SubstRefused(f"not finite: {q}")
    return {"q": q, "attn_by_block": np.median(attn, 0).tolist(), "mlp_by_block": np.median(mlp, 0).tolist(),
            "block0_mlp": mlp[:, 0].tolist(), "mlp_all_blocks": float(np.median(mlp.mean(1))),
            "attn_block0": float(np.median(attn[:, 0])), "mlp_block0": float(np.median(mlp[:, 0])),
            "attn_all_blocks": float(np.median(attn.mean(1))), "er_by_state": er.tolist(), "pairs": len(cos),
            "part_worst": float(np.min(cos)), "recon": max(p["recon"] for p in per)}


def skew_share(model) -> float:
    import torch
    from trackC_writeup.x19d_beside import core_shares
    from trackC_writeup.x19d_train import cores
    with torch.no_grad():
        return float(np.median([core_shares(c)["skew"] for layer in model.gpt_neox.layers
                                for c in cores(layer)[2].numpy()]))


# ---------------------------------------------------------------- loading

def released_sha(seed: int, step: int) -> str:
    """The sha256 of the released state's weight file."""
    from trackC_writeup import x19d160 as xd
    hub = xd.HUB_HDD if seed == 0 else xd.HUB_STORE
    repo = hub / f"models--EleutherAI--pythia-160m{'' if seed == 0 else f'-seed{seed}'}"
    snap = repo / "snapshots" / (repo / "refs" / f"step{step}").read_text().strip()
    files = sorted(snap.glob("*.safetensors")) or sorted(snap.glob("pytorch_model*.bin"))
    if not files:
        raise SubstRefused(f"{snap}: no weight file")
    return ",".join(file_sha(f) for f in files)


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
    rec = json.loads(path.read_text()) if path.exists() else {"code": CODE, "deps": DEPS, "inputs": ids_sha, "states": {}}
    if rec["code"] != CODE or rec["deps"] != DEPS or rec["inputs"] != ids_sha:
        raise SubstRefused(f"{path} was made by other code or inputs ({rec['code']}, {rec.get('deps')}, "
                           f"{rec['inputs']}); move it aside")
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
    have = rec["states"].get(key)
    if have is not None and extra and "ckpt_sha" in extra and have.get("ckpt_sha") != extra["ckpt_sha"]:
        raise SubstRefused(f"{path} {key}: the weights changed since it was read ({have.get('ckpt_sha')} on record)")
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
            _do(path, rec, f"seed{k}.{step}", lambda k=k, step=step: released(k, step), ids,
                extra={"ckpt_sha": released_sha(k, step)})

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
    g3c = float(np.max(np.asarray(w["mlp_by_block"][1:]) - np.asarray(plain["mlp_by_block"][1:])))   # all must fall
    rng = {q: max(s[q] for s in seeds) - min(s[q] for s in seeds) for q in QS}
    moves = {p: {q: st[p]["q"][q] - plain["q"][q] for q in QS} for p in ("attn_off", "mlp_write")}
    static = {arm: {q: st[f"static_{arm}.{PRIMARY}"]["q"][q] - plain["q"][q] for q in QS} for arm in ("Pi", "PiR")}
    out = {"code": CODE, "deps": DEPS, "inputs": rec["inputs"], "g1_recon": g1, "g2_null": g2, "g3a": g3a,
           "g3b_block0": g3b, "g3c_largest_rise_blocks_1up": g3c, "seed_range": rng, "planted_moves": moves,
           "static": static, "edit_moves": [q for q in QS if abs(static["Pi"][q]) > rng[q]],
           "planted_over_range": {q: max(abs(m[q]) for m in moves.values()) / rng[q] for q in QS},
           "blind": blind(moves, rng)}
    out["pass"] = bool(g1 <= RECON_TOL and g2 <= NULL_TOL and max(g3a.values()) <= KNOWN_TOL and g3b <= KNOWN_TOL
                       and g3c < 0)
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
    if not g["pass"] or g["code"] != CODE or g["deps"] != DEPS:
        raise SubstRefused(f"gate: pass {g['pass']}, code {g['code']} / {g.get('deps')} (now {CODE} / {DEPS})")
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


def reading(released_states: Mapping, arms: Mapping[str, Optional[Mapping]], gate_out: Mapping,
            h4_pass: bool = True, sham_keeps_the_sign: Optional[bool] = True) -> Dict:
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
        seen = any(abs(m[q]) > bar for m in gate_out["planted_moves"].values())     # G4, against the bar used
        word = label(d, dr, bar) if seen else "not read (bar blind)"
        if sham_keeps_the_sign is False and ("sham" in word or "rotated" in word):
            word += " (the sham removed the sign too: R0)"
        if not h4_pass:
            word = "description only: A0 is not the released run (H4)"
        out[q] = {"a0": a0["q"][q], "d_pi": d, "d_pir": "no sham" if dr is None else dr, "bar": bar,
                  "seed_range": max(seeds) - min(seeds), "gap": abs(a0["q"][q] - rel0), "static_pi": static["Pi"],
                  "static_pir": static["PiR"], "static_over_bar": abs(static["Pi"]) / bar,
                  "static_pir_over_bar": abs(static["PiR"]) / bar, "label": word}
        if q in gate_out["edit_moves"] and h4_pass and seen:  # never the substitute; a bar-blind q gets no label (G4)
            out[q]["edit_alone_moves_it"] = beyond_edit(d, static["Pi"], bar)
    return out


def beside(rows: Mapping[str, Mapping], released_states: Mapping) -> Dict:
    """§ "Printed beside, not counted": every q at every step the arm has, both writes per block, the skew share."""
    keys = ("q", "attn_by_block", "mlp_by_block", "attn_block0", "mlp_block0", "attn_all_blocks", "mlp_all_blocks",
            "skew")
    take = lambda r: {k: r[k] for k in keys if k in r}                                          # noqa: E731
    return {"arms": {name: {step: take(r) for step, r in st.items()} for name, st in rows.items()},
            "released_seed0": {str(step): take(released_states[f"seed0.{step}"]) for step in RELEASED_STEPS
                               if f"seed0.{step}" in released_states},
            "static": {x: take(released_states[f"static_{x}.{PRIMARY}"]) for x in ("Pi", "PiR")}}


def read(a) -> int:
    g = require_gate()
    from trackC_writeup import x19d160 as xd
    ids_sha = g["inputs"]
    lost = xd.lost_arms(a.without or ())
    rel = _open(ROOT / "released.json", ids_sha)["states"]
    rows, every = {}, {}
    for name in ARMS:
        path = ROOT / f"{name}.json"
        if path.exists():
            every[name] = _open(path, ids_sha)["states"]       # a lost arm's earlier states are still printed
        if name in lost or "A0" in lost:        # without the control nothing is read, so no arm's row is asked for
            rows[name] = None
            continue
        st = _open(path, ids_sha)["states"]
        if str(PRIMARY) not in st:
            raise SubstRefused(f"{name} has no row at {PRIMARY}: run `arm --arm {name}` (or --without {name})")
        rows[name] = st[str(PRIMARY)]
    h4, sham = None, None
    if "A0" not in lost:                        # with A0 lost the training read refuses, and writes no reading
        run = json.loads((xd.ROOT / "reading.json").read_text())      # H4 and R0 are the training read's
        h4, sham = run["h4"]["pass"], run["r0"]["sham_keeps_the_sign"]
    out = {"code": CODE, "lost": lost, "h4_pass": h4, "sham_keeps_the_sign": sham,
           "q": reading(rel, rows, g, h4, sham),
           "released_at_primary": [rel[f"seed{k}.{PRIMARY}"]["q"] for k in SEEDS], "beside": beside(every, rel)}
    from core.records import write_record
    # the required field is numbers whichever arm was lost; "q" holds only words when A0 or Pi is gone
    write_record(ROOT / "reading.json", out, require=["released_at_primary"])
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
