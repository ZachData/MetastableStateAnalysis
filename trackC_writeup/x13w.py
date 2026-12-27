"""trackC_writeup/x13w.py — X13 (g): what writes B_P's shared vector, and does the break need it (``design-X13w.md``).
CPU forward passes; tier 1, description.

    python -m trackC_writeup.x13w check   # known answer, decomposition, planted effect; refuses
    python -m trackC_writeup.x13w run     # attribution and knock-out, one record, resumes per cell
    python -m trackC_writeup.x13w read    # -> reading.json

A knock-out on a forward pass at a saved state: it says what the break at that state needs, not what drives training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

OUT = HERE / "data" / "trackC" / "x13w"
C4PDF = HERE / "data" / "trackC" / "c4pdf"
KNOWN = {"BP": C4PDF / "2026-11-23-u2", "BK": C4PDF / "2026-11-24-u3b"}
ATTR = tuple(("BP", s) for s in (256, 257, 258, 260, 264, 272, 280, 288)) + \
    tuple(("BK", s) for s in (264, 272, 280, 288)) + (("BO", 264),)
KNOCK_STEPS = (264, 272, 280, 288)                # the break is at 280 and 288 (amendment); 264 and 272 are before it
KNOCK = tuple((a, s) for s in KNOCK_STEPS for a in ("BP", "BK"))
BLOCKS = (3, 4, 5)
LEAD_BLOCK, LEAD = 3, ("BP", 264)
SHARE = 0.8
TAUS = ("9.61e-05", "1e-04", "3e-04")
KNOWN_RTOL, SUM_RTOL, PLANT_RTOL, PLANT_NORM = 2e-3, 1e-4, 1e-3, 100.0
PLANT_AT = ("a", 1)


class X13wError(RuntimeError):
    pass


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


#: files whose code computes a number here; a cell made under other versions is refused
DEPENDS = ("core/models.py", "core/metrics.py", "trackC_writeup/c2_aniso.py", "trackC_writeup/c2_dose.py",
           "trackC_writeup/c4_close.py", "trackC_writeup/c4_read.py", "trackC_writeup/c4pdf_rules.py",
           "trackC_writeup/c8pm.py", "trackC_writeup/x13f.py", "trackC_writeup/x13fn.py")


def deps() -> Dict[str, str]:
    return {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest()[:12] for f in DEPENDS}


# ---------------------------------------------------------------- pure

def shares(means: Dict[str, np.ndarray], block: int) -> Dict[str, float]:
    """c_k = ⟨mean of component k, μ⟩ / ‖μ‖² for the components of x_block; μ is their sum."""
    keys = components(block)
    mu = np.sum([means[k] for k in keys], axis=0)
    n2 = float(mu @ mu)
    if not n2 > 0:
        raise X13wError(f"block {block}: the mean input is zero")
    return {k: float(means[k] @ mu) / n2 for k in keys}


def components(block: int) -> List[str]:
    return ["e"] + [f"{w}{j}" for j in range(block) for w in ("a", "m")]


def writers(c: Dict[str, float], share: float = SHARE) -> List[str]:
    """The fewest components, taken in order of share, whose shares reach ``share``."""
    out, total = [], 0.0
    for k in sorted(c, key=lambda k: -c[k]):
        out.append(k)
        total += c[k]
        if total >= share:
            return out
    raise X13wError(f"the shares sum to {total:.3f} < {share}")


def label(base: Sequence[int], cut: Sequence[int], control_base: Sequence[int], control_cut: Sequence[int]) -> str:
    """One τ and state: the majority-violated transitions outside {T1, T2} (B_P, B_P ablated, B_K, B_K ablated)."""
    if set(control_cut) - set(control_base):
        return "uninterpretable: centring alone makes a break"
    if not base:
        return "no break to read"
    if not cut and not control_cut:
        return "the break needs it"
    if set(base) <= set(cut):
        return "the break stays"
    return "partly"


def counts_of(e1c: Dict[str, Sequence[float]], tau: str) -> List[int]:
    """The prompts violating at each transition: rule T calls a transition broken at 4 of the 7."""
    from trackA_force.a1a import V1
    from trackC_writeup import c4_close as cc
    return cc.per_transition({(0, p): {"e1c": e1c[p]} for p in V1}, tau, [0])[0].tolist()


def outside_of(e1c: Dict[str, Sequence[float]], tau: str) -> Tuple[int, ...]:
    """Rule T's per-state quantity from the 7 prompts' centred-energy series."""
    from trackA_force.a1a import V1
    from trackC_writeup import c4_close as cc
    from trackC_writeup import c4pdf_rules as rl
    recs = {(0, p): {"e1c": e1c[p]} for p in V1}
    return rl.outside(cc.per_transition(recs, tau, [0])[0])


# ---------------------------------------------------------------- the passes

def rows() -> np.ndarray:
    from trackC_writeup.x13fn import rows as held
    return held()


def load(arm: str, step: int):
    from trackC_writeup.c4_read import load_local
    from trackC_writeup.x13f import states
    return load_local(states(arm)[step], "cpu")


def modules(model, key: str):
    """The module whose output is component ``key`` (e, a<j>, m<j>)."""
    g = model.gpt_neox
    if key == "e":
        return g.embed_in
    block = g.layers[int(key[1:])]
    return block.attention if key[0] == "a" else block.mlp


def _first(out):
    return out[0] if isinstance(out, tuple) else out


def _with_first(out, new):
    return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new


class Edits:
    """Hooks that change component outputs at source, on positions ≥ 1 only: ``add`` adds a constant vector,
    ``centre`` removes each sequence's mean over those positions. Registered ``add`` first, so centring a planted
    component removes the plant. Readers registered inside the ``with`` see the edited outputs."""

    def __init__(self, model, centre: Sequence[str] = (), add: Optional[Dict] = None):
        def hook(edit):
            def f(m, i, o):
                x = _first(o)
                y = x.clone()
                y[:, 1:] = edit(x[:, 1:])
                return _with_first(o, y)
            return f

        self.hooks = [modules(model, k).register_forward_hook(hook(lambda x, v=v: x + v))
                      for k, v in (add or {}).items()]
        self.hooks += [modules(model, k).register_forward_hook(hook(lambda x: x - x.mean(1, keepdim=True)))
                       for k in centre]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for h in self.hooks:
            h.remove()


def rows_sha(x: np.ndarray) -> str:
    return hashlib.sha256(x.tobytes()).hexdigest()[:12]


def input_error(got: Dict[int, list], want: Dict[int, list]) -> float:
    """The worst block's ‖got − want‖ / ‖want‖ over every position's MLP input (not a summary of it)."""
    import torch
    return max(float((torch.cat(got[l]) - torch.cat(want[l])).norm() / torch.cat(want[l]).norm()) for l in want)


def pass_rows(model, x: np.ndarray, centre: Sequence[str] = (), add=None, batch: int = 4, keep: bool = False) -> Dict:
    """On the held rows: each component's sum over positions ≥ 1, each block's MLP-LayerNorm input mean and its
    variance across positions after LayerNorm, the decomposition's worst relative error, and the next-token loss."""
    import torch
    n_layers = model.config.num_hidden_layers
    keys = components(n_layers - 1)
    got: Dict[str, "torch.Tensor"] = {}
    with Edits(model, centre, add):
        hooks = [modules(model, k).register_forward_hook(
            lambda m, i, o, k=k: got.__setitem__(k, _first(o).detach())) for k in keys]
        for l in BLOCKS:
            def norm_io(m, i, o, l=l):              # returns None: a hook's return value would replace the output
                got[f"pre{l}"], got[f"in{l}"] = i[0].detach(), o.detach()
            hooks.append(model.gpt_neox.layers[l].post_attention_layernorm.register_forward_hook(norm_io))
        sums: Dict[str, np.ndarray] = {}
        acc = {l: {"s": 0.0, "ss": 0.0, "pre": 0.0} for l in BLOCKS}
        worst, loss, n_loss, n_pos = 0.0, 0.0, 0, 0
        inputs: Dict[int, list] = {l: [] for l in BLOCKS}
        with torch.no_grad():
            for i in range(0, len(x), batch):
                ids = torch.from_numpy(x[i:i + batch])
                logits = model(input_ids=ids, use_cache=False).logits
                lp = torch.log_softmax(logits[:, :-1].double(), -1)
                loss += float(-lp.gather(-1, ids[:, 1:, None]).sum())
                n_loss += ids[:, 1:].numel()
                for k in keys:
                    v = got[k][:, 1:].double().sum((0, 1)).numpy()
                    sums[k] = sums.get(k, 0) + v
                n_pos += got[keys[0]][:, 1:].shape[0] * got[keys[0]][:, 1:].shape[1]
                for l in BLOCKS:
                    total = sum(got[k][:, 1:].double() for k in components(l))
                    pre = got[f"pre{l}"][:, 1:].double()
                    worst = max(worst, float((total - pre).norm() / pre.norm()))
                    z = got[f"in{l}"][:, 1:].double().reshape(-1, pre.shape[-1])
                    if keep:
                        inputs[l].append(z.float())
                    acc[l]["s"] = acc[l]["s"] + z.sum(0)
                    acc[l]["ss"] += float((z ** 2).sum())
    for h in hooks:
        h.remove()
    var = {str(l): acc[l]["ss"] / n_pos - float(((acc[l]["s"] / n_pos) ** 2).sum()) for l in BLOCKS}
    return {"means": {k: (v / n_pos) for k, v in sums.items()}, "in_var": var, "sum_err": worst,
            "loss": loss / n_loss, **({"inputs": inputs} if keep else {})}


def prompt_texts() -> Dict[str, str]:
    from core.config import PROMPTS
    from trackA_force.a1a import V1
    return {p: PROMPTS[p] for p in V1}


def tokenizer():
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoTokenizer
    from trackC_writeup.c4_read import TOKENIZER
    return AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])


def pass_prompts(model, tok, centre: Sequence[str] = ()) -> Dict[str, Dict]:
    """The 7 prompts' centred energy per state (``c2_dose.record``'s ``e1c``), with the writers centred."""
    from trackC_writeup import c2_dose as cd
    from trackC_writeup.c8pm import states_text
    n_states = model.config.num_hidden_layers + 1
    out = {}
    with Edits(model, centre):
        for p, text in prompt_texts().items():
            hs, ids = states_text(model, tok, text, "cpu")
            r = cd.record(hs, ids, p, n_states)
            out[p] = {"e1c": r["e1c"], "ids_sha": r["ids_sha"], "n": r["n"]}
    return out


def known_answer(tok) -> Dict:
    """Unablated B_P and B_K against C4pdf's GPU records of the same states."""
    from trackC_writeup.c4_read import rec_path
    out = {}
    for arm, step in KNOCK:
        model = load(arm, step)
        got = pass_prompts(model, tok)
        worst = 0.0
        for p, r in got.items():
            theirs = json.loads(rec_path(KNOWN[arm], arm, step, p).read_text())
            if theirs["ids_sha"] != r["ids_sha"]:
                raise X13wError(f"{arm} {step} {p}: other token ids")
            a, b = np.asarray(r["e1c"]), np.asarray(theirs["e1c"])
            worst = max(worst, float(np.max(np.abs(a - b) / np.abs(b))))
        out[f"{arm}.{step}"] = worst
    return out


def plant_check(x: np.ndarray) -> Dict:
    """A constant vector of norm PLANT_NORM added to block 1's attention output on B_K 264: the writers' rule must
    name it, and knocking it out must return the unplanted MLP inputs."""
    import torch
    model = load("BK", 264)
    key = f"{PLANT_AT[0]}{PLANT_AT[1]}"
    d = model.config.hidden_size
    v = torch.from_numpy(np.random.default_rng(0).standard_normal(d)).float()
    v = v / v.norm() * PLANT_NORM
    base = pass_rows(model, x)
    planted = pass_rows(model, x, add={key: v})
    named = writers(shares(planted["means"], LEAD_BLOCK))
    cut = pass_rows(model, x, centre=[key], add={key: v}, keep=True)
    plain_cut = pass_rows(model, x, centre=[key], keep=True)           # the same centring, without the plant
    back = input_error(cut["inputs"], plain_cut["inputs"])
    return {"named": named, "key": key, "share": shares(planted["means"], LEAD_BLOCK)[key],
            "restored_err": back, "var_planted": planted["in_var"], "var_plain": base["in_var"]}


def check(out: Path) -> Dict:
    from core.records import write_record
    x = rows()
    tok = tokenizer()
    known = known_answer(tok)
    model = load(*LEAD)
    sum_err = pass_rows(model, x[:8])["sum_err"]
    plant = plant_check(x[:16])
    res = {"code": code_sha(), "deps": deps(), "inputs": rows_sha(x), "known": known, "sum_err": sum_err,
           "plant": plant}
    res["pass"] = bool(max(known.values()) <= KNOWN_RTOL and sum_err <= SUM_RTOL
                       and plant["named"] == [plant["key"]] and plant["restored_err"] <= PLANT_RTOL)
    write_record(out / "check.json", res, require=["known"])
    return res


def run(out: Path) -> None:
    from core.records import write_record
    g = json.loads((out / "check.json").read_text()) if (out / "check.json").exists() else {}
    if not g.get("pass") or g.get("code") != code_sha() or g.get("deps") != deps():
        raise X13wError("no passing check under this code and these dependencies: run `check` first")
    x = rows()
    path = out / "cells.json"
    inputs = rows_sha(x)
    if g.get("inputs") != inputs:
        raise X13wError("the check ran on other held rows: run `check` again")
    rec = json.loads(path.read_text()) if path.exists() else {"code": code_sha(), "deps": deps(), "inputs": inputs,
                                                             "attr": {}, "knock": {}}
    if rec["code"] != code_sha() or rec["deps"] != deps() or rec["inputs"] != inputs:
        raise X13wError(f"{path} was made by other code or inputs; move it aside")
    rec.pop("_populated", None)
    for arm, step in ATTR:
        key = f"{arm}.{step}"
        if key in rec["attr"]:
            continue
        r = pass_rows(load(arm, step), x)
        if not r["sum_err"] <= SUM_RTOL:
            raise X13wError(f"{key}: the decomposition misses by {r['sum_err']:.2e}")
        rec["attr"][key] = {"in_var": r["in_var"], "loss": r["loss"], "sum_err": r["sum_err"],
                            "shares": {str(l): shares(r["means"], l) for l in BLOCKS},
                            "norm2": {k: float(v @ v) for k, v in r["means"].items()}}
        write_record(path, rec, require=["attr"])
        top = sorted(rec["attr"][key]["shares"]["3"].items(), key=lambda kv: -kv[1])[:3]
        print(f"attr {key}: block 3 " + " ".join(f"{k} {v:+.2f}" for k, v in top)
              + f"  var {r['in_var']['4']:.1f}  loss {r['loss']:.3f}", flush=True)
    w = writers(rec["attr"][f"{LEAD[0]}.{LEAD[1]}"]["shares"][str(LEAD_BLOCK)])
    rec["writers"] = w
    tok = tokenizer()
    for arm, step in KNOCK:
        key = f"{arm}.{step}"
        if key in rec["knock"]:
            continue
        model = load(arm, step)
        cell = {}
        for name, cut in [("plain", []), ("writers", w)] + [(f"only_{k}", [k]) for k in w if len(w) > 1]:
            pr = pass_prompts(model, tok, cut)
            rw = pass_rows(model, x, centre=cut)
            cell[name] = {"centred": cut, "in_var": rw["in_var"], "loss": rw["loss"],
                          "e1c": {p: v["e1c"] for p, v in pr.items()}}
        rec["knock"][key] = cell
        write_record(path, rec, require=["knock"])
        print(f"knock {key}: " + "  ".join(
            f"{n} out {outside_of(c['e1c'], '1e-04')} var4 {c['in_var']['4']:.1f} loss {c['loss']:.3f}"
            for n, c in cell.items()), flush=True)


def read(out: Path) -> Dict:
    from core.records import write_record
    body = (out / "cells.json").read_bytes()
    rec = json.loads(body)
    if rec["code"] != code_sha() or rec.get("deps") != deps():
        raise X13wError(f"cells.json was written by code {rec['code']}")
    missing = [f"{a}.{s}" for a, s in ATTR if f"{a}.{s}" not in rec["attr"]] + \
              [f"{a}.{s}" for a, s in KNOCK if f"{a}.{s}" not in rec["knock"]]
    if missing:
        raise X13wError(f"cells.json lacks {missing}; `run` resumes")
    res = {"code": code_sha(), "deps": rec["deps"], "cells_sha": hashlib.sha256(body).hexdigest()[:12],
           "writers": rec["writers"],
           "shares": {k: v["shares"] for k, v in rec["attr"].items()}, "labels": {}, "outside": {},
           # how far each cell is from the majority: a label that turns on one prompt shows here
           "counts": {f"{key}.{name}.{tau}": counts_of(c["e1c"], tau)
                      for key, cell in rec["knock"].items() for name, c in cell.items() for tau in TAUS}}
    for step in KNOCK_STEPS:
        bp, bk = rec["knock"][f"BP.{step}"], rec["knock"][f"BK.{step}"]
        for name in bp:
            if name == "plain":
                continue
            for tau in TAUS:
                o = [outside_of(c["e1c"], tau) for c in (bp["plain"], bp[name], bk["plain"], bk[name])]
                res["labels"][f"{step}.{name}.{tau}"] = label(*o)
                res["outside"][f"{step}.{name}.{tau}"] = {"BP": o[0], "BP_cut": o[1], "BK": o[2], "BK_cut": o[3]}
    res["knock_beside"] = {key: {name: {"in_var": c["in_var"], "loss": c["loss"]} for name, c in cell.items()}
                           for key, cell in rec["knock"].items()}
    res["attr_beside"] = {key: {k: v[k] for k in ("in_var", "loss", "norm2")} for key, v in rec["attr"].items()}
    write_record(out / "reading.json", res, require=["shares"])          # "labels" holds words only
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("check", "run", "read"))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    os.environ["HF_HUB_OFFLINE"] = "1"
    a.out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "check":
        res = check(a.out)
        print(json.dumps(res, indent=1, default=float))
        return 0 if res["pass"] else 1
    if a.cmd == "run":
        run(a.out)
        return 0
    res = read(a.out)
    print("writers", res["writers"])
    for k, v in res["labels"].items():
        print(k, v, res["outside"][k])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
