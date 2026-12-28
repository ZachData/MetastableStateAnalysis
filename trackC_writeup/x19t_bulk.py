"""
X19t, post hoc (PR #496's review, findings 1 and 2): E2 is energy-weighted, so one large eigenvalue can carry it.
E2 again without each head's largest-|λ| eigenvalue, the share that eigenvalue holds, and how far each OV core
moved (‖V O − V O₀‖ / ‖V O₀‖; norm growth is not movement). For the toy's arms (from their cores.npz) and for
released Pythia checkpoints, where the same could have hidden in the project's E2 series.

    python -m trackC_writeup.x19t_bulk toy
    python -m trackC_writeup.x19t_bulk pythia     # HF_HOME with pythia-410m and -70m steps
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from core.records import write_record
from trackC_writeup.x19t import OUT, SCORED, SEEDS, STEPS

PYTHIA_STEPS = (0, 128, 512, 1000, 2000, 4000, 16000, 143000)


def head_stats(core) -> dict:
    ev = np.linalg.eigvals(np.asarray(core, np.float64))
    w = np.abs(ev) ** 2
    i = int(np.argmax(w))
    rest, wr = np.delete(ev, i), np.delete(w, i)
    return {"e2": float(w[ev.real > 0].sum() / w.sum()), "top_share": float(w[i] / w.sum()),
            "top_positive": float(ev[i].real > 0), "e2_rest": float(wr[rest.real > 0].sum() / wr.sum())}


def layer_medians(cores) -> dict:
    """{key: one value per layer, the median over its heads} for cores (layers, heads, dh, dh)."""
    rows = [[head_stats(c) for c in layer] for layer in cores]
    out = {k: [float(np.median([h[k] for h in layer])) for layer in rows] for k in ("e2", "top_share", "e2_rest")}
    out["top_positive"] = [float(np.mean([h["top_positive"] for h in layer])) for layer in rows]
    return out


def movement(c0, c1) -> list:
    return [float(np.median([np.linalg.norm(b - a) / np.linalg.norm(a) for a, b in zip(l0, l1)]))
            for l0, l1 in zip(np.asarray(c0, np.float64), np.asarray(c1, np.float64))]


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def toy(root: Path = OUT) -> dict:
    res = {}
    for arm in SCORED:
        res[arm] = {}
        for s in SEEDS:
            z = np.load(root / "arms" / f"{arm}_s{s}" / "cores.npz")
            res[arm][f"s{s}"] = {**layer_medians(z[f"s{STEPS}"]), "moved": movement(z["s0"], z[f"s{STEPS}"])}
    write_record(root / "arms" / "bulk.json", {"step": STEPS, "arms": res, "code": code_sha()}, require=("arms",))
    for arm, rs in res.items():
        med = lambda k: [round(float(np.median([r[k][l] for r in rs.values()])), 2) for l in range(len(rs["s1"][k]))]  # noqa: E731
        print(f"{arm:5s} e2 {med('e2')} rest {med('e2_rest')} top share {med('top_share')} moved {med('moved')}")
    return res


def pythia(root: Path = OUT) -> dict:
    from transformers import AutoModelForCausalLM

    from trackC_writeup.c9_u2 import head_cores, layers_of
    res = {}
    for size, heads in (("410m", 16), ("70m", 8)):
        res[size] = {}
        for step in PYTHIA_STEPS:
            m = AutoModelForCausalLM.from_pretrained(f"EleutherAI/pythia-{size}", revision=f"step{step}")
            layers, arch = layers_of(m)
            rows = [head_stats(c) for l in layers for c in head_cores(l, arch, heads)]
            res[size][f"s{step}"] = {**{k: float(np.median([r[k] for r in rows])) for k in ("e2", "top_share", "e2_rest")},
                                     "top_positive": float(np.mean([r["top_positive"] for r in rows]))}
            print(size, step, {k: round(v, 3) for k, v in res[size][f"s{step}"].items()}, flush=True)
            del m
    write_record(root / "pythia_bulk.json", {"sizes": res, "code": code_sha()}, require=("sizes",))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("toy", "pythia"))
    {"toy": toy, "pythia": pythia}[ap.parse_args().cmd]()
