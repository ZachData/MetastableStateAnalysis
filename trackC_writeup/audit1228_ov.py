"""
Code and claim audit (2026-12-28): the OV turn's E2 rebuilt from the raw weight files at steps 0 and 1000,
for every released run C10 U1 read (70m, 160m, 410m; 10 seeds each), by code that shares nothing with the
producer: its own file loading, its own GPT-NeoX head slicing, its own eigenvalue share. Weights only, CPU.

    python -m trackC_writeup.audit1228_ov
"""
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
STORED = REPO / "data" / "trackC" / "c10" / "2026-12-10-u1" / "e2"
OUT = REPO / "data" / "trackC" / "audit1228"
STEPS = (0, 1000)
SIZES = ("70m", "160m", "410m")


def snapshot_of(run: str, step: int) -> Path:
    """The snapshot directory the stored record names (its `src`), checked against the step's ref."""
    src = Path(json.loads((STORED / run / f"step{step}.json").read_text())["src"])
    ref = src.parent.parent / "refs" / f"step{step}"
    if ref.read_text().strip() != src.name:
        raise RuntimeError(f"{run} step {step}: ref {ref.read_text().strip()} is not the record's {src.name}")
    return src


def weights(snap: Path) -> dict:
    import torch
    st = snap / "model.safetensors"
    if st.exists():
        from safetensors.torch import load_file
        return load_file(str(st))
    return torch.load(snap / "pytorch_model.bin", map_location="cpu", weights_only=True)


def e2_heads(sd: dict, cfg: dict) -> np.ndarray:
    """(layers, heads): share of sum |eig|^2 on eigenvalues with Re > 0, of V_h O_h (same non-zero spectrum
    as the head's O_h V_h map)."""
    L, H, d = cfg["num_hidden_layers"], cfg["num_attention_heads"], cfg["hidden_size"]
    dh = d // H
    out = np.zeros((L, H))
    for l in range(L):
        qkv = sd[f"gpt_neox.layers.{l}.attention.query_key_value.weight"].double().numpy()   # (3d, d)
        dense = sd[f"gpt_neox.layers.{l}.attention.dense.weight"].double().numpy()           # (d, d)
        per_head = qkv.reshape(H, 3 * dh, d)                    # head h's rows: q, k, v, each (dh, d)
        for h in range(H):
            core = per_head[h, 2 * dh:] @ dense[:, h * dh:(h + 1) * dh]
            w = np.linalg.eigvals(core)
            a = np.abs(w) ** 2
            out[l, h] = a[w.real > 0].sum() / a.sum()
    return out


def main() -> None:
    from core.records import write_record
    OUT.mkdir(parents=True, exist_ok=True)
    rows = {}
    for size in SIZES:
        for seed in range(10):
            run = f"pythia-{size}" + (f"-seed{seed}" if seed else "")
            for step in STEPS:
                snap = snapshot_of(run, step)
                mine = e2_heads(weights(snap), json.loads((snap / "config.json").read_text()))
                was = np.asarray(json.loads((STORED / run / f"step{step}.json").read_text())["e2"])
                rows[f"{run}.{step}"] = {"median": float(np.median(mine)), "stored_median": float(np.median(was)),
                                         "max_gap": float(np.abs(mine - was).max()),
                                         "zero_share": float((mine == 0).mean())}
                r = rows[f"{run}.{step}"]
                print(f"{run:22s} step {step:5d}: median E2 {r['median']:.3f} (stored {r['stored_median']:.3f}) "
                      f"max head gap {r['max_gap']:.1e}", flush=True)
    write_record(OUT / "ov.json", {"rows": rows}, require=("rows",))


if __name__ == "__main__":
    main()
