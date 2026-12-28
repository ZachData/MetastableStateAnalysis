"""
Code and claim audit (2026-12-28): MATH §21's fingerprint cosine for OV (each head's initial imbalance
Psi = V V^T - O^T O, traceless part) rebuilt from the weight files, pythia-410m and -70m seed 0. CPU.

    python -m trackC_writeup.audit1228_psi
"""
import json
from pathlib import Path

import numpy as np

from trackC_writeup.audit1228_ov import weights

REPO = Path(__file__).resolve().parent.parent
HUBS = (REPO / "data" / "hf" / "hub", Path("/run/media/system/HDD_1TB/mets_data/hf/hub"))
OUT = REPO / "data" / "trackC" / "audit1228"
STEPS = (0, 512, 1000, 2000, 4000, 8000, 16000, 32000, 143000)


def snap(size: str, step: int) -> Path:
    for hub in HUBS:
        repo = hub / f"models--EleutherAI--pythia-{size}"
        ref = repo / "refs" / f"step{step}"
        if ref.is_file():
            p = repo / "snapshots" / ref.read_text().strip()
            if (p / "model.safetensors").exists() or (p / "pytorch_model.bin").exists():
                return p
    raise RuntimeError(f"{size} step {step}: no weights on disk")


def psis(p: Path) -> list:
    """Per head, the traceless part of V V^T - O^T O (dh x dh)."""
    cfg = json.loads((p / "config.json").read_text())
    sd = weights(p)
    L, H, d = cfg["num_hidden_layers"], cfg["num_attention_heads"], cfg["hidden_size"]
    dh, out = d // H, []
    for l in range(L):
        v = sd[f"gpt_neox.layers.{l}.attention.query_key_value.weight"].double().numpy().reshape(H, 3 * dh, d)
        o = sd[f"gpt_neox.layers.{l}.attention.dense.weight"].double().numpy()
        for h in range(H):
            V, O = v[h, 2 * dh:], o[:, h * dh:(h + 1) * dh]
            X = V @ V.T - O.T @ O
            out.append(X - np.trace(X) / dh * np.eye(dh))
    return out


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b)))


def main() -> None:
    from core.records import write_record
    rows = {}
    for size in ("410m", "70m"):
        first = psis(snap(size, 0))
        rows[size] = {}
        for s in STEPS:
            now = psis(snap(size, s))
            rows[size][str(s)] = float(np.median([cos(a, b) for a, b in zip(now, first)]))
            print(size, s, round(rows[size][str(s)], 3), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    write_record(OUT / "psi.json", {"median_cos_ov": rows}, require=("median_cos_ov",))


if __name__ == "__main__":
    main()
