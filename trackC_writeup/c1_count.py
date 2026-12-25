"""C1 unit 2: is HDBSCAN's cluster count at the embedding layer a repeat count on GPT-2 Large too?

Design: `design-C1.md` "Unit 2" (frozen 2026-12-24). Phase 10 §1.8 found it on Pythia; blog 1's
"carrying capacity near 50" was read on GPT-2 Large and never checked there.

    python -m trackC_writeup.c1_count run      # forward passes + HDBSCAN -> data/trackC/c1/count.json

"The same passages with every repeated id dropped" is read as: every occurrence of an id that
occurs twice or more is removed, leaving the tokens that occur once.

What it does not show: whether clusters at deeper layers mean anything; any other clustering call or
setting; any other corpus.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("METS_DATA", str(REPO / "data")))
OUT = DATA / "trackC" / "c1" / "count.json"
PILE = Path("/run/media/system/HDD_1TB/mets_data/c4/pile/document-00000-of-00020.bin")
ROW = 2049
FIRST_HELD = 4000 * 1024          # c4_train.HELD_OUT[0]
N_HELD, N_PASSAGES, N_TOKENS, SEED = 64, 40, 512, 0
MODELS = {"gpt2-large": "gpt2-large", "pythia-410m": "EleutherAI/pythia-410m"}
REVISION = {"pythia-410m": "step143000"}          # the local cache holds no weights for its `main`
KNOWN = ("pythia-410m", "embedding")
NULL_BAR = 0.5


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]


def repeated_types(ids) -> int:
    return sum(1 for v in Counter(int(i) for i in ids).values() if v >= 2)


def singletons(ids) -> np.ndarray:
    """Positions of the tokens whose id occurs exactly once."""
    n = Counter(int(i) for i in ids)
    return np.array([k for k, i in enumerate(ids) if n[int(i)] == 1], dtype=int)


def n_clusters(X: np.ndarray) -> int:
    """`cluster_count_sweep`'s HDBSCAN: L2-normalise, float64 cosine distance, min_cluster_size 2."""
    import hdbscan
    from core.metrics import cosine_distance_matrix

    X = np.asarray(X, dtype=np.float32)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    lab = hdbscan.HDBSCAN(min_cluster_size=2, metric="precomputed").fit_predict(cosine_distance_matrix(X))
    return int(len(set(lab.tolist()) - {-1}))


def spearman(a, b) -> float:
    from scipy.stats import spearmanr

    v = float(spearmanr(a, b).statistic)
    if not np.isfinite(v):
        raise ValueError("Spearman undefined: a constant input")
    return v


def verdict(m: float, rho: float) -> str:
    if 0.7 <= m <= 1.3 and rho >= 0.8:
        return "a repeat count"
    if m < 0.5 or m > 2 or rho < 0.5:
        return "not a repeat count"
    return "partly"


def reading(c, r) -> dict:
    c, r = np.asarray(c, float), np.asarray(r, float)
    if (r == 0).any():
        raise ValueError("a passage with no repeated type: c / r undefined")
    m, rho = float(np.median(c / r)), spearman(c, r)
    return {"m": m, "rho": rho, "verdict": verdict(m, rho), "c_median": float(np.median(c))}


def passages() -> tuple[list[int], list[np.ndarray]]:
    rows = np.memmap(PILE, dtype="<u2", mode="r", shape=(PILE.stat().st_size // (2 * ROW), ROW))
    pick = sorted(int(i) for i in np.random.default_rng(SEED).choice(N_HELD, N_PASSAGES, replace=False))
    return pick, [np.asarray(rows[FIRST_HELD + i], dtype=np.int64) for i in pick]


def clouds(model, ids) -> dict:
    """The four clouds of one passage: the embedding table's rows, layer 0, middle, last."""
    import torch

    x = torch.from_numpy(np.asarray(ids, np.int64))[None]
    with torch.no_grad():
        emb = model.get_input_embeddings()(x)[0]
        hs = model(input_ids=x, output_hidden_states=True, use_cache=False).hidden_states
    mid = (len(hs) - 1) // 2
    return {"embedding": emb.float().numpy(), "layer0": hs[0][0].float().numpy(),
            "middle": hs[mid][0].float().numpy(), "last": hs[-1][0].float().numpy()}


def run(out: Path = OUT) -> dict:
    import torch
    from transformers import AutoModel, AutoTokenizer

    from core.models import from_pretrained_eager
    from core.records import write_record

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    hub = os.path.join(os.environ.get("HF_HOME", str(DATA / "hf")), "hub")
    pick, rows = passages()
    pytok = AutoTokenizer.from_pretrained(MODELS["pythia-410m"], cache_dir=hub)
    texts = [pytok.decode(r.tolist()) for r in rows]
    res: dict = {}
    for name, repo in MODELS.items():
        tok = AutoTokenizer.from_pretrained(repo, cache_dir=hub)
        ids = [np.asarray(tok(t)["input_ids"][:N_TOKENS], np.int64) for t in texts]
        short = [i for i, x in enumerate(ids) if len(x) != N_TOKENS]
        if short:
            raise ValueError(f"{name}: passages {short} have fewer than {N_TOKENS} tokens")
        kw = {"revision": REVISION[name]} if name in REVISION else {}
        model = from_pretrained_eager(AutoModel, repo, cache_dir=hub, torch_dtype=torch.float32, **kw).eval()
        r = [repeated_types(x) for x in ids]
        cnt: dict = {k: [] for k in ("embedding", "layer0", "middle", "last", "planted", "dropped")}
        rng = np.random.default_rng(SEED)
        d = int(model.get_input_embeddings().weight.shape[1])
        for k, x in enumerate(ids):
            cl = clouds(model, x)
            for c, X in cl.items():
                cnt[c].append(n_clusters(X))
            types, inv = np.unique(x, return_inverse=True)
            cnt["planted"].append(n_clusters(rng.standard_normal((len(types), d))[inv]))
            cnt["dropped"].append(n_clusters(cl["embedding"][singletons(x)]))
            print(f"{name} {k + 1}/{N_PASSAGES}: r {r[k]} " +
                  " ".join(f"{c} {v[-1]}" for c, v in cnt.items()), flush=True)
        del model
        null_rho = spearman(cnt["dropped"], r)
        res[name] = {"r": r, "counts": cnt,
                     "readings": {c: reading(cnt[c], r) for c in ("embedding", "layer0", "middle", "last",
                                                                  "planted")},
                     "null": {"rho": null_rho, "passes": null_rho < NULL_BAR,
                              "singletons_median": float(np.median([len(singletons(x)) for x in ids]))}}
    known = res[KNOWN[0]]["readings"][KNOWN[1]]["verdict"] == "a repeat count"
    planted = all(res[n]["readings"]["planted"]["verdict"] == "a repeat count" for n in MODELS)
    record = {"schema": "c1_count/1", "tier": "1 (exploratory, unregistered)", "code": code_sha(),
              "input": {"rows": pick, "first_held": FIRST_HELD, "tokens": N_TOKENS, "seed": SEED,
                        "models": MODELS, "revisions": REVISION,
                        "ids_sha256": hashlib.sha256(np.concatenate(rows).tobytes()).hexdigest()[:12]},
              "toolchain": {"python": sys.version.split()[0], "hdbscan": version("hdbscan"),
                            "transformers": version("transformers"), "torch": torch.__version__},
              "known_answer_passes": bool(known), "planted_passes": bool(planted), "models": res}
    write_record(out, record, require=["models"])
    print(json.dumps({"known_answer_passes": known, "planted_passes": planted,
                      **{n: {**{c: v["readings"][c] for c in v["readings"]}, "null": v["null"]}
                         for n, v in res.items()}}, indent=1))
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    run(Path(a.out))


if __name__ == "__main__":
    main()
