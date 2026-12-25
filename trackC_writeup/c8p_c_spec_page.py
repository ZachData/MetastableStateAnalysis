"""The page data for C8′ (c)'s artifact ("Early sharpness and batch size"): `c8p_c_spec`'s records and embedding
→ one compact JSON (points, block shares, heads, coordinates, cross-batch |cos|). CPU; description only.

    METS_DATA=<main>/data python -m trackC_writeup.c8p_c_spec_page --page <dir>/data.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from trackC_writeup import c8p_c as c
from trackC_writeup import c8p_c_spec as s


def group_shares(blocks: dict) -> dict:
    tot = sum(blocks.values())
    g = {"embed_in": 0.0, "head": 0.0, "mlp": 0.0, "other": 0.0}
    for k, v in blocks.items():
        kind = s._group(k)
        g[kind if kind in g else "other"] += v / tot
    return g


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(s.OUT))
    ap.add_argument("--page", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    emb = s.embed(out)
    from transformers import AutoTokenizer
    from trackC_writeup import c4_read as cr
    tok = AutoTokenizer.from_pretrained(cr.TOKENIZER[0], revision=cr.TOKENIZER[1])
    recs = {f"{r['arm']} {r['step']}": r for r in (json.loads((out / f"{a_}_{st}.json").read_text()) for a_, st in c.STATES)}
    pts = []
    for p in emb["points"]:
        pr = recs[p["state"]]["batches"][p["batch"]]["pairs"][p["rank"]]
        tot = sum(pr["blocks"].values())
        pts.append({"s": p["state"], "b": p["batch"], "r": p["rank"], "o": round(p["over"], 4), "c": p["converged"],
                    "bd": round(p["bound"], 4), "g": p["group"] if p["group"] in ("embed_in", "head", "mlp") else "other",
                    "l": p["lead"], "lm": round(p["lead_mass"], 4),
                    "gm": {k: round(v, 4) for k, v in group_shares(pr["blocks"]).items()},
                    "h": {k: [round(x / tot, 5) for x in v] for k, v in pr["heads_qkvo"].items()},
                    "mlp": [round(pr["blocks"].get(f"L{l} MLP", 0.0) / tot, 5) for l in range(6)],
                    "rows": [[i, round(m / tot, 4), tok.decode([i])] for i, m in pr["embed_in_top_rows"][:3]]})
    load = emb["where_pca_loadings"]["PC1"]
    neg = [k for k, v in load if v < 0][:2]
    pos = [k for k, v in load if v > 0][:2]
    page = {"states": [f"{a_} {st}" for a_, st in c.STATES], "keys": emb["keys"], "pts": pts, "coords": emb["coords"],
            "var": emb["where_pca_var"], "load": {"PC1": f"{' / '.join(neg)} (low) to {' / '.join(pos)} (high)"},
            "cos": emb["abs_cos"], "code": s.code_sha()}
    Path(a.page).write_text(json.dumps(page, separators=(",", ":"), ensure_ascii=False))  # json-writer: the artifact's data file, not a record
    print(json.dumps({"points": len(pts), "bytes": Path(a.page).stat().st_size}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
