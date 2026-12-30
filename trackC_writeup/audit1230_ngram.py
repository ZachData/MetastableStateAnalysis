"""
Audit (2026-12-30, the user's "More audit"): the timeline's n-gram rows E6u and E6b on pythia-410m seed 0 rebuilt
by code that imports none of A3's, written from `a3_ngram.py`'s docstring and the paper's appendix D. Own corpus
pass (the Pile's validation split, in file order, each document tokenized and followed by <|endoftext|>, a document
sharing a 13-token run with a v1 prompt dropped), own blocks (64 of 1024 tokens, each from a document's start into
its successors, the rest of the last document discarded), own tables (the next documents to 2,000,000 tokens:
unigram by frequency, bigram Witten-Bell interpolated with it), own KL(q || p_model) at every position, own forward
passes (float32, eager, CPU: the GPU is training). Shared inputs: the corpus file, the released weights, the prompt
texts. Compared with A3 unit 4's per-block records. Dated at each row's minimum over steps <= 4000, the only steps measured. Tier 1.

    python -m trackC_writeup.audit1230_ngram corpus     # blocks and tables
    python -m trackC_writeup.audit1230_ngram measure    # one record per step; resumes
    python -m trackC_writeup.audit1230_ngram read
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from core.config import PROMPTS
from core.record_load import fingerprint
from core.records import write_record
from trackC_writeup.audit1228_c6 import NAMES
from trackC_writeup.audit1230_order import MODEL, STEPS

REPO = Path(__file__).resolve().parent.parent
CORPUS = REPO / "data" / "trackA" / "a3" / "corpus" / "val.jsonl.zst"
A3U4 = REPO / "data" / "trackA" / "a3" / "2026-10-20-A3u4-ngram"
A3ROWS = REPO / "data" / "trackA" / "a3" / "2026-10-20-A3u5" / "a3_rows.json"
OUT = REPO / "data" / "trackC" / "audit1230" / "ngram"
N_BLOCKS, BLOCK, N_TABLE, RUN, EOS, VOCAB = 64, 1024, 2_000_000, 13, 0, 50304
PAPER = {"E6u": 128, "E6b": 256}
MEASURED = tuple(s for s in STEPS if s <= 4000)   # the dating window; later steps not measured (CPU time)


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL, revision="step143000")


def docs():
    """(text, subset) in file order."""
    p = subprocess.Popen(["zstd", "-dc", str(CORPUS)], stdout=subprocess.PIPE)
    for line in p.stdout:
        d = json.loads(line)
        yield d["text"], d.get("meta", {}).get("pile_set_name")
    p.kill()


def runs(ids: list) -> set:
    return {tuple(ids[i:i + RUN]) for i in range(len(ids) - RUN + 1)}


def corpus() -> None:
    tok = tokenizer()
    banned = set().union(*(runs(tok(PROMPTS[n])["input_ids"]) for n in NAMES))
    blocks, block_docs, table, n_table_docs, dropped, cur, cur_docs, k = [], [], [], 0, [], [], [], 0
    for text, subset in docs():
        ids = tok(text)["input_ids"] + [EOS]
        if runs(ids) & banned:
            dropped.append(k)
            k += 1
            continue
        if len(blocks) < N_BLOCKS:
            cur += ids
            cur_docs.append(k)
            if len(cur) >= BLOCK:
                blocks.append(cur[:BLOCK])
                block_docs.append(cur_docs)
                cur, cur_docs = [], []
        else:
            table += ids
            n_table_docs += 1
            if len(table) >= N_TABLE:
                break
        k += 1
    table = np.array(table[:N_TABLE], dtype=np.int64)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "corpus.npz", blocks=np.array(blocks, dtype=np.int64), table=table)
    rec = json.loads((A3U4 / "corpus.json").read_text())
    out = {"code": code_sha(), "dropped": dropped, "block_docs": block_docs, "table_docs": n_table_docs,
           "scored_docs": sum(len(b) for b in block_docs),
           "a3": {k: rec[k] for k in ("dropped_overlap", "scored_docs", "table_docs")},
           "block_docs_equal": block_docs == rec["block_docs"]}
    write_record(OUT / "corpus.json", out, require=("block_docs",))
    print({k: v for k, v in out.items() if k != "block_docs"})


class Tables:
    def __init__(self, table: np.ndarray):
        self.qu = np.bincount(table, minlength=VOCAB).astype(np.float64) / len(table)
        nz = self.qu > 0
        self.hu = float((self.qu[nz] * np.log(self.qu[nz])).sum())
        v, w = table[:-1], table[1:]
        key = np.unique(v * VOCAB + w, return_counts=True)
        self.pv, self.pw, self.pc = key[0] // VOCAB, key[0] % VOCAB, key[1].astype(np.float64)
        self.start = np.searchsorted(self.pv, np.arange(VOCAB + 1))
        self.cache: dict = {}

    def row(self, v: int) -> tuple:
        """(words, counts, c(v), T(v), sum_w q_b log q_b)."""
        if v not in self.cache:
            a, b = self.start[v], self.start[v + 1]
            w, c = self.pw[a:b], self.pc[a:b]
            cv, tv = c.sum(), float(b - a)
            if cv == 0:
                self.cache[v] = (w, c, 0.0, 0.0, self.hu)
            else:
                q = tv * self.qu / (cv + tv)
                q[w] += c / (cv + tv)
                nz = q > 0
                self.cache[v] = (w, c, cv, tv, float((q[nz] * np.log(q[nz])).sum()))
        return self.cache[v]

    def kl(self, ids: np.ndarray, logp: np.ndarray) -> tuple:
        """Mean over positions of KL(q_u || p) and KL(q_b(.|ids[i]) || p)."""
        lu = logp @ self.qu
        ku = self.hu - lu
        kb = np.empty(len(ids))
        for i, v in enumerate(ids):
            w, c, cv, tv, h = self.row(int(v))
            kb[i] = h - (lu[i] if cv == 0 else ((c * logp[i, w]).sum() + tv * lu[i]) / (cv + tv))
        return float(ku.mean()), float(kb.mean())


def code_sha() -> str:
    here = Path(__file__)
    return fingerprint(__file__, here.with_name("audit1230_order.py"), here.with_name("audit1228_c6.py"))


def measure() -> None:
    import torch
    from transformers import GPTNeoXForCausalLM
    torch.set_num_threads(3)
    z = np.load(OUT / "corpus.npz")
    tables = Tables(z["table"])
    for step in MEASURED:
        path = OUT / f"step{step}.json"
        if path.exists() and json.loads(path.read_text())["code"] == code_sha():
            continue
        model = GPTNeoXForCausalLM.from_pretrained(MODEL, revision=f"step{step}", torch_dtype=torch.float32,
                                                   attn_implementation="eager").eval()
        ku, kb, loss = [], [], []
        with torch.no_grad():
            for b in z["blocks"]:
                lp = torch.log_softmax(model(torch.from_numpy(b[None])).logits[0].double(), -1)
                loss.append(float(-lp[:-1].gather(1, torch.from_numpy(b[1:, None])).mean()))
                u, g = tables.kl(b, lp.numpy())
                ku.append(u)
                kb.append(g)
        write_record(path, {"kl_u": ku, "kl_b": kb, "loss": loss, "code": code_sha()}, require=("kl_u", "kl_b"))
        print(step, round(float(np.mean(ku)), 4), round(float(np.mean(kb)), 4), flush=True)


def read() -> None:
    recs = [json.loads((OUT / f"step{s}.json").read_text()) for s in MEASURED]
    if any(r["code"] != code_sha() for r in recs):
        raise SystemExit("a record is of another code; run `measure`")
    stored = json.loads(A3ROWS.read_text())["rows"]
    upto = list(range(len(MEASURED)))
    out: dict = {"code": code_sha(), "steps": MEASURED, "corpus": json.loads((OUT / "corpus.json").read_text()),
                 "rows": {}}
    for row, key in (("E6u", "kl_u"), ("E6b", "kl_b")):
        v = [float(np.mean(r[key])) for r in recs]
        a3 = [float(y) for y in stored[row]["series"]][:len(MEASURED)]
        per_block = [float(np.max(np.abs(np.subtract(r[key], json.loads((A3U4 / f"step{s}.json").read_text())[key]))))
                     for r, s in zip(recs, MEASURED) if (A3U4 / f"step{s}.json").exists()]
        out["rows"][row] = {"series": v, "a3_series": a3, "date": MEASURED[min(upto, key=lambda i: v[i])],
                            "a3_date": MEASURED[min(upto, key=lambda i: a3[i])], "paper_date": PAPER[row],
                            "max_abs_diff": float(np.max(np.abs(np.subtract(v, a3)))),
                            "max_block_diff": max(per_block)}
        r = out["rows"][row]
        print(row, "date", r["date"], "A3", r["a3_date"], "paper", r["paper_date"], "| max |diff|",
              f"{r['max_abs_diff']:.2e}", "per block", f"{r['max_block_diff']:.2e}", "| min", round(min(v), 3))
    write_record(OUT.parent / "ngram.json", out, require=("rows",))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["corpus", "measure", "read"])
    {"corpus": corpus, "measure": measure, "read": read}[ap.parse_args().cmd]()


if __name__ == "__main__":
    main()
