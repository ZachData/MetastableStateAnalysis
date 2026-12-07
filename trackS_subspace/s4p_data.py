"""
trackS_subspace/s4p_data.py — S4′'s training tokens (`design-S4p.md` "The arms", D3 (a)).

`timaeus/dsir-pile-10m` (one 16.6 GB `train.jsonl`, public; the L-series' `pile13m` is private) is
streamed from the Hub, never stored whole (`Mets_hdd_storage` is capped at 250 GB, the user's):
each document is kept iff a fixed draw (`POOL_SEED`, by document index) falls under ``--keep``,
tokenized with the L-series tokenizer (`s4.toy_tokenizer("R2")`, vocab 5000; checked equal to
`georgeyw/TinyStories-tokenizer-5k` by `probe`: vocab and merges equal), and appended with <|endoftext|> after it to one
uint16 token pool. A data seed s reads the pool's 1024-token chunks in the order of
`np.random.default_rng([CHUNK_SEED, s]).permutation`, so every arm of a seed sees the same stream.

    python -m trackS_subspace.s4p_data probe                     # MB/s, chars per token, tokenizer check
    python -m trackS_subspace.s4p_data build --keep F --out <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

REPO_ID, FILE = "timaeus/dsir-pile-10m", "train.jsonl"
DESIGN_TOKENIZER = "georgeyw/TinyStories-tokenizer-5k"
POOL_SEED, CHUNK_SEED = 20261206, 20261207
CTX = 1024
EOS = "<|endoftext|>"


class DataRefused(RuntimeError):
    pass


def _open():
    from huggingface_hub import HfFileSystem
    return HfFileSystem().open(f"datasets/{REPO_ID}/{FILE}", "rb", block_size=64 << 20)


def _tok():
    from trackS_subspace import s4
    tok, sha = s4.toy_tokenizer("R2")
    eos = tok.token_to_id(EOS)
    if eos is None:
        raise DataRefused(f"{EOS} is not in the tokenizer")
    return tok, sha, eos


def probe(a) -> int:
    from huggingface_hub import hf_hub_download
    tok, sha, eos = _tok()
    d = Path(hf_hub_download(DESIGN_TOKENIZER, "tokenizer.json"))
    design_sha = hashlib.sha256(d.read_bytes()).hexdigest()[:12]
    f = _open()
    t0 = time.time()
    raw = f.read(a.mb << 20)
    dt = time.time() - t0
    lines = raw.split(b"\n")[:-1]
    docs = [json.loads(x)["contents"] for x in lines]
    keys = sorted(json.loads(lines[0]))
    enc = tok.encode_batch(docs, add_special_tokens=False)
    n_tok = sum(len(e.ids) for e in enc) + len(docs)
    chars = sum(len(x) for x in docs)
    print(json.dumps({"mb": a.mb, "seconds": round(dt, 1), "mb_per_s": round(a.mb / dt, 1), "docs": len(docs),
                      "keys": keys, "chars_per_token": round(chars / n_tok, 3), "tokens": n_tok,
                      "bytes_per_token": round(len(raw) / n_tok, 3),
                      "est_tokens_whole_file": int(16638425730 / (len(raw) / n_tok)),
                      "tokenizer_sha_R2": sha, "tokenizer_sha_design": design_sha, "eos": eos}, indent=1))
    return 0


def build(a) -> int:
    from core.records import write_record
    tok, sha, eos = _tok()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pool = out / "pool.u16"
    if pool.exists():
        raise DataRefused(f"{pool} exists: a pool is built once")
    rng = np.random.default_rng(POOL_SEED)
    f = _open()
    h = hashlib.sha256()
    n_docs = n_kept = n_tok = 0
    buf: list = []
    t0 = time.time()
    with open(pool.with_suffix(".partial"), "wb") as w:
        def flush():
            nonlocal n_tok
            for e in tok.encode_batch(buf, add_special_tokens=False):
                ids = np.asarray(e.ids + [eos], np.uint16)
                w.write(ids.tobytes())
                h.update(ids.tobytes())
                n_tok += ids.size
            buf.clear()
        def lines():
            rest = b""
            while True:
                blk = f.read(64 << 20)              # block reads: per-line reads of the remote file crawl
                if not blk:
                    if rest.strip():
                        yield rest
                    return
                parts = (rest + blk).split(b"\n")
                rest = parts.pop()
                yield from parts
        for line in lines():
            if not line.strip():
                continue
            u = rng.random()
            n_docs += 1
            if u < a.keep:
                buf.append(json.loads(line)["contents"])
                n_kept += 1
                if len(buf) == 2000:
                    flush()
                    if n_kept % 200_000 == 0:
                        print(f"{n_docs} docs read, {n_kept} kept, {n_tok / 1e9:.3f} B tokens, "
                              f"{(time.time() - t0) / 60:.1f} min", flush=True)
            if a.max_tokens and n_tok >= a.max_tokens:
                break
        if buf:
            flush()
    pool.with_suffix(".partial").rename(pool)
    rec = {"repo": REPO_ID, "file": FILE, "keep": a.keep, "pool_seed": POOL_SEED, "chunk_seed": CHUNK_SEED,
           "docs_read": n_docs, "docs_kept": n_kept, "tokens": n_tok, "chunks": n_tok // CTX, "ctx": CTX,
           "eos": eos, "tokenizer_sha": sha, "pool_sha256": h.hexdigest(), "dtype": "uint16",
           "read_whole_file": not (a.max_tokens and n_tok >= a.max_tokens), "minutes": (time.time() - t0) / 60}
    write_record(out / "pool.json", rec, require=["tokens", "docs_kept"])
    print(json.dumps(rec, indent=1))
    return 0


def chunks(pool: Path) -> np.memmap:
    m = np.memmap(pool, dtype=np.uint16, mode="r")
    n = m.size // CTX
    return m[: n * CTX].reshape(n, CTX)


def order(n_chunks: int, data_seed: int) -> np.ndarray:
    return np.random.default_rng([CHUNK_SEED, data_seed]).permutation(n_chunks)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("cmd", choices=("probe", "build"))
    ap.add_argument("--mb", type=int, default=200)
    ap.add_argument("--keep", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    return {"probe": probe, "build": build}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
