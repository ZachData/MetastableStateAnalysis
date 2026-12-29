"""
prompt_library/l3_dup.py — L′ (b): which of the library's ``val`` and ``test`` items have a near-duplicate in the
Pile's train split? Rule and known answers: ``prompt_library/design-L.md`` "L′ (b)".

    python -m prompt_library.l3_dup known                        # planted copies in a synthetic stream
    python -m prompt_library.l3_dup run  --out DIR [--workers 3] # stream the 30 train shards; resumes per shard
    python -m prompt_library.l3_dup read --out DIR

Each item gives up to ``N_PROBES`` byte windows of its JSON-encoded text (the shards encode text as ``json.dumps``
does). A document containing any window is scored: the share of the item's token 8-shingles it holds. Nothing from
the stream is written to disk. ``test`` is sealed against model reads; this reads its text only to compare it, the
step ROADMAP §5 puts before a registry entry may name it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import threading
import time
import urllib.request
from multiprocessing import get_context
from pathlib import Path

import numpy as np

REPO_ID = "monology/pile-uncopyrighted"
REVISION = "3be90335b66f24456a5d6659d9c8d208c0357119"    # the library's pin (design-L.md "pinning")
TREE = f"https://huggingface.co/api/datasets/{REPO_ID}/tree/{REVISION}/train"
FILE = f"https://huggingface.co/datasets/{REPO_ID}/resolve/{REVISION}/"
N_SHARDS = 30
W, N_PROBES, MIN_DISTINCT = 48, 32, 12      # window bytes; windows per item; a window of fewer distinct bytes is skipped
SHINGLE = 8
NEAR = 0.5                                  # placed: a document holding half an item's shingles is a near-duplicate
CAP = 5000                                  # documents scored per item and shard; more is recorded as capped
BLOCK = 1 << 26
_TOKEN = re.compile(r"\w+|[^\w\s]")
CODE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
ID_LIST = Path(__file__).with_name("near_train_v1.json")


def encoded(text: str) -> bytes:
    return json.dumps(text)[1:-1].encode()


def probes(text: str) -> list:
    e = encoded(text)
    if len(e) < W:
        return []
    out = {e[i:i + W] for i in np.linspace(0, len(e) - W, N_PROBES).astype(int)}
    return sorted(p for p in out if len(set(p)) >= MIN_DISTINCT)


def shingles(text: str) -> set:
    t = _TOKEN.findall(text)
    return {tuple(t[i:i + SHINGLE]) for i in range(len(t) - SHINGLE + 1)}


# ---------------------------------------------------------------- the matcher

_B = np.uint64(1099511628211)
_MIX = np.uint64(0x9E3779B97F4A7C15)
BITS = 22


def _compiled():
    from numba import njit, uint64

    @njit(cache=False, nogil=True)
    def window_hash(buf, start):
        h = uint64(0)
        for i in range(start, start + W):
            h = h * _B + uint64(buf[i])
        return h

    @njit(cache=False, nogil=True)
    def scan(buf, bitmap, hashes, power, out_pos, out_idx):
        n, found, h = buf.shape[0], 0, uint64(0)
        for i in range(n):
            h = h * _B + uint64(buf[i])
            if i >= W:
                h = h - uint64(buf[i - W]) * power
            if i >= W - 1 and bitmap[(h * _MIX) >> uint64(64 - BITS)]:
                j = np.searchsorted(hashes, h)
                if j < hashes.shape[0] and hashes[j] == h and found < out_pos.shape[0]:
                    out_pos[found] = i
                    out_idx[found] = j
                    found += 1
        return found

    return window_hash, scan


class Matcher:
    def __init__(self, items: dict):
        """``items``: key -> text. Raises if two different windows share a hash."""
        window_hash, self._scan = _compiled()
        owners, self.no_probe = {}, []
        for key, text in items.items():
            ps = probes(text)
            if not ps:
                self.no_probe.append(key)
            for p in ps:
                owners.setdefault(p, []).append(key)
        if not owners:
            raise SystemExit("refusing: no probes")
        pairs = sorted((int(window_hash(np.frombuffer(p, np.uint8), 0)), p) for p in owners)
        self.hashes = np.array([h for h, _ in pairs], dtype=np.uint64)
        if len(set(h for h, _ in pairs)) != len(pairs):
            raise SystemExit("refusing: two windows share a hash")
        self.owners = [owners[p] for _, p in pairs]
        self.bitmap = np.zeros(1 << BITS, dtype=np.bool_)
        with np.errstate(over="ignore"):
            self.bitmap[(self.hashes * _MIX) >> np.uint64(64 - BITS)] = True
        self.power = np.uint64(pow(int(_B), W, 1 << 64))
        self.shingles = {k: shingles(t) for k, t in items.items()}
        self.first = {k: {s[0] for s in v} for k, v in self.shingles.items()}
        self.best, self.scored, self.near, self.capped = {}, {}, {}, set()
        self._pos, self._idx = np.zeros(1 << 20, np.int64), np.zeros(1 << 20, np.int64)

    def block(self, data: bytes) -> int:
        """Score every line of ``data`` (whole lines) that holds a window. Returns the number of lines."""
        buf = np.frombuffer(data, np.uint8)
        n = self._scan(buf, self.bitmap, self.hashes, self.power, self._pos, self._idx)
        if n == self._pos.shape[0]:
            raise SystemExit("refusing: more hits in one block than the buffer holds")
        ends = np.flatnonzero(buf == 10)
        lines = {}
        for pos, j in zip(self._pos[:n].tolist(), self._idx[:n].tolist()):
            lines.setdefault(int(np.searchsorted(ends, pos)), set()).update(self.owners[j])
        for line, keys in lines.items():
            keys = [k for k in keys if self.best.get(k, 0.0) < 1.0 and k not in self.capped]
            if not keys:
                continue
            a = int(ends[line - 1]) + 1 if line else 0
            b = int(ends[line]) if line < len(ends) else len(data)
            tokens = _TOKEN.findall(json.loads(data[a:b])["text"])
            for k in keys:
                want, first = self.shingles[k], self.first[k]
                held = {s for i, t in enumerate(tokens) if t in first
                        for s in (tuple(tokens[i:i + SHINGLE]),) if s in want}
                c = len(held) / len(want)
                self.best[k] = max(self.best.get(k, 0.0), c)
                self.near[k] = self.near.get(k, 0) + (c >= NEAR)
                self.scored[k] = self.scored.get(k, 0) + 1
                if self.scored[k] >= CAP:
                    self.capped.add(k)
        return int(len(ends))

    def stream(self, read) -> tuple:
        """Feed a file-like ``read`` through ``block`` in whole lines. Returns (lines, bytes)."""
        rest, n_lines, n_bytes = b"", 0, 0
        while True:
            more = read(BLOCK)
            if not more:
                break
            n_bytes += len(more)
            data = rest + more
            cut = data.rfind(b"\n") + 1
            data, rest = data[:cut], data[cut:]
            if data:
                n_lines += self.block(data)
        if rest:
            n_lines += self.block(rest + b"\n")
        return n_lines, n_bytes

    def result(self) -> dict:
        return {k: {"best": self.best[k], "scored": self.scored[k], "near": self.near[k], "capped": k in self.capped}
                for k in sorted(self.best)}


# ---------------------------------------------------------------- the items, the canaries, the shards

def library_items() -> dict:
    from core import library
    out = {}
    for split in ("val", "test"):
        for it in library.load(split, 1024, allow_sealed=True,
                               context="design-L.md L′ (b): compare test's text with the train split"):
            out[it.key] = it.text
    return out


def canaries(seed: int = 41) -> dict:
    """Three texts that are in no corpus: appended to each shard's stream, they must be found."""
    rng = np.random.default_rng(seed)
    words = ["".join(chr(97 + c) for c in rng.integers(0, 26, 7)) for _ in range(2000)]
    return {f"canary_{i}": " ".join(rng.choice(words, 400)) for i in range(3)}


def swap_words(text: str, share: float, seed: int) -> str:
    """``text`` with a share of its space-separated words replaced: a planted near (or not near) duplicate."""
    rng = np.random.default_rng(seed)
    w = text.split(" ")
    for i in rng.choice(len(w), int(round(share * len(w))), replace=False):
        w[i] = "zq" + str(int(rng.integers(1e9)))
    return " ".join(w)


def line(text: str) -> bytes:
    return (json.dumps({"text": text, "meta": {"pile_set_name": "planted"}}) + "\n").encode()


def shard_listing() -> list:
    with urllib.request.urlopen(TREE, timeout=60) as r:
        files = sorted((f["path"], f["size"], f["lfs"]["oid"]) for f in json.load(r) if f["path"].endswith(".zst"))
    if len(files) != N_SHARDS:
        raise SystemExit(f"refusing: {len(files)} train shards listed, {N_SHARDS} expected")
    return files


def one_shard(job) -> str:
    try:
        return _one_shard(job)
    except SystemExit as e:          # in a pool worker SystemExit loses the task and the parent waits for ever
        return f"{Path(job[0][0]).name}: {e} FAILED"


def library_hashes() -> dict:
    from core import library
    return {s: library.library_hash(s, 1024) for s in ("val", "test")}


def _one_shard(job) -> str:
    (path, size, oid), out = job
    name = Path(path).name.split(".")[0]
    record = Path(out) / f"shard_{name}.json"
    if record.exists():
        old = json.loads(record.read_text())
        if (old.get("code"), old.get("sha256"), old.get("library")) == (CODE, oid, library_hashes()):
            return f"{name}: kept"
    from core.records import write_record

    items, can = library_items(), canaries()
    for attempt in range(1, 4):
        t0, digest, got, failed = time.time(), hashlib.sha256(), [0], []
        m = Matcher({**items, **can})
        z = subprocess.Popen(["zstd", "-dc"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

        def feed():
            try:
                with urllib.request.urlopen(FILE + path, timeout=120) as r:
                    while chunk := r.read(1 << 22):
                        digest.update(chunk)
                        got[0] += len(chunk)
                        z.stdin.write(chunk)
            except Exception as e:                                   # reported and retried below
                failed.append(repr(e))
            finally:
                z.stdin.close()

        th = threading.Thread(target=feed)
        th.start()
        try:
            n_lines, n_bytes = m.stream(z.stdout.read)
        except BaseException:
            z.kill()                                                 # or the feeder blocks on a pipe nobody reads
            raise
        th.join()
        rc = z.wait()
        if rc == 0 and not failed and got[0] == size and digest.hexdigest() == oid:
            break
        print(f"{name}: attempt {attempt} refused (zstd {rc}, {got[0]} of {size} bytes, {failed})", flush=True)
        time.sleep(30 * attempt)
    else:
        return f"{name}: FAILED"
    m.block(b"".join(line(t) for t in can.values()))
    found = {k: m.best.get(k, 0.0) for k in can}
    if min(found.values()) < 0.99:
        raise SystemExit(f"refusing: a canary was not found on {name}: {found}")
    res = m.result()
    write_record(record, {"shard": name, "path": path, "sha256": oid, "library": library_hashes(), "bytes": size, "raw_bytes": n_bytes,
                          "docs": n_lines, "seconds": round(time.time() - t0), "code": CODE,
                          "n_items": len(items), "no_probe": [k for k in m.no_probe if k in items],
                          "canary": found, "items": {k: v for k, v in res.items() if k in items}},
                 require=("docs", "raw_bytes"))
    return f"{name}: {n_lines} docs, {n_bytes / 1e9:.1f} GB, {time.time() - t0:.0f}s, {len(res) - len(can)} items scored"


def run(out: Path, workers: int) -> int:
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(f, str(out)) for f in shard_listing()]
    bad = 0
    with get_context("spawn").Pool(workers) as pool:
        for msg in pool.imap_unordered(one_shard, jobs):
            bad += msg.endswith("FAILED")
            print(msg, flush=True)
    return 1 if bad else 0


# ---------------------------------------------------------------- the known answer and the reading

def known() -> int:
    """Planted copies of ``val`` items among other ``val`` items' texts, through the matcher and scorer."""
    items = library_items()
    keys = [k for k in items if k.startswith("val")]
    exact, near, far = keys[0:20], keys[20:40], keys[40:60]
    stream = [line(items[k]) for k in keys[500:700]]                          # unrelated documents
    stream += [line("Preamble. " + items[k] + " And the rest of the document.") for k in exact]
    stream += [line(swap_words(items[k], 0.03, i)) for i, k in enumerate(near)]
    stream += [line(swap_words(items[k], 0.25, i)) for i, k in enumerate(far)]
    m = Matcher({k: items[k] for k in keys[:100]})                            # keys[60:100] are in no document
    data = b"".join(stream)
    m.block(data)
    best = lambda ks: [m.best.get(k, 0.0) for k in ks]                        # noqa: E731
    out = {"exact_min": min(best(exact)), "near_median": float(np.median(best(near))),
           "near_flagged": sum(c >= NEAR for c in best(near)), "far_flagged": sum(c >= NEAR for c in best(far)),
           "far_max": max(best(far)), "absent_flagged": sum(c >= NEAR for c in best(keys[60:100]))}
    out["pass"] = (out["exact_min"] >= 0.99 and out["near_flagged"] >= 19 and out["far_flagged"] == 0
                   and out["absent_flagged"] == 0)
    print(json.dumps(out))
    return 0 if out["pass"] else 1


def reading(records: list) -> dict:
    """The counts over all shards. Refuses a missing shard, a mixed code hash or differing item sets."""
    if len(records) != N_SHARDS or len({r["shard"] for r in records}) != N_SHARDS:
        raise SystemExit(f"refusing: {len(records)} shard records, {N_SHARDS} needed (no item is cleared by fewer)")
    if len({(r["code"], r["n_items"], tuple(r["no_probe"]), str(r.get("library"))) for r in records}) != 1:
        raise SystemExit("refusing: shard records from different code or items")
    best, capped = {}, set()
    for r in records:
        for k, v in r["items"].items():
            best[k] = max(best.get(k, 0.0), v["best"])
            if v["capped"]:
                capped.add(k)
    out = {"docs": sum(r["docs"] for r in records), "raw_bytes": sum(r["raw_bytes"] for r in records),
           "code": records[0]["code"], "not_checked": records[0]["no_probe"],
           "capped_below_near": sorted(k for k in capped if best[k] < NEAR), "splits": {}}
    for split in ("val", "test"):
        c = {k: v for k, v in best.items() if k.startswith(split)}
        out["splits"][split] = {"near": sorted(k for k, v in c.items() if v >= NEAR),
                                "n_scored": len(c), "n_ge_0.2": sum(v >= 0.2 for v in c.values()),
                                "n_ge_0.5": sum(v >= NEAR for v in c.values()),
                                "n_ge_0.9": sum(v >= 0.9 for v in c.values()),
                                "n_eq_1": sum(v >= 1.0 for v in c.values()),
                                # scoring stops at the cap, so n_ge_0.9 and n_eq_1 are lower bounds by up to this
                                "capped_below_1": sum(k.startswith(split) and best[k] < 1.0 for k in capped)}
    return out


def id_list(res: dict) -> dict:
    """The committed list (prompt_library/near_train_v1.json): ids only, no text."""
    return {"what": "library v1 items with a near-duplicate (share of 8-token shingles >= 0.5) in the Pile train "
                    "split; design-L.md \"L' (b)\"", "scan_code": res["code"], "train_docs": res["docs"],
            **{s: {"near": res["splits"][s]["near"],
                   "capped_unresolved": [c for c in res["capped_below_near"] if c.startswith(s)]}
               for s in ("val", "test")}}


def read(out: Path) -> int:
    from core.records import write_record

    res = reading([json.loads(p.read_text()) for p in sorted(out.glob("shard_*.json"))])
    subset = {f"{it[0]}": it[1] for it in _subsets()}
    for s in res["splits"].values():
        names = [subset[k] for k in s["near"]]
        s["near_by_subset"] = {n: names.count(n) for n in sorted(set(names))}
    write_record(out / "reading.json", res, require=("docs", "raw_bytes"))
    ID_LIST.write_text(json.dumps(id_list(res), indent=1) + "\n")     # json-writer: a committed id list, not a record; pinned by a test
    print(json.dumps({k: (v if k != "splits" else {n: {a: b for a, b in s.items() if a != "near"}
                                                   for n, s in v.items()}) for k, v in res.items()}, indent=1))
    return 0


def _subsets() -> list:
    from core import library
    man = library.manifest()
    return [(f"{split}_{rank:04d}", row[1]) for split in ("val", "test")
            for rank, row in enumerate(man["splits"][split]["items"])]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["known", "run", "read"])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    if a.cmd == "known":
        return known()
    if a.out is None:
        ap.error("--out is required")
    return run(a.out, a.workers) if a.cmd == "run" else read(a.out)


if __name__ == "__main__":
    raise SystemExit(main())
