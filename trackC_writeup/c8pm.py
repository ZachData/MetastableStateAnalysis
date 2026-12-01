"""
trackC_writeup/c8pm.py — C8′ (m): (k)'s statistic on prompt-library items (`design-C8pm.md`; rules and
labels in `c8pm_rules.py`). Forward passes on the arms' kept post-overshoot checkpoints, no training.

    export METS_DATA=/run/media/system/WDS_500/Mets/data
    python -m trackC_writeup.c8pm ka --out "$METS_DATA/trackC/c8p/<date>-m"          # GPU, seconds
    python -m trackC_writeup.c8pm records --out … --split val --arms BKup BKR BKD BKL  # GPU
    python -m trackC_writeup.c8pm calibrate --out …                                     # CPU

**Known answer first** (``ka``; ``records`` refuses without its ``ka.json``): the library path's
forward pass and record (``states_text`` + ``c2_dose.record``), given the V1 prompts' texts, must
reproduce (k)'s saved records for BKL at 312 and B_K↑ at 280, every e1c to ``KA_RTOL``.

**The calibration reads only B_K↑, BKR, BKD and BKL** (R the larger of B_K↑ − BKR and BKD − BKR,
Blocked 193 (a); ``records`` refuses BKM or BKX on ``val``).

**The read (U2) is on the sealed ``test`` split**, in its own ``--out`` (``ka`` there first):

    python prompt_library/build_l1.py --from-manifest test --allow-sealed       # after the entry only
    python -m trackC_writeup.c8pm records --out … --split test --arms BKup BKR BKD BKM BKX BKL
    python -m trackC_writeup.c8pm read --out …                                   # CPU

Both refuse (``registration``) unless the committed ``claims/registry.json`` holds one active entry
whose ``instrument`` names this file's and the rules' ``code_sha``, so the code that reads
``test`` is the code registered; only after that do they pass ``allow_sealed=True``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from trackA_force.a1a import REPO, V1
from trackC_writeup import c8pm_rules as rm

HDD = Path("/run/media/system/WDS_500/Mets_hdd_storage")
#: arm → its training run's directory (checkpoints at ckpt/step<N>), the ones (k)'s records came from
CKPT = {"BKup": HDD / "c8/u3/BKup_c1.5054", "BKD": HDD / "c8p/h/BKD_c1.5054",
        "BKM": HDD / "c8p/h/BKM_c1.4227", "BKX": HDD / "c8p/j/BKX_c1.3962", "BKL": HDD / "c8p/u1f/BKL",
        "BKR": HDD / "c8p/m/BKR"}                     # D5 (b): `c8pm_train.py`, another data order
#: placed, not calibrated: fp32 on one GPU with TF32 off; (k)'s records were made the same way, so a
#: path difference shows as ids or ≫ 1e-5, rounding as ≪ it
KA_RTOL = 1e-5
KA_CASES = (("BKL", 312), ("BKup", 280))


class C8pmRefused(RuntimeError):
    pass


REGISTRY = REPO / "claims/registry.json"
#: the files the records and the statistic call into (`/challenge-pr` on #409, finding 2): the
#: record (`c2_dose.record`), the violation count (`core.metrics`), (k)'s S and states
#: (`c8pk_rules`, `c4pdf_rules`). Each one's hash must be in the entry; the τ's are `rm.TAUS`.
DEPS = ("trackC_writeup/c2_dose.py", "core/metrics.py", "trackC_writeup/c8pk_rules.py",
        "trackC_writeup/c4pdf_rules.py")


def file_sha(rel: str) -> str:
    return hashlib.sha256((REPO / rel).read_bytes()).hexdigest()[:12]


def deps() -> dict:
    return {f: file_sha(f) for f in DEPS}


def committed(path: Path, repo: Path = REPO) -> bool:
    """``path`` is tracked by git and equal to HEAD's copy (as `c4pdf_train.committed`)."""
    import subprocess
    rel = str(path.resolve().relative_to(repo.resolve()))
    tracked = subprocess.run(["git", "-C", str(repo), "ls-files", "--error-unmatch", rel],
                             capture_output=True).returncode == 0
    clean = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--", rel],
                           capture_output=True).returncode == 0
    return tracked and clean


def registration(registry: Optional[Path] = None, check_git: bool = True) -> dict:
    """`test` opens only with exactly one active entry in the committed registry whose
    ``instrument`` names ``code_sha`` (this file with the rules), the rules' own ``rm.code_sha``
    and every ``DEPS`` hash (the user's registration, STATE Blocked 193). Found by ``code_sha``,
    not an id: the code holds no id before the entry exists (`tools/check_registry.py` fails an
    id with no entry), and changed code finds no entry."""
    registry = registry or REGISTRY
    hits = [p for p in json.loads(registry.read_text()).get("predictions", [])
            if code_sha() in str(p.get("instrument", ""))]
    if not hits:
        raise C8pmRefused(f"no entry in {registry} names c8pm code_sha {code_sha()}: `test` stays "
                          "sealed, or the code is not the code registered")
    if len(hits) > 1:
        raise C8pmRefused(f"{len(hits)} entries name this code: {[p.get('id') for p in hits]}")
    e = hits[0]
    inst = str(e["instrument"])
    need = {"c8pm_rules.py": rm.code_sha(), **deps()}
    missing = {f: s for f, s in need.items() if s not in inst}
    if missing:
        raise C8pmRefused(f"{e.get('id')}'s instrument does not name {missing}: the code is not "
                          "the code registered")
    if e.get("status") != "active":
        raise C8pmRefused(f"{e.get('id')} is {e.get('status')!r}, not active")
    if check_git and not committed(registry):
        raise C8pmRefused(f"{registry}: the entry counts only when the registry is committed")
    return {"id": e.get("id"), "instrument": inst}


def code_sha() -> str:
    h = hashlib.sha256()
    for f in ("trackC_writeup/c8pm.py", "trackC_writeup/c8pm_rules.py"):
        h.update((REPO / f).read_bytes())
    return h.hexdigest()[:12]


def ckpt(arm: str, step: int) -> Path:
    return CKPT[arm] / "ckpt" / f"step{step}"


def rec_path(out: Path, arm: str, step: int, key: str) -> Path:
    return out / "records" / arm / f"step{step}_{key}.json"


def states_text(model, tok, text: str, device):
    """`c2_aniso.states` with the text given rather than looked up by prompt name."""
    import torch
    from trackC_writeup.c2_aniso import MAX_TOKENS
    enc = tok(text, return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
    with torch.no_grad():
        o = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True)
    return [h[0].to(torch.float32).cpu().numpy() for h in o.hidden_states], enc["input_ids"][0].tolist()


def _setup():
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoTokenizer
    from trackC_writeup import c4_read as cr
    torch, device = cr.c._torch_setup()
    tok = AutoTokenizer.from_pretrained(cr.TOKENIZER[0], revision=cr.TOKENIZER[1])
    return torch, device, tok, cr


def ka(a) -> int:
    from core.config import PROMPTS
    from trackC_writeup import c2_dose as cd
    from trackC_writeup import c8pk
    torch, device, tok, cr = _setup()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for arm, s in KA_CASES:
        model = cr.load_local(ckpt(arm, s), device)
        n_states = model.config.num_hidden_layers + 1
        for p in V1:
            hs, ids = states_text(model, tok, PROMPTS[p], device)
            mine = cd.record(hs, ids, p, n_states)
            theirs = json.loads(cr.rec_path(c8pk.SOURCES[arm][0], arm, s, p).read_text())
            if theirs.get("source") and Path(theirs["source"]).resolve() != ckpt(arm, s).resolve():
                raise C8pmRefused(f"{arm} {s} {p}: (k)'s record came from {theirs['source']}")
            err = float(np.max(np.abs(np.subtract(mine["e1c"], theirs["e1c"])) / np.abs(theirs["e1c"])))
            if mine["ids_sha"] != theirs["ids_sha"] or err > KA_RTOL:
                raise C8pmRefused(f"known answer: {arm} {s} {p}: ids {mine['ids_sha']} vs "
                                  f"{theirs['ids_sha']}, e1c rel err {err:.2e}")
            rows.append({"arm": arm, "step": s, "prompt": p, "e1c_rel_err": err})
        del model
        torch.cuda.empty_cache()
    (out / "ka.json").write_text(json.dumps({"code": code_sha(), "rtol": KA_RTOL, "rows": rows}, indent=1))
    print(json.dumps({"ka": "pass", "max_rel_err": max(r["e1c_rel_err"] for r in rows)}))
    return 0


def records(a) -> int:
    from core import library
    from trackC_writeup import c2_dose as cd
    out = Path(a.out).resolve()
    kaj = out / "ka.json"
    if not kaj.exists() or json.loads(kaj.read_text())["code"] != code_sha():
        raise C8pmRefused("no known answer under this code: run `ka` first")
    if a.split == "val":
        allowed, k = rm.ARMS_CAL, rm.K_VAL
        if set(a.arms) - set(allowed):
            raise C8pmRefused(f"the calibration reads only {rm.ARMS_CAL} on `val`")
        items = library.load("val", k, context="C8′ (m) calibration")
    elif a.split == "test":
        allowed, k = rm.ARMS_READ, rm.K_TEST
        if set(a.arms) - set(allowed):
            raise C8pmRefused(f"the read records only {rm.ARMS_READ} on `test`")
        registration()
        items = library.load("test", k, allow_sealed=True, context="C8′ (m) read (registered)")
    else:
        raise C8pmRefused(f"split {a.split!r}: only `val` (U1) or `test` (U2)")
    mf = out / "inputs.json"
    old = json.loads(mf.read_text()) if mf.exists() else None
    new = {"split": a.split, "k": k, "library_hash": library.library_hash(a.split, k), "code": code_sha()}
    if old is not None and old.get("split") != a.split:
        raise C8pmRefused(f"{out} holds `{old.get('split')}` records; one split per --out")
    torch, device, tok, cr = _setup()
    first = True
    for arm in a.arms:
        for s in rm.states(arm):
            for it in items:                     # a resumed run re-checks what it would skip (#406, 5)
                f = rec_path(out, arm, s, it.key)
                if f.exists():
                    _check_rec(json.loads(f.read_text()), arm, s, it.sha256, f)
            todo = [it for it in items if not rec_path(out, arm, s, it.key).exists()]
            if not todo:
                continue
            model = cr.load_local(ckpt(arm, s), device)
            n_states = model.config.num_hidden_layers + 1
            for it in todo:
                hs, ids = states_text(model, tok, it.text, device)
                rec = cd.record(hs, ids, it.key, n_states)
                rec.update(arm=arm, step=s, source=str(ckpt(arm, s)), item_sha=it.sha256, code=code_sha())
                f = rec_path(out, arm, s, it.key)
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(rec) + "\n")
                if first:
                    print(f"first record populated: {arm} {s} {it.key} n {rec['n']} "
                          f"e1c[0] {rec['e1c'][0]:.6f}", flush=True)
                    first = False
            del model
            torch.cuda.empty_cache()
    mf.write_text(json.dumps(manifest(old, new, a.arms, allowed), indent=1))
    return 0


def manifest(old: Optional[dict], new: dict, arms: Sequence[str], allowed: Sequence[str]) -> dict:
    """CodeRabbit on #408: a selective ``records`` run keeps the arms an earlier run under the same
    split, k, library prefix and code completed; under anything else they are dropped."""
    keep = set(arms)
    if old is not None and all(old.get(f) == new[f] for f in new):
        keep |= set(old.get("arms", []))
    out = [x for x in allowed if x in keep]
    return {**new, "arms": out, "ckpt": {x: str(CKPT[x]) for x in out}}


def _check_rec(rec: dict, arm: str, step: int, item_sha: Optional[str], f: Path) -> None:
    if rec.get("code") != code_sha() or rec.get("arm") != arm or rec.get("step") != step \
            or Path(rec.get("source", "")).resolve() != ckpt(arm, step).resolve() \
            or (item_sha is not None and rec.get("item_sha") != item_sha):
        raise C8pmRefused(f"{f}: made under other code, from another checkpoint or for another item")


def per_item_S(out: Path, arm: str, keys: Sequence[str], taus: Sequence[str],
               item_shas: Optional[dict] = None) -> dict:
    """S per τ over items, by (k)'s statistic (`c8pk.per_prompt`'s rule, one item at a time)."""
    from core.metrics import energy_violation_severity
    from trackC_writeup import c8pk_rules as pk
    st = rm.states(arm)
    S = {k: [] for k in taus}
    shas = item_shas or {}
    for key in keys:
        recs = [json.loads(rec_path(out, arm, s, key).read_text()) for s in st]
        for s, rec in zip(st, recs):
            _check_rec(rec, arm, s, shas.get(key), rec_path(out, arm, s, key))
        for k in taus:
            vio = np.zeros((len(st), len(recs[0]["e1c"]) - 1), int)
            for i, r in enumerate(recs):
                for layer in energy_violation_severity(list(r["e1c"]), rel_tol=float(k))["violation_layers"]:
                    vio[i, layer - 1] = 1
            S[k].append(int(pk.outside_count(vio).sum()))
    return S


def calibrate(a) -> int:
    from trackC_writeup import c4pdf_read as pr
    out = Path(a.out).resolve()
    inp = json.loads((out / "inputs.json").read_text())
    if inp.get("split") != "val" or inp["code"] != code_sha() or set(inp["arms"]) != set(rm.ARMS_CAL):
        raise C8pmRefused(f"not `val` records of {rm.ARMS_CAL} made under this code")
    from core import library
    items = library.load("val", inp["k"], context="C8′ (m) calibration")
    if library.library_hash("val", inp["k"]) != inp["library_hash"]:
        raise C8pmRefused("the library's val prefix changed since the records were made")
    keys, shas = [it.key for it in items], {it.key: it.sha256 for it in items}
    taus = list(pr.gated_arms())
    if tuple(taus) != rm.TAUS:
        raise C8pmRefused(f"C4's gate now gives τ {taus}, not the rule's {rm.TAUS}")
    S = {arm: per_item_S(out, arm, keys, taus, shas) for arm in rm.ARMS_CAL}
    res = rm.calibrate(S, taus)
    body = {"design": "trackC_writeup/design-C8pm.md", "rules": rm.code_sha(), "code": code_sha(), "deps": deps(),
            "inputs": inp, "gated": taus, "S": S, **res}
    (out / "calibration.json").write_text(json.dumps(body, indent=1))
    print(json.dumps({"pass": res["pass"], "checks": res["checks"], "R": res["R"],
                      "positive": res["positive"]["cell"]}))
    return 0


def read(a) -> int:
    """U2 on `test`: only under the committed registration naming this code (``registration``)."""
    from core import library
    from trackC_writeup import c4pdf_read as pr
    reg = registration()
    out = Path(a.out).resolve()
    inp = json.loads((out / "inputs.json").read_text())
    if inp.get("split") != "test" or inp["code"] != code_sha() or set(inp["arms"]) != set(rm.ARMS_READ):
        raise C8pmRefused(f"not `test` records of {rm.ARMS_READ} made under this code")
    items = library.load("test", inp["k"], allow_sealed=True, context="C8′ (m) read (registered)")
    if library.library_hash("test", inp["k"]) != inp["library_hash"]:
        raise C8pmRefused("the library's test prefix changed since the records were made")
    keys, shas = [it.key for it in items], {it.key: it.sha256 for it in items}
    taus = list(pr.gated_arms())
    if tuple(taus) != rm.TAUS:
        raise C8pmRefused(f"C4's gate now gives τ {taus}, not the rule's {rm.TAUS}")
    S = {arm: per_item_S(out, arm, keys, taus, shas) for arm in rm.ARMS_READ}
    res = rm.read(S, taus)
    body = {"design": "trackC_writeup/design-C8pm.md", "rules": rm.code_sha(), "code": code_sha(), "deps": deps(),
            "registration": reg, "inputs": inp, "gated": taus, "S": S, **res}
    (out / "reading.json").write_text(json.dumps(body, indent=1))
    print(json.dumps({"pass": res["pass"], "checks": res["checks"], "R": res["R"], "R_m": res["R_m"],
                      "R_ts": res["R_ts"]}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="c8pm")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("ka", "calibrate", "read"):
        sub.add_parser(name).add_argument("--out", required=True)
    q = sub.add_parser("records")
    q.add_argument("--out", required=True)
    q.add_argument("--split", default="val")
    q.add_argument("--arms", nargs="+", default=list(rm.ARMS_CAL))
    a = ap.parse_args(argv)
    return {"ka": ka, "records": records, "calibrate": calibrate, "read": read}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
