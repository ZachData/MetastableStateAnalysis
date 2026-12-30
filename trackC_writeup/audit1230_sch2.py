"""
Audit (2026-12-30, the user's "More audit"), second part: P-SCH10 and P-SCH11 re-read from the branch arms' saved
checkpoints. Rule T is audit1230_sch's (written from the rule's text); KU, the Kullback-Leibler divergence
D(unigram || model) averaged over C4's first 8 held-out rows, is computed here. Neither c8p, c8_causal nor c8_stats
is imported. Shared with the producers, as inputs: the checkpoints, the prompts, the rows and C8 U4's unigram table.
The state lists and checkpoint folders are copied from the producers (which saved them). Tier 1; scores nothing.

    python -m trackC_writeup.audit1230_sch2 measure      # one record per (arm, step); resumes
    python -m trackC_writeup.audit1230_sch2 read
"""
import argparse
import json
from pathlib import Path

import numpy as np

from core.config import PROMPTS
from core.record_load import fingerprint
from core.records import write_record
from trackC_writeup.audit1228_c6 import MAX_TOKENS, NAMES, energies
from trackC_writeup.audit1230_sch import GRID, GRID_D, TAUS, transient_run

REPO = Path(__file__).resolve().parent.parent
HDD = Path("/run/media/system/HDD_1TB/mets_data")
C8U3 = Path("/run/media/system/WDS_500/Mets_hdd_storage/c8/u3")
OUT = REPO / "data" / "trackC" / "audit1230" / "sch2"
TABLES = REPO / "data" / "trackC" / "c8" / "2026-11-29-u4" / "tables.npz"
ROWS = HDD / "c4" / "pile"
ROW, FIRST_HELD_OUT, N_HELD = 2049, 4_096_000, 8
THETA = 0.6484381066682976  # P-SCH11's threshold, from the registry's statement
BRANCH = (256, 257, 258, 260, 264, 268, 272, 280, 288, 304, 320, 336, 352, 384)

#: arm -> {step: checkpoint folder}
ARMS = {
    "Fp": {s: HDD / "c4pc/Fp" for s in GRID if s <= 1000},
    "A0p": {s: HDD / "c4pc/A0p" for s in GRID if s <= 1000},
    "F1p": {s: HDD / "c4pdf/rep2/F1" for s in GRID_D if s <= 128},
    "Fw": {s: C8U3 / "Fw" for s in GRID_D if s <= 128},
    "BKO": {s: HDD / "c4pdf/BKO" for s in BRANCH},
    "BKup": {s: C8U3 / "BKup_c1.5054" for s in BRANCH},
    "BO8": {**{s: HDD / "c4pdf/BO" for s in BRANCH + (416, 448, 512)},
            **{s: C8U3 / "BO8" for s in range(528, 1001, 16)}},
}
#: what the registry and reading_depth.json say
RECORDED = {"Fp": 0.17263126022959513, "A0p": 0.7001666805320456, "F1p": 0.1717475117413868,
            "Fw": 0.20051454586187534, "BKO": 1.6318146900649102, "BKup": 1.09472273837291,
            "BO8": 1.058735354522386}


def states(arm: str) -> dict:
    """The arm's steps that have a saved checkpoint."""
    return {s: f / "ckpt" / f"step{s}" for s, f in ARMS[arm].items() if (f / "ckpt" / f"step{s}").is_dir()}


def ku_of(logp, u):
    """D(u || p) per position: logp (positions, vocab) log-probabilities, u the unigram distribution."""
    import torch
    nz = u[u > 0]
    return float((nz * torch.log(nz)).sum()) - logp.double() @ u


def held_rows() -> np.ndarray:
    shard = sorted(ROWS.glob("*.bin"))
    if len(shard) != 1:
        raise SystemExit(f"{ROWS}: expected one shard, found {shard}")
    a = np.memmap(shard[0], dtype="<u2", mode="r")
    return np.array(a[FIRST_HELD_OUT * ROW:(FIRST_HELD_OUT + N_HELD) * ROW]).reshape(N_HELD, ROW).astype(np.int64)


def one_state(path: Path, ids: dict, rows, u) -> dict:
    import torch
    from transformers import GPTNeoXForCausalLM
    model = GPTNeoXForCausalLM.from_pretrained(str(path), torch_dtype=torch.float32,
                                               attn_implementation="eager").eval()
    e, ku = {}, []
    with torch.no_grad():
        for name, x in ids.items():
            hs = model.gpt_neox(torch.tensor([x]), output_hidden_states=True, use_cache=False).hidden_states
            both = [energies(h[0].numpy()) for h in hs]
            e[name] = {"e1": [a for a, _ in both], "e1c": [b for _, b in both]}
        for r in rows:
            h = model.gpt_neox(torch.from_numpy(r[None, :-1]), use_cache=False).last_hidden_state[0]
            for i in range(0, h.shape[0], 256):
                ku.append(ku_of(torch.log_softmax(model.embed_out(h[i:i + 256]), -1), u))
    return {"e": e, "ku": float(torch.cat(ku).mean())}


def code_sha() -> str:
    here = Path(__file__)
    return fingerprint(__file__, here.with_name("audit1228_c6.py"), here.with_name("audit1230_sch.py"))


def measure() -> None:
    import torch
    from transformers import AutoTokenizer
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-410m", revision="step143000")
    ids = {n: tok(PROMPTS[n], truncation=True, max_length=MAX_TOKENS)["input_ids"] for n in NAMES}
    rows, u = held_rows(), torch.from_numpy(np.load(TABLES)["unigram"]).double()
    OUT.mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        for step, ck in states(arm).items():
            path = OUT / f"{arm}_step{step}.json"
            if path.exists() and json.loads(path.read_text())["code"] == code_sha():
                continue
            write_record(path, {**one_state(ck, ids, rows, u), "code": code_sha()}, require=("e", "ku"))
            print(arm, step, flush=True)


def read() -> None:
    out: dict = {"code": code_sha(), "theta": THETA}
    per = {}
    for arm in ARMS:
        recs = {s: json.loads((OUT / f"{arm}_step{s}.json").read_text()) for s in states(arm)}
        if any(r["code"] != code_sha() for r in recs.values()):
            raise SystemExit(f"{arm}: a record is of another code; run `measure`")
        runs = {f"{t:.3g}": transient_run(recs, "e1c", t) for t in TAUS}
        first = 257 if arm in ("BKO", "BKup", "BO8") else 0  # a branch's KU is over its own states
        ku = {s: r["ku"] for s, r in recs.items() if s >= first and (arm not in ("BKO", "BKup") or s <= 384)}
        at = min(ku, key=ku.get)
        per[arm] = {"n_states": len(recs), "runs": runs, "transient": {t: bool(v) for t, v in runs.items()},
                    "KU_min": ku[at], "at": at, "recorded_KU_min": RECORDED[arm], "diff": ku[at] - RECORDED[arm]}
    out["per_arm"] = per
    onsets = {t: (v[0][0] if v else None) for t, v in per["BKup"]["runs"].items()}
    out["P-SCH10"] = {"onsets": onsets, "holds": all(per["BKup"]["transient"].values())}
    mixed = [a for a, p in per.items() if len(set(p["transient"].values())) > 1]
    wrong = [a for a, p in per.items()
             if a not in mixed and (p["KU_min"] < THETA) != all(p["transient"].values())]
    out["P-SCH11"] = {"mixed": mixed, "off_side": wrong, "holds": not wrong}
    write_record(OUT.parent / "sch2.json", out, require=("per_arm",))
    print("P-SCH10", out["P-SCH10"])
    print("P-SCH11", out["P-SCH11"])
    for a, p in per.items():
        print(a, p["n_states"], p["runs"], round(p["KU_min"], 5), p["at"], f"{p['diff']:+.2e}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["measure", "read"])
    {"measure": measure, "read": read}[ap.parse_args().cmd]()


if __name__ == "__main__":
    main()
