"""
Provenance of an X19t' run, checked after it (PR #496's review: `x19t2` reuses and reads records by code hash
alone, and could not be edited while it ran). Refuses unless: the prepared data are prep.json's; every record and
ablation is of the current code; each ablation is newer than the weights it read; IID's and SHUF's endpoints come
from the current `x19t_bulk` at the last step. Writes the digests beside the reading.

    python -m trackC_writeup.x19t2_check
"""
import hashlib
import json

import numpy as np

from core.record_load import fingerprint
from trackC_writeup import x19t, x19t2, x19t_bulk


def main() -> None:
    prep = json.loads((x19t.OUT / "prep.json").read_text())
    data = {}
    for name in ("stream", "bigram"):
        # prep hashes the array's bytes, not the .npy file's (which has a header)
        data[name] = hashlib.sha256(np.load(x19t.OUT / f"{name}.npy").tobytes()).hexdigest()[:12]
        if data[name] != prep[f"{name}_sha256"]:
            raise x19t.Refused(f"{name}.npy is not prep.json's: {data[name]} against {prep[f'{name}_sha256']}")
    runs = {}
    for seed in x19t2.SEEDS:
        for arm in x19t2.ARM_NAMES:
            d = x19t2.OUT / f"{arm}_s{seed}"
            files = [d / "record.json", d / "model.pt"] + ([d / "ablate.json"] if arm in x19t2.ABLATED else [])
            for f in files:
                if f.suffix == ".json" and json.loads(f.read_text())["code"] != x19t2.code_sha():
                    raise x19t.Refused(f"{f}: another code")
            if arm in x19t2.ABLATED and (d / "ablate.json").stat().st_mtime <= (d / "model.pt").stat().st_mtime:
                raise x19t.Refused(f"{d}: the ablation is older than the weights")
            runs[d.name] = {f.name: fingerprint(f) for f in files}
    bulk = json.loads((x19t.OUT / "arms" / "bulk.json").read_text())
    if bulk["code"] != x19t_bulk.code_sha() or bulk["step"] != x19t2.STEPS:
        raise x19t.Refused(f"bulk.json: code {bulk['code']} / step {bulk['step']}")
    out = {"data": data, "bulk_json": fingerprint(x19t.OUT / "arms" / "bulk.json"), "runs": runs,
           "code": fingerprint(__file__)}
    # digests are text, which write_record's numeric require cannot hold
    (x19t2.OUT / "provenance.json").write_text(json.dumps(out, indent=1) + "\n")  # json-writer: digests only
    print(f"provenance ok: {len(runs)} runs")


if __name__ == "__main__":
    main()
