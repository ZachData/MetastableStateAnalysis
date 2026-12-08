"""C8′ (s2⁗) (`design-C8ps3.md` "(s2⁗)"): the cuts, the sign count and the loader, on planted tridiagonals."""
import json

import numpy as np
import pytest

from trackC_writeup import c8ps2q as q

pytestmark = pytest.mark.pure


def _tri(eigs):
    """A tridiagonal whose Ritz values are `eigs` with equal first-component weights (diagonal, β = 0
    would decouple, so take a rotated diagonal through Lanczos on the exact matrix)."""
    n = len(eigs)
    A = np.diag(eigs)
    v = np.ones(n) / np.sqrt(n)
    V, al, be = [v], [], []
    w = A @ v
    for j in range(n):
        a = float(V[-1] @ w)
        al.append(a)
        w = w - a * V[-1] - (be[-1] * V[-2] if be else 0)
        for u in V:
            w = w - (u @ w) * u
        if j == n - 1:
            break
        b = float(np.linalg.norm(w))
        be.append(b)
        V.append(w / b)
        w = A @ V[-1]
    return al, be


def test_cuts_closed_form():
    al, be = _tri([-0.5, -0.07, 0.0001, 0.2, 10.0])           # top 10: 1 % = 0.1
    nu05, top, bot = q.nu_at(al, be, "abs0.05")
    assert top == pytest.approx(10.0) and bot == pytest.approx(-0.5)
    assert nu05 == pytest.approx(2 / 4)                        # −0.5, −0.07 against 0.2, 10
    assert q.nu_at(al, be, "abs0.1")[0] == pytest.approx(1 / 3)
    assert q.nu_at(al, be, "rel0.01")[0] == pytest.approx(1 / 3)


def test_sign_count():
    assert q.sign_count([0.5] * 4, [0.1, 0.2, 0.3, 0.4]) == q.BELOW
    assert q.sign_count([0.1] * 4, [0.2] * 4) == q.ABOVE
    assert q.sign_count([0.3] * 4, [0.2, 0.2, 0.4, 0.2]) == q.MIXED
    assert q.sign_count([0.3] * 4, [0.3, 0.2, 0.2, 0.2]) == q.MIXED            # a tie is not "below"
    with pytest.raises(q.C8ps2qRefused):
        q.sign_count([0.3] * 3, [0.2] * 4)


def _rows(arm_shift):
    rows = {}
    for r, s in q.STATES:
        for sd in q.SEEDS:
            eigs = [-0.5 + (arm_shift if r != "T" else 0.0) + 0.001 * sd, -0.07, 0.0001, 0.2, 10.0]
            al, be = _tri(eigs)
            rows[(r, s, sd)] = {"run": r, "step": s, "seed": sd, "alpha": al, "beta": be, "top": 10.0,
                                "bottom": eigs[0], "N_neg": 0.1, "N_pos": 0.2, "batch_sha256": "x"}
    return rows


def test_read_body_planted():
    body = q.read_body(_rows(0.48))        # arms' lowest Ritz value −0.02: inside every cut, so ν₋ smaller
    assert set(body["pairs"]) == {"E272/T272", "E288/T288", "L304/T304"}
    assert all(v == q.BELOW for p in body["pairs"].values() for v in p.values())
    assert body["states"]["E288"]["2"]["abs0.1"] == 0.0 and body["states"]["T288"]["2"]["abs0.1"] == pytest.approx(1 / 3)
    body0 = q.read_body(_rows(0.0))        # no difference: equal ν₋, so every count is "mixed"
    assert all(v == q.MIXED for p in body0["pairs"].values() for v in p.values())


def test_load_refuses_gaps_and_duplicates(tmp_path):
    rows = _rows(0.0)
    seed0 = [r for k, r in rows.items() if k[2] == 0]
    rest = [r for k, r in rows.items() if k[2] != 0]
    (tmp_path / "slq.jsonl").write_text("".join(json.dumps(r) + "\n" for r in seed0))
    (tmp_path / "slq_probes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rest[:-1]))
    with pytest.raises(q.C8ps2qRefused, match="missing"):
        q.load(tmp_path)
    (tmp_path / "slq_probes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rest + rest[:1]))
    with pytest.raises(q.C8ps2qRefused, match="duplicate"):
        q.load(tmp_path)
    (tmp_path / "slq_probes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rest))
    assert len(q.load(tmp_path)) == len(q.STATES) * len(q.SEEDS)


def test_main_writes_the_record(tmp_path):
    """The first version's `require=` named the string-valued "pairs" and was refused after the probes
    ran: run `main` end to end on planted rows."""
    rows = _rows(0.48)
    seed0 = [r for k, r in rows.items() if k[2] == 0]
    rest = [r for k, r in rows.items() if k[2] != 0]
    (tmp_path / "slq.jsonl").write_text("".join(json.dumps(r) + "\n" for r in seed0))
    (tmp_path / "slq_probes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rest))
    assert q.main(["read", "--slq", str(tmp_path), "--out", str(tmp_path)]) == 0
    rec = json.loads((tmp_path / "probes_reading.json").read_text())
    assert rec["pass"] and rec["pairs"]["E288/T288"]["abs0.1"] == q.BELOW and "_populated" in rec


def test_main_accepts_a_zero_spread(tmp_path):
    """CodeRabbit on #473: four identical probes give spread 0 everywhere, a valid record."""
    rows = {(r, s, sd): {**_rows(0.48)[(r, s, 0)], "seed": sd} for r, s in q.STATES for sd in q.SEEDS}
    seed0 = [x for k, x in rows.items() if k[2] == 0]
    rest = [x for k, x in rows.items() if k[2] != 0]
    (tmp_path / "slq.jsonl").write_text("".join(json.dumps(x) + "\n" for x in seed0))
    (tmp_path / "slq_probes.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rest))
    assert q.main(["read", "--slq", str(tmp_path), "--out", str(tmp_path)]) == 0
    rec = json.loads((tmp_path / "probes_reading.json").read_text())
    assert all(v == 0.0 for s in rec["spread"].values() for v in s.values())
